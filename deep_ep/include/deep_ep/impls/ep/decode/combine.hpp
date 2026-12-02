#pragma once

#include <cstddef>

#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/impls/ep/combine_utils.hpp>
#include <deep_ep/impls/ep/combine_layout.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/common/bitset.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>

#include <kernel_operator.h>
#include <simt_api/asc_simt.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

namespace deep_ep::decode {

struct CombineTask {
    int16_t rank_idx;
    int16_t num_tokens;
    int32_t rank_slot_idx;
};

template <int kNumRanks, int kNumTopk, int kHidden, int kNumTokensPerTask, int kNumStages, int kNumUbBytes>
struct CombineUBLayout {
    static constexpr int kNumMetadataElems = kNumTopk + 2;
    static constexpr int kNumHiddenBytes = kHidden * sizeof(bfloat16_t);
    static constexpr int kNumTopkWeightBytes = get_combine_weight_bytes(kNumTopk);
    static constexpr int kNumTopkWeightElems = kNumTopkWeightBytes / sizeof(float);
    static constexpr int kNumBaseMetadataElems = math::max(warpSize, kNumMetadataElems + 1);
    static constexpr int kNumSlotsMetadataIdx = kNumBaseMetadataElems - 1;
    static constexpr int kNumUbWeightOffset = math::align<int>(kNumBaseMetadataElems, kNumUbAlignmentBytes / sizeof(int));
    static constexpr int kNumUbMetadataElems = kNumUbWeightOffset + kNumTopkWeightElems;
    static constexpr int kNumTokenBytes = kNumHiddenBytes + kNumTopkWeightBytes;

    uint8_t reserved_prefix[get_combine_ub_prefix_bytes(kNumRanks)];
    alignas(kNumUbAlignmentBytes) int remaining_tokens[kNumRanks];
    alignas(kNumUbAlignmentBytes) int rank_next_recv_slot_idx[kNumRanks];
    alignas(kNumUbAlignmentBytes) int metadata[kNumStages][kNumTokensPerTask][kNumUbMetadataElems];

    static constexpr int kNumFixedBytes = get_combine_fixed_bytes(kNumRanks, kNumTopk);
    static constexpr int kNumAvailableHiddenBytes = math::align<int, false>(kNumUbBytes, kNumUbAlignmentBytes) - kNumFixedBytes;
    static constexpr int kNumHiddenRingSlots = get_combine_hidden_slots(kNumAvailableHiddenBytes, kNumHiddenBytes);
    using HiddenReducer = RingReducer<kHidden, kNumTopk, kNumHiddenRingSlots>;
    alignas(kNumUbAlignmentBytes) typename HiddenReducer::Buffer hidden;
};

template <int kNumTopk, int kNumVecCores, int kNumTokensPerTask, typename ub_layout_t, bool kHasTopkWeights>
__simt_vf__ __aicore__ __launch_bounds__(kNumTokensPerTask * warpSize) void load_combine_task_metadata(
        __ubuf__ ub_layout_t* ub, __gm__ const int* src_metadata, __gm__ const uint32_t* topk_weights,
        const CombineTask task, const int stage_idx) {
    EP_STATIC_ASSERT(kNumTopk > 0 and kNumTopk <= warpSize);

    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto token_idx = thread_idx / warpSize;
    const auto lane_idx = thread_idx % warpSize;
    const auto valid_token = token_idx < task.num_tokens;
    const auto gm_token_metadata = src_metadata + (task.rank_slot_idx + token_idx * kNumVecCores) * ub_layout_t::kNumMetadataElems;
    int slot_idx = -1;
    // load metadata from GM to register
    #pragma unroll
    for (int metadata_idx = lane_idx; metadata_idx < ub_layout_t::kNumMetadataElems; metadata_idx += warpSize) {
        const auto metadata_value = valid_token ? gm_token_metadata[metadata_idx] : -1;
        if (metadata_idx < kNumTopk)
            slot_idx = metadata_value;
        else
            ub->metadata[stage_idx][token_idx][metadata_idx] = metadata_value;
    }

    // write compacted metadata to ub (remove all -1 value and write only the valid slot_idx)
    const auto valid_slot_mask = asc_ballot(slot_idx >= 0);
    const auto num_slots = __popc(valid_slot_mask);
    if (slot_idx >= 0) {
        const auto packed_idx = __popc(valid_slot_mask & ((1U << lane_idx) - 1));
        ub->metadata[stage_idx][token_idx][packed_idx] = slot_idx;
    }
    if (lane_idx == 0)
        ub->metadata[stage_idx][token_idx][ub_layout_t::kNumSlotsMetadataIdx] = num_slots;

    // copy topk weights
    if constexpr (kHasTopkWeights) {
        if (valid_token and lane_idx < ub_layout_t::kNumTopkWeightElems) {
            const auto weight = lane_idx < kNumTopk and slot_idx >= 0 ? topk_weights[slot_idx] : 0;
            const auto weights = reinterpret_cast<__ubuf__ uint32_t*>(
                ub->metadata[stage_idx][token_idx] + ub_layout_t::kNumUbWeightOffset);
            weights[lane_idx] = weight;
        }
    }
}

template <int kNumRanks, int kNumTopk, int kHidden, int kNumMaxTokensPerRank, int kNumVecCores,
          int64_t kNumTimeoutCycles, int kNumUbBytes,
          bool kDoBarrier = false, bool kHasTopkWeights = true>
__global__ __vector__ void combine_impl(__gm__ bfloat16_t* x, __gm__ float* topk_weights, __gm__ int* src_metadata,
                                        __gm__ int* psum_num_recv_tokens_per_rank, __gm__ uint8_t* combine_recv_buffer,
                                        __gm__ uint8_t* /*send_buffer*/, __gm__ void* workspace, __gm__ void* device_context_ptr,
                                        const int rank_idx) {
    AscendC::InitSocState();
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);

    constexpr auto kNumTokensPerTask = kCombineTokensPerTask;
    constexpr auto kNumStages = kCombineStages;
    constexpr auto kOutputCacheMode = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    using UBLayout = CombineUBLayout<kNumRanks, kNumTopk, kHidden, kNumTokensPerTask, kNumStages, kNumUbBytes>;
    using HiddenReducer = typename UBLayout::HiddenReducer;
    EP_STATIC_ASSERT(offsetof(UBLayout, hidden) == UBLayout::kNumFixedBytes);
    constexpr auto kNumTokenBytes = UBLayout::kNumTokenBytes;

    EP_STATIC_ASSERT(kNumTokensPerTask > 0);
    EP_STATIC_ASSERT(kNumTokensPerTask <= 8);
    EP_STATIC_ASSERT(kNumTopk <= UBLayout::kNumHiddenRingSlots, "Combine UB cannot hold top-k inputs");
    EP_STATIC_ASSERT(kNumVecCores > 0);
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);
    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);

    const auto topk_weight_u32 = reinterpret_cast<__gm__ uint32_t*>(topk_weights);
    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    auto& signals = *static_cast<__gm__ layout::EPSignals*>(workspace);

    EP_STATIC_ASSERT(sizeof(UBLayout) <= kNumUbBytes, "Combine task stages and hidden ring exceed UB capacity");
    __ubuf__ UBLayout* ub = 0;

    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false>(
        signals.barrier_signals, *device_context, vec_core_idx, rank_idx);

    Bitset<kNumRanks> active_ranks = {};

    int num_total_tasks = 0;

    const auto remaining_tokens = ub->remaining_tokens;
    const auto rank_next_recv_slot_idx = ub->rank_next_recv_slot_idx;
    for (int src_rank_idx = 0; src_rank_idx < kNumRanks; ++ src_rank_idx) {
        const auto recv_slot_idx = src_rank_idx == 0 ? 0 : psum_num_recv_tokens_per_rank[src_rank_idx - 1];
        const auto num_tokens = psum_num_recv_tokens_per_rank[src_rank_idx] - recv_slot_idx;
        // Stagger the first token across vector cores and source ranks.
        const auto start_idx = (vec_core_idx + src_rank_idx * math::ceil_div(kNumVecCores, kNumRanks)) % kNumVecCores;
        const auto num_iters = start_idx < num_tokens ? math::ceil_div(num_tokens - start_idx, kNumVecCores) : 0;
        remaining_tokens[src_rank_idx] = num_iters;
        rank_next_recv_slot_idx[src_rank_idx] = recv_slot_idx + start_idx;
        if (num_iters > 0)
            active_ranks.set(src_rank_idx);
        num_total_tasks += math::ceil_div(num_iters, kNumTokensPerTask);
    }

    // Stagger the round-robin peer order across ranks and vector cores.
    int16_t next_rank_idx = (rank_idx + vec_core_idx + 1) % kNumRanks;
    const auto get_task = [&]() __aicore__ {
        auto task_rank_idx = next_rank_idx;
        if (remaining_tokens[task_rank_idx] == 0)
            task_rank_idx = active_ranks.find(next_rank_idx);
        const auto rank_slot_idx = rank_next_recv_slot_idx[task_rank_idx];
        int16_t num_task_tokens = math::min(kNumTokensPerTask, remaining_tokens[task_rank_idx]);
        rank_next_recv_slot_idx[task_rank_idx] += num_task_tokens * kNumVecCores;
        remaining_tokens[task_rank_idx] -= num_task_tokens;
        if (remaining_tokens[task_rank_idx] == 0)
            active_ranks.clear(task_rank_idx);
        next_rank_idx = task_rank_idx + 1 == kNumRanks ? 0 : task_rank_idx + 1;
        return CombineTask{task_rank_idx, num_task_tokens, rank_slot_idx};
    };

    HiddenReducer reducer(&ub->hidden);
    CombineTask fetched_tasks[kNumStages];
    const auto prefetch_task_metadata = [&](const uint8_t stage_idx, const int task_idx) __aicore__ {
        if (task_idx >= num_total_tasks)
            return;
        const auto task = get_task();
        fetched_tasks[stage_idx] = task;
        asc_vf_call<load_combine_task_metadata<kNumTopk, kNumVecCores, kNumTokensPerTask, UBLayout, kHasTopkWeights>>(
            dim3(kNumTokensPerTask * warpSize, 1, 1), ub, src_metadata, topk_weight_u32, task, stage_idx);
        asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(stage_idx));
    };

    #pragma unroll 1
    for (uint8_t stage_idx = 0; stage_idx < kNumStages; ++ stage_idx) {
        prefetch_task_metadata(stage_idx, stage_idx);
    }

    uint8_t stage_idx = 0;
    for (int task_iter_idx = 0; task_iter_idx < num_total_tasks; ++ task_iter_idx) {
        const auto current_task = fetched_tasks[stage_idx];
        const auto num_stage_tokens = current_task.num_tokens;
        const auto event_idx = static_cast<event_t>(stage_idx);

        asc_sync_wait(PIPE_V, PIPE_S, event_idx);
        if constexpr (kHasTopkWeights) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, event_idx);
            asc_sync_wait(PIPE_V, PIPE_MTE3, event_idx);
        }
        const auto task_recv_buffer = layout::get_sym_ptr(
            signals.barrier_signals, *device_context, combine_recv_buffer, current_task.rank_idx);
        for (int token_idx = 0; token_idx < num_stage_tokens; ++ token_idx) {
            const auto meta = ub->metadata[stage_idx][token_idx];
            const auto src_token_idx = meta[kNumTopk] - current_task.rank_idx * kNumMaxTokensPerRank;
            const auto subslot_idx = kNumRanks < kNumTopk ? rank_idx : meta[kNumTopk + 1];
            const auto combine_slot_idx = subslot_idx * kNumMaxTokensPerRank + src_token_idx;
            const auto output = task_recv_buffer + static_cast<int64_t>(combine_slot_idx) * kNumTokenBytes;
            const auto output_addr = reinterpret_cast<__gm__ bfloat16_t*>(output);
            const auto num_slots = meta[UBLayout::kNumSlotsMetadataIdx];
            if (num_slots == 1) {
                reducer.load_next_token(x + static_cast<int64_t>(meta[0]) * kHidden,
                                        asc_load_l2_cache_mode::NOTALLOC_KEEP);
                reducer.store_last_token(output_addr, kOutputCacheMode);
            } else if (num_slots > 1) {
                reducer.load_first_2_token(x, meta[0], meta[1], asc_load_l2_cache_mode::NOTALLOC_KEEP);
                for (int slot_idx = 2; slot_idx < num_slots; ++ slot_idx)
                    reducer.load_next_token(x + static_cast<int64_t>(meta[slot_idx]) * kHidden,
                                           asc_load_l2_cache_mode::NOTALLOC_KEEP);
                reducer.reduce(num_slots);
                reducer.store_last_token(output_addr, kOutputCacheMode);
            }
            if constexpr (kHasTopkWeights) {
                asc_copy_ub2gm_align(
                    output + UBLayout::kNumHiddenBytes,
                    reinterpret_cast<__ubuf__ uint8_t*>(meta + UBLayout::kNumUbWeightOffset),
                    1, UBLayout::kNumTopkWeightBytes,
                    kOutputCacheMode, 0, 0);
            }
        }

        if constexpr (kHasTopkWeights) {
            // MTE3 must finish reading weights before SIMT reuses this metadata stage.
            asc_sync_notify(PIPE_MTE3, PIPE_V, event_idx);
            asc_sync_wait(PIPE_MTE3, PIPE_V, event_idx);
        }
        prefetch_task_metadata(stage_idx, task_iter_idx + kNumStages);

        stage_idx = stage_idx + 1 == kNumStages ? 0 : stage_idx + 1;
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);

    // Join all AIVs before core zero advertises the rank's completed writes.
    if constexpr (kDoBarrier)
        comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, true, true, true, kNumVecCores>(
            signals.barrier_signals, *device_context, vec_core_idx, rank_idx);
}

}  // namespace deep_ep::decode
