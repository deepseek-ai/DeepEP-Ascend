#pragma once

#include <climits>

#include <kernel_operator.h>
#include <simt_api/asc_simt.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

#include <deep_ep/comm/barrier.hpp>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/comm/handle.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/common/reduction.hpp>
#include <deep_ep/common/simt.hpp>
#include <deep_ep/impls/ep/dispatch_direct_layout.hpp>

namespace deep_ep::decode {

template <int kNumExperts, int kNumRanks, int kNumEntries>
struct alignas(kNumUbAlignmentBytes) DispatchUBLayout {
    int expert_histogram[kNumExperts];
    int rank_histogram[kNumRanks], rank_psum[kNumRanks];
    int sgep_idx[kNumEntries], dst_rank_idx[kNumEntries], dst_slot_idx[kNumEntries];
    // A fresh handle also carries the SGE mapping used by native cached dispatch.
    int lsqe_counter, lsqe_base_idx[kNumRanks];
    volatile int routing_ready, metadata_ready;
};

template <typename ub_layout_t, int kNumHiddenBytes, int kNumSFPacks, int kNumTopk,
          int kNumMaxTokensPerVecCore, int kNumUbBytes, bool kCachedMode>
struct UBLayoutWithBuffer {
    static constexpr int kNumMetadataTokenBytes =
        layout::TokenLayout(0, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode).get_num_bytes();
    static constexpr int kNumHiddenMTEStageBytes = math::align(kNumHiddenBytes, kNumUbAlignmentBytes);
    static constexpr auto kStages = get_dispatch_buffer_stages(
        kNumUbBytes - static_cast<int64_t>(sizeof(ub_layout_t)), kNumHiddenMTEStageBytes, kNumMetadataTokenBytes,
        kNumMaxTokensPerVecCore);
    EP_STATIC_ASSERT(kStages.fits(), "Insufficient dispatch UB buffer space");
    static constexpr int kNumTokensPerMetadataMTE = kStages.tokens_per_metadata_stage;
    static constexpr int kNumMetadataMTEStageBytes = kNumTokensPerMetadataMTE * kNumMetadataTokenBytes;
    static constexpr int kNumMetadataMTEStages = kStages.num_metadata_stages;
    static constexpr int kNumHiddenMTEStages = kStages.num_hidden_stages;

    ub_layout_t workspace;
    alignas(kNumUbAlignmentBytes) uint8_t metadata[kNumMetadataMTEStages][kNumMetadataMTEStageBytes];
    alignas(kNumUbAlignmentBytes) uint8_t hidden[kNumHiddenMTEStages][kNumHiddenMTEStageBytes];
};

template <int kNumMaxTokensPerRank,
          int kNumRanks, int kNumExperts, int kNumTopk, int kExpertAlignment,
          bool kCachedMode, bool kDoCPUSync, int kNumVecCores, int kNumThreads,
          int kNumSGEPairsPerSQE,
          int64_t kNumTimeoutCycles,
          int kNumExpertsPerRank = kNumExperts / kNumRanks,
          int kNumMaxTokensPerVecCore = math::ceil_div(kNumMaxTokensPerRank, kNumVecCores),
          int kNumWarps = kNumThreads / warpSize,
          typename ub_layout_t = DispatchUBLayout<kNumExperts, kNumRanks, kNumMaxTokensPerVecCore * kNumTopk>>
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void simt_persistent_worker(
    const layout::EPWorkspaceLayout workspace_layout, const layout::EPWorkspaceLayout host_workspace_layout,
    __ubuf__ ub_layout_t* ub_layout,
    __gm__ const layout::DeviceContext* device_context,
    __gm__ const int64_t* topk_idx,
    __gm__ int* cumulative_local_expert_recv_stats,
    __gm__ int* psum_num_recv_tokens_per_rank,
    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* num_unaligned_recv_tokens_per_expert,
    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,
    const int num_tokens, const int vec_core_idx, const int rank_idx) {
    const auto error_status = layout::DeviceContext::get_error_status(*device_context);
    const int thread_idx = static_cast<int>(threadIdx.x);
    const int warp_idx = thread_idx / warpSize;
    const int lane_idx = thread_idx % warpSize;

    // Checks
    EP_STATIC_ASSERT(kNumExperts <= kNumThreads);
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads);
    EP_STATIC_ASSERT(kNumVecCores > 1);
    EP_STATIC_ASSERT(kNumTopk > 0 and kNumTopk <= warpSize);

    if constexpr (not kCachedMode) {
        if (thread_idx == 0)
            ub_layout->lsqe_counter = 0;
        if (thread_idx < kNumExperts)
            ub_layout->expert_histogram[thread_idx] = 0;
        if (thread_idx < kNumRanks)
            ub_layout->rank_histogram[thread_idx] = 0;
        asc_syncthreads();
    }

    // Each AIV owns a bounded contiguous token range, including the final partial range.
    if constexpr (kCachedMode) {
        // Direct writes only need the cached destination rank and slot.
        const auto num_entries = math::max(0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore)) * kNumTopk;
        for (int entry_idx = thread_idx; entry_idx < num_entries; entry_idx += kNumThreads) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + entry_idx / kNumTopk;
            const auto topk_offset = token_idx * kNumTopk + entry_idx % kNumTopk;
            const auto dst_slot_idx = dst_buffer_slot_idx[topk_offset];
            const auto dst_rank_idx = dst_slot_idx >= 0 ? static_cast<int>(topk_idx[topk_offset]) / kNumExpertsPerRank : -1;
            ub_layout->dst_rank_idx[entry_idx] = dst_rank_idx;
            ub_layout->dst_slot_idx[entry_idx] = dst_slot_idx;
        }
    } else {
        // If topk is small, a single warp can scan multiple tokens
        static constexpr int num_threads_per_group = kNumTopk == 1 ? 1 : 1 << (32 - __builtin_clz(static_cast<unsigned>(kNumTopk - 1)));
        static constexpr int num_groups_per_wave = kNumThreads / num_threads_per_group;
        const int group_idx = thread_idx / num_threads_per_group;
        const int group_lane_idx = thread_idx % num_threads_per_group;
        const auto routing_group_mask =
            (0xffffffffu >> (warpSize - num_threads_per_group))
            << (lane_idx / num_threads_per_group * num_threads_per_group);
        // Count expert routes and assign one destination slot per token and rank.
        const auto num_core_tokens = math::max(0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore));
        const auto num_iterations = math::align(num_core_tokens, num_groups_per_wave);
        for (int i = group_idx; i < num_iterations; i += num_groups_per_wave) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto entry_idx = i * kNumTopk + group_lane_idx;

            if (i < kNumMaxTokensPerVecCore and token_idx < num_tokens) {
                // Load expert indices and atomic add on expert histogram
                int dst_expert_idx = -1;
                if (group_lane_idx < kNumTopk)
                    dst_expert_idx = static_cast<int>(topk_idx[token_idx * kNumTopk + group_lane_idx]);
                if (dst_expert_idx >= 0)
                    asc_atomic_add(ub_layout->expert_histogram + dst_expert_idx, 1);

                // Deduplicate into rank indices, allocate SGEs and store rank indices
                auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                dst_rank_idx = simt::deduplicate<kNumRanks>(dst_rank_idx, lane_idx, routing_group_mask) ? dst_rank_idx : -1;
                if (dst_rank_idx >= 0)
                    ub_layout->sgep_idx[entry_idx] = asc_atomic_add(ub_layout->rank_histogram + dst_rank_idx, 1);
                if (group_lane_idx < kNumTopk)
                    ub_layout->dst_rank_idx[entry_idx] = dst_rank_idx;
            }
        }
        asc_syncthreads();

        // Reserve logical SQE ranges for native cached dispatch.
        if (thread_idx < kNumRanks) {
            const auto peer_rank_idx = (rank_idx + thread_idx) % kNumRanks;
            if (peer_rank_idx != rank_idx) {
                ub_layout->lsqe_base_idx[peer_rank_idx] = asc_atomic_add(
                    &ub_layout->lsqe_counter,
                    math::ceil_div(ub_layout->rank_histogram[peer_rank_idx], kNumSGEPairsPerSQE));
            }
        }

        // Reduce all vector cores' expert histogram results.
        if (thread_idx < kNumExperts) {
            const auto count = ub_layout->expert_histogram[thread_idx];
            asc_atomic_add(
                workspace_layout.get_local_expert_histogram_ptr(thread_idx),
                reduction::kReductionIdentity | count);
        }

        EP_STATIC_ASSERT(kNumVecCores <= 2 * warpSize and kNumVecCores <= kNumMaxVecCores);
        if (thread_idx < kNumRanks) {
            // local-rank-histogram[kNumVecCores, kNumRanks]
            auto ptr = workspace_layout.get_local_rank_histogram_ptr(vec_core_idx, thread_idx);
            *ptr = reduction::kReductionIdentity | ub_layout->rank_histogram[thread_idx];
            asc_threadfence();
        }
        asc_syncthreads();
        // calculate prefix sum of rank counts
        // local-rank-histogram-new[i, j] = \sum_{k=0}^{i-1} local-rank-histogram[k, j]
        for (int peer_idx = vec_core_idx + warp_idx * kNumVecCores; peer_idx < kNumRanks; peer_idx += kNumVecCores * kNumWarps) {
            const auto lower_ptr = workspace_layout.get_local_rank_histogram_ptr(lane_idx, peer_idx);
            const auto upper_ptr = workspace_layout.get_local_rank_histogram_ptr(lane_idx + warpSize, peer_idx);
            int lower = 0, upper = 0;
            if (lane_idx < kNumVecCores)
                lower = reduction::get_reduction_value(reduction::simt::wait_ready(lower_ptr, 1));
            const auto lower_sum = simt::warp_inclusive_sum(lower, lane_idx);
            const auto lower_total = simt::exchange(lower_sum, warpSize - 1);
            if (lane_idx + warpSize < kNumVecCores)
                upper = reduction::get_reduction_value(reduction::simt::wait_ready(upper_ptr, 1));
            const auto upper_sum = simt::warp_inclusive_sum(upper, lane_idx);
            const auto upper_total = simt::exchange(upper_sum, warpSize - 1);
            // Finish reading both halves before replacing counts with prefixes.
            asc_threadfence();
            if (lane_idx == 0)
                ub_layout->rank_psum[peer_idx] = lower_total + upper_total;
            if (lane_idx < kNumVecCores)
                *lower_ptr = 2 * reduction::kReductionIdentity | (lower_sum - lower);
            if (lane_idx + warpSize < kNumVecCores)
                *upper_ptr = 2 * reduction::kReductionIdentity | (lower_total + upper_sum - upper);
        }
        // obtain the final psum of rank counts
        // rank-hist[rank_idx] = local-rank-histogram-new[vec_core_idx, rank_idx]
        if (thread_idx < kNumRanks) {
            const auto ptr = workspace_layout.get_local_rank_histogram_ptr(vec_core_idx, thread_idx);
            ub_layout->rank_histogram[thread_idx] = reduction::get_reduction_value(reduction::simt::wait_ready(ptr, 2));
            *ptr = 0;
        }
        asc_syncthreads();

        // Preserve the slot and SGE indices expected by native cached dispatch.
        for (int i = group_idx; i < num_iterations; i += num_groups_per_wave) {
            const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
            const auto entry_idx = i * kNumTopk + group_lane_idx;
            if (i < kNumMaxTokensPerVecCore and token_idx < num_tokens and group_lane_idx < kNumTopk) {
                const auto dst_rank_idx = ub_layout->dst_rank_idx[entry_idx];
                int dst_slot_idx = -1, global_sgep_idx = -1;
                if (dst_rank_idx >= 0) {
                    const auto sgep_idx = ub_layout->sgep_idx[entry_idx];
                    dst_slot_idx = ub_layout->rank_histogram[dst_rank_idx] + sgep_idx;
                    if (dst_rank_idx != rank_idx)
                        global_sgep_idx = ub_layout->lsqe_base_idx[dst_rank_idx] * kNumSGEPairsPerSQE + sgep_idx;
                }
                ub_layout->dst_slot_idx[entry_idx] = dst_slot_idx;
                dst_buffer_slot_idx[token_idx * kNumTopk + group_lane_idx] = dst_slot_idx;
                dst_gsge_idx[token_idx * kNumTopk + group_lane_idx] = global_sgep_idx;
            }
        }
    }
    asc_syncthreads();
    if (thread_idx == 0)
        ub_layout->routing_ready = 1;

    if constexpr (not kCachedMode) {
        // scatter rank counts to remote ranks
        for (int peer_idx = vec_core_idx + thread_idx * kNumVecCores; peer_idx < kNumRanks; peer_idx += kNumVecCores * kNumThreads) {
            auto ptr = layout::get_sym_ptr(
                workspace_layout.get_barrier_signals(), *device_context,
                workspace_layout.get_remote_rank_histogram_ptr(rank_idx),
                peer_idx
            );
            *ptr = reduction::make_reduction_status(kNumVecCores, static_cast<int>(ub_layout->rank_psum[peer_idx]));
        }
    }

    while (ub_layout->metadata_ready != 1)
        simt::nop<15>();
    asc_syncthreads();

    if constexpr (kCachedMode)
        return;

    // Expert reduction: wait for all vector cores, send to remote and clean reduction workspace
    if (vec_core_idx == 0 and thread_idx < kNumExperts) {
        const auto status = reduction::simt::wait_ready(
            workspace_layout.get_local_expert_histogram_ptr(thread_idx), kNumVecCores);

        // Send to the responsible rank
        const auto dst_rank_idx = thread_idx / kNumExpertsPerRank;
        const auto num_local_tokens = reduction::get_reduction_value(status);
        const auto dst_expert_idx = thread_idx - dst_rank_idx * kNumExpertsPerRank;
        asc_atomic_add(
            layout::get_sym_ptr(workspace_layout.get_barrier_signals(), *device_context,
                                workspace_layout.get_remote_expert_histogram_ptr(dst_expert_idx), dst_rank_idx),
            reduction::kReductionIdentity | num_local_tokens
        );

        // Clean for later usages
        *workspace_layout.get_local_expert_histogram_ptr(thread_idx) = 0;
    }

    // Expert reduction: wait for all ranks' arrival
    if (vec_core_idx == 0 and thread_idx < kNumExpertsPerRank) {
        const auto status = reduction::simt::wait_ready<kNumTimeoutCycles>(
            workspace_layout.get_remote_expert_histogram_ptr(thread_idx), kNumRanks, error_status);

        // Record the token count into UB, GM and host buffers
        // TODO: the results to host may be not aligned
        const auto num_recv_tokens = reduction::get_reduction_value(status);
        if constexpr (kDoCPUSync) {
            *host_workspace_layout.get_host_expert_count_ptr(thread_idx) =
                reduction::make_reduction_status(kNumRanks, math::align(num_recv_tokens, kExpertAlignment));
        }
        num_unaligned_recv_tokens_per_expert[thread_idx] = num_recv_tokens;
        ub_layout->expert_histogram[thread_idx] = num_recv_tokens;
        if (cumulative_local_expert_recv_stats != nullptr)
            asc_atomic_add(cumulative_local_expert_recv_stats + thread_idx, num_recv_tokens);

        // Clean for later usages
        *workspace_layout.get_remote_expert_histogram_ptr(thread_idx) = 0;
    }

    // Rank reduction: wait for all vector cores, send to remote, wait for all ranks and clean reduction workspace
    if (vec_core_idx == 1 and thread_idx < kNumRanks) {
        // Wait remote arrival
        ub_layout->rank_psum[thread_idx] = reduction::get_reduction_value(
            reduction::simt::wait_ready<kNumTimeoutCycles>(
                workspace_layout.get_remote_rank_histogram_ptr(thread_idx), kNumVecCores, error_status));

        // Clean workspace for next usages
        *workspace_layout.get_remote_rank_histogram_ptr(thread_idx) = 0;
    }
    asc_syncthreads();

    // Create expert psum layout
    if (vec_core_idx == 0 and thread_idx < warpSize) {
        int inclusive_psum = 0;
        #pragma unroll
        for (int i = 0; i < math::ceil_div(kNumExpertsPerRank, warpSize); ++ i) {
            const auto idx = i * warpSize + thread_idx;
            const auto value = idx < kNumExpertsPerRank ? ub_layout->expert_histogram[idx] : 0;
            const auto aligned = math::align(value, kExpertAlignment);
            const auto inclusive_warp_psum = simt::warp_inclusive_sum(aligned, thread_idx);
            const auto exclusive_warp_psum = inclusive_warp_psum - aligned;

            // Store into global memory
            // NOTES: elements in psum are aligned, but the current value is not aligned
            if (idx < kNumExpertsPerRank)
                psum_num_recv_tokens_per_expert[idx] = inclusive_psum + exclusive_warp_psum + value;

            // Maintain in-loop psum
            inclusive_psum += simt::exchange(inclusive_warp_psum, warpSize - 1);
        }
    }

    // Create rank psum layout
    if (vec_core_idx == 1 and thread_idx < warpSize) {
        int inclusive_psum = 0;
        #pragma unroll
        for (int i = 0; i < math::ceil_div(kNumRanks, warpSize); ++ i) {
            const auto idx = i * warpSize + lane_idx;
            const auto value = idx < kNumRanks ? ub_layout->rank_psum[idx] : 0;
            const auto inclusive_warp_psum = simt::warp_inclusive_sum(value, lane_idx);
            const auto psum = inclusive_psum + inclusive_warp_psum;

            // Write global memory
            if (idx < kNumRanks) {
                psum_num_recv_tokens_per_rank[idx] = psum;
                if constexpr (kDoCPUSync) {
                    *host_workspace_layout.get_host_rank_count_ptr(idx) =
                        reduction::make_reduction_status(kNumRanks, value);
                }
            }

            // Maintain in-loop psum
            inclusive_psum += simt::exchange(inclusive_warp_psum, warpSize - 1);
        }
    }
}

template <int kNumRanks, int kNumExperts, int kNumTopk,
          int kExpertAlignment, bool kCachedMode, bool kDoCPUSync,
          int kNumVecCores,
          int kNumHiddenBytes, int kNumSFPacks, int kNumMaxTokensPerRank, int kNumUbBytes,
          int64_t kNumTimeoutCycles, bool kDoBarrier = false,
          int kNumMaxTokensPerVecCore = math::ceil_div(kNumMaxTokensPerRank, kNumVecCores),
          int kNumSGEPairsPerSQE = 6>
__global__ __vector__ void dispatch_impl(
    __gm__ void* x, __gm__ sf_pack_t* /*sf*/,
    __gm__ int64_t* topk_idx, __gm__ float* topk_weights,
    __gm__ uint8_t* /*metadata_send_buffer*/,
    __gm__ int* cumulative_local_expert_recv_stats,
    __gm__ int* psum_num_recv_tokens_per_rank,
    __gm__ int* psum_num_recv_tokens_per_expert, __gm__ int* num_unaligned_recv_tokens_per_expert,
    __gm__ int* dst_buffer_slot_idx, __gm__ int* dst_gsge_idx,
    __gm__ void* buffer, __gm__ void* workspace, __gm__ void* host_workspace,
    __gm__ void* device_context_ptr,
    const int rank_idx,
    const int num_tokens,
    const int /*sf_token_stride*/,
    const int /*sf_hidden_stride*/) {
    // TODO(HUAWEI): kernel launch & init SoC cost 1.9 us, which is slow
    AscendC::InitSocState();
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);

    // Checks
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxEPRanks);
    EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0);
    EP_STATIC_ASSERT(math::is_power_of_2(kExpertAlignment));
    EP_STATIC_ASSERT(kNumVecCores > 0);
    EP_STATIC_ASSERT(kNumTopk > 0);
    EP_STATIC_ASSERT(kNumMaxTokensPerRank > 0);
    EP_STATIC_ASSERT(kNumMaxTokensPerVecCore > 0);
    EP_STATIC_ASSERT(kNumSGEPairsPerSQE <= handle::kNumMaxSGEPairsPerSQE);
    EP_STATIC_ASSERT(kNumRanks <= reduction::kReductionMaxHighCount and kNumVecCores <= reduction::kReductionMaxHighCount,
                     "Reduction arrival count exceeds 8 bits");
    static constexpr int64_t kMaxExpertRows = static_cast<int64_t>(kNumMaxTokensPerRank) * kNumRanks;
    EP_STATIC_ASSERT(kMaxExpertRows <= reduction::kReductionMaxLowCount,
                     "Per-expert token count exceeds the 24-bit reduction value");
    EP_STATIC_ASSERT(not kDoCPUSync or math::align<int64_t>(kMaxExpertRows, kExpertAlignment) <= reduction::kReductionMaxLowCount,
                     "Aligned expert count exceeds the 24-bit host notification value");
    EP_STATIC_ASSERT(math::align<int64_t>(kMaxExpertRows * math::min(kNumTopk, kNumExperts / kNumRanks) +
                         static_cast<int64_t>(kExpertAlignment - 1) * (kNumExperts / kNumRanks), kExpertAlignment) <= INT_MAX,
                     "Expanded token count including expert padding overflows int");
    EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= kNumMaxTokensPerRank);

    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace);
    const auto host_workspace_layout = layout::EPWorkspaceLayout(host_workspace);

    // Token and buffer layouts
    // Cached dispatch reuses source metadata from the handle.
    constexpr auto token_layout = layout::TokenLayout(
        kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode);
    const auto recv_buffer = layout::BufferLayout(
        token_layout, kNumRanks, kNumMaxTokensPerRank,
        math::advance_ptr<void>(buffer, 0)
    ).get_rank_buffer(rank_idx);

    // Assign unified buffer
    using ub_layout_t = DispatchUBLayout<kNumExperts, kNumRanks, kNumMaxTokensPerVecCore * kNumTopk>;
    EP_STATIC_ASSERT(sizeof(ub_layout_t) == get_dispatch_routing_workspace_bytes(
                         kNumRanks, kNumExperts, kNumMaxTokensPerVecCore, kNumTopk),
                     "Direct dispatch host routing workspace differs from the device layout");
    using ub_layout_with_buffer_t = UBLayoutWithBuffer<ub_layout_t, kNumHiddenBytes, kNumSFPacks,
        kNumTopk, kNumMaxTokensPerVecCore, kNumUbBytes, kCachedMode>;
    EP_STATIC_ASSERT(sizeof(ub_layout_with_buffer_t) <= kNumUbBytes, "Dispatch buffers exceed UB capacity");
    constexpr auto kNumMetadataMTEStages = ub_layout_with_buffer_t::kNumMetadataMTEStages;
    constexpr auto kNumHiddenMTEStages = ub_layout_with_buffer_t::kNumHiddenMTEStages;
    constexpr auto kNumTokensPerMetadataMTE = ub_layout_with_buffer_t::kNumTokensPerMetadataMTE;
    EP_STATIC_ASSERT(ub_layout_with_buffer_t::kStages.keeps_metadata_in_ub(kNumSFPacks, kNumMaxTokensPerVecCore),
                     "Direct dispatch keeps token metadata in UB");
    const auto ub = reinterpret_cast<__ubuf__ ub_layout_with_buffer_t*>(0);
    const auto ub_layout = &ub->workspace;
    const auto metadata_token_layout = layout::TokenLayout(
        0, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, not kCachedMode);
    const auto ub_metadata_buffer = layout::BufferLayout(
        metadata_token_layout, kNumMetadataMTEStages, kNumTokensPerMetadataMTE,
        math::advance_ptr<void>(ub->metadata, 0)
    );

    // Barrier before dispatch
    // NOTES: this costs 4 us (8 ranks)
    // NOTES: marking is for aligning different ranks' time
#if defined(ASCENDC_TRACE_ON)
    static constexpr uint16_t kTraceBarrierBefore = 0x101;
    static constexpr uint16_t kTraceBarrierAfter = 0x102;
    if (vec_core_idx == 0)
        asc_mark_stamp<PIPE_S>(kTraceBarrierBefore);
#endif
    comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles, false>(
        workspace_layout.get_barrier_signals(), *device_context, vec_core_idx, rank_idx);
#if defined(ASCENDC_TRACE_ON)
    if (vec_core_idx == 0)
        asc_mark_stamp<PIPE_S>(kTraceBarrierAfter);
#endif

    {
        static constexpr int kNumThreads = 512;
        ub_layout->routing_ready = 0;
        ub_layout->metadata_ready = 0;

        // Fence S -> V
        asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
        asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));

        // Call VF
        // TODO(HUAWEI): launching this VF costs 0.5 us, which is slow
        asc_vf_call<
            simt_persistent_worker<kNumMaxTokensPerRank, kNumRanks, kNumExperts, kNumTopk, kExpertAlignment, kCachedMode, kDoCPUSync,
                                   kNumVecCores, kNumThreads, kNumSGEPairsPerSQE, kNumTimeoutCycles>>(
            dim3(kNumThreads, 1, 1),
            workspace_layout, host_workspace_layout, ub_layout, device_context,
            topk_idx, cumulative_local_expert_recv_stats,
            psum_num_recv_tokens_per_rank, psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert,
            dst_buffer_slot_idx, dst_gsge_idx,
            num_tokens, vec_core_idx, rank_idx
        );
    }

    auto preload_metadata = [&](const int token_idx, const int stage_idx) __aicore__ {
        const auto ub_metadata = ub_metadata_buffer.get_token_buffer(stage_idx * kNumTokensPerMetadataMTE);
        const auto ub_token_bytes = static_cast<uint32_t>(metadata_token_layout.get_num_bytes());
        const auto num_tokens_in_stage = math::min(
            kNumTokensPerMetadataMTE,
            math::max(0, math::min(num_tokens, (vec_core_idx + 1) * kNumMaxTokensPerVecCore) - token_idx));

        // Load this AIV's contiguous token range at the selected UB pitch.
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        if constexpr (not kCachedMode) {
            asc_copy_gm2ub_align(
                ub_metadata.template get_topk_idx_ptr<__ubuf__ uint8_t>(),
                math::advance_ptr<__gm__ uint8_t>(topk_idx, static_cast<int64_t>(token_idx) * kNumTopk * sizeof(int64_t)),
                /* n_burst= */ static_cast<uint16_t>(num_tokens_in_stage),
                /* len_burst= */ kNumTopk * sizeof(int64_t),
                /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                /* enable_constant_pad= */ false,
                /* l2_cache_mode= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                /* src_stride= */ static_cast<uint64_t>(kNumTopk) * sizeof(int64_t),
                /* dst_stride= */ ub_token_bytes
            );
        }
        if (topk_weights != nullptr) {
            asc_copy_gm2ub_align(
                ub_metadata.template get_topk_weights_ptr<__ubuf__ float>(), topk_weights + token_idx * kNumTopk,
                /* n_burst= */ static_cast<uint16_t>(num_tokens_in_stage),
                /* len_burst= */ kNumTopk * sizeof(float),
                /* left_padding_num= */ 0, /* right_padding_num= */ 0,
                /* enable_constant_pad= */ false,
                /* l2_cache_mode= */ static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                /* src_stride= */ static_cast<uint64_t>(kNumTopk) * sizeof(float),
                /* dst_stride= */ ub_token_bytes
            );
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(stage_idx));
    };

    // Preload token metadata while SIMT assigns destination slots.
    EP_STATIC_ASSERT(kNumMetadataMTEStages <= 8, "Insufficient metadata events");
    EP_STATIC_ASSERT(kNumHiddenMTEStages > 0 and kNumHiddenMTEStages <= 8, "Insufficient hidden-buffer events");
    EP_STATIC_ASSERT(kNumTokensPerMetadataMTE > 0);
    const auto num_tokens_for_vec_core = math::max(
        0, math::min(kNumMaxTokensPerVecCore, num_tokens - vec_core_idx * kNumMaxTokensPerVecCore));
    const auto num_metadata_batches = math::ceil_div(num_tokens_for_vec_core, kNumTokensPerMetadataMTE);
    // The entire metadata set fits in UB; each batch owns one stage until the direct writes finish.
    for (int stage_idx = 0; stage_idx < num_metadata_batches; ++ stage_idx)
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    for (int stage_idx = 0; stage_idx < num_metadata_batches; ++ stage_idx)
        preload_metadata(vec_core_idx * kNumMaxTokensPerVecCore + stage_idx * kNumTokensPerMetadataMTE, stage_idx);

    // Prepare metadata while SIMT computes the routing slots.
    for (int stage_idx = 0; stage_idx < num_metadata_batches; ++ stage_idx) {
        const auto first_metadata_idx = stage_idx * kNumTokensPerMetadataMTE;
        const auto num_tokens_in_stage = math::min(kNumTokensPerMetadataMTE, num_tokens_for_vec_core - first_metadata_idx);
        asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(stage_idx));
        if constexpr (not kCachedMode) {
            for (int i = 0; i < num_tokens_in_stage; ++ i) {
                const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + first_metadata_idx + i;
                const auto ub_metadata = ub_metadata_buffer.get_token_buffer(stage_idx * kNumTokensPerMetadataMTE + i);
                *ub_metadata.template get_src_token_global_idx_ptr<__ubuf__ int>() = rank_idx * kNumMaxTokensPerRank + token_idx;
            }
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(stage_idx));
        asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(stage_idx));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    }
    for (int stage_idx = 0; stage_idx < num_metadata_batches; ++ stage_idx)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    ub_layout->metadata_ready = 1;

    while (ub_layout->routing_ready != 1)
        asm volatile("nop");

    const auto get_remote_token = [&](int dst_rank_idx, int dst_slot_idx) __aicore__ {
        const auto local_slot = recv_buffer.get_token_buffer(dst_slot_idx);
        return layout::get_sym_ptr(workspace_layout.get_barrier_signals(), *device_context,
                                   local_slot.template get_hidden_ptr<__gm__ uint8_t>(), dst_rank_idx);
    };

    constexpr auto kNumMTEStages = math::min(kNumHiddenMTEStages, kNumMaxTokensPerVecCore);
    constexpr auto kMetadataBytes = static_cast<uint32_t>(ub_layout_with_buffer_t::kNumMetadataTokenBytes);
    for (int stage_idx = 0; stage_idx < kNumMTEStages; ++ stage_idx)
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
    int stage_idx = 0;
    for (int i = 0; i < num_tokens_for_vec_core; ++ i) {
        bool has_destination = false;
        for (int k = 0; k < kNumTopk; ++ k)
            has_destination |= ub_layout->dst_rank_idx[i * kNumTopk + k] >= 0;
        if (not has_destination)
            continue;

        const auto token_idx = vec_core_idx * kNumMaxTokensPerVecCore + i;
        const auto ub_hidden = ub->hidden[stage_idx];
        const auto ub_metadata = math::advance_ptr<__ubuf__ uint8_t>(
            ub->metadata, static_cast<int64_t>(i) * kMetadataBytes);
        const auto event_idx = static_cast<event_t>(stage_idx);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_idx);
        asc_copy_gm2ub_align(
            ub_hidden,
            math::advance_ptr<__gm__ uint8_t>(x, static_cast<int64_t>(token_idx) * kNumHiddenBytes),
            1, kNumHiddenBytes, 0, 0, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, event_idx);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_idx);

        // The routing plan contains one slot per destination rank.
        for (int k = 0; k < kNumTopk; ++ k) {
            const auto entry_idx = i * kNumTopk + k;
            const auto dst_rank_idx = ub_layout->dst_rank_idx[entry_idx];
            if (dst_rank_idx < 0)
                continue;
            const auto remote_hidden = get_remote_token(dst_rank_idx, ub_layout->dst_slot_idx[entry_idx]);
            asc_copy_ub2gm_align(remote_hidden, ub_hidden, 1, kNumHiddenBytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
            asc_copy_ub2gm_align(remote_hidden + kNumHiddenBytes, ub_metadata, 1, kMetadataBytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
        }
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_idx);
        stage_idx = (stage_idx + 1) % kNumMTEStages;
    }
    for (int i = 0; i < kNumMTEStages; ++ i)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(i));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    // Wait until SIMT finishes routing and count reduction
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (kDoBarrier)
        comm::scalar::barrier<kNumRanks, kNumRanks, kNumTimeoutCycles>(
            workspace_layout.get_barrier_signals(), *device_context, vec_core_idx, rank_idx);
}

}  // namespace deep_ep::decode
