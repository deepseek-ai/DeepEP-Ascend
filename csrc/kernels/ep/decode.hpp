#pragma once

#include <cstdint>
#include <format>

#include "../../runtime/jit.hpp"

namespace deep_ep {

static void launch_dispatch_mte(void* x, void* sf,
                                void* topk_idx, void* topk_weights,
                                void* metadata_send_buffer,
                                void* cumulative_local_expert_recv_stats,
                                void* psum_num_recv_tokens_per_rank,
                                void* psum_num_recv_tokens_per_expert,
                                void* num_unaligned_recv_tokens_per_expert,
                                void* dst_buffer_slot_idx, void* dst_gsge_idx,
                                void* buffer, void* workspace, void* host_workspace,
                                void* device_context,
                                const int& rank_idx, const int& num_ranks,
                                const int& num_tokens, const int& num_max_tokens_per_rank,
                                const int& num_experts, const int& num_topk,
                                const int& expert_alignment,
                                const bool& cached_mode,
                                const bool& do_cpu_sync,
                                const int& num_hidden_bytes,
                                const int& num_sf_packs,
                                const int& sf_token_stride,
                                const int& sf_hidden_stride,
                                const int& num_ub_bytes,
                                const int& num_vec_cores,
                                const int64_t& num_timeout_cycles,
                                const bool& do_barrier = false) {
    // Compile
    const auto kernel = jit->compile("dispatch_mte", std::format(R"(
#include <deep_ep/impls/ep/decode/dispatch.hpp>

using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::decode::dispatch_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", num_ranks, num_experts, num_topk,
        expert_alignment, cached_mode, do_cpu_sync,
        num_vec_cores,
        num_hidden_bytes, num_sf_packs, num_max_tokens_per_rank, num_ub_bytes,
        num_timeout_cycles, do_barrier));

    // Launch
    jit->launch(
        kernel, {.num_blocks = num_vec_cores, .num_ubuf_bytes = num_ub_bytes},
        x, sf,
        topk_idx, topk_weights,
        metadata_send_buffer,
        cumulative_local_expert_recv_stats,
        psum_num_recv_tokens_per_rank,
        psum_num_recv_tokens_per_expert,
        num_unaligned_recv_tokens_per_expert,
        dst_buffer_slot_idx, dst_gsge_idx,
        buffer, workspace, host_workspace,
        device_context,
        rank_idx,
        num_tokens,
        sf_token_stride, sf_hidden_stride);
}

static void* launch_combine_mte(void* x,
                                void* topk_weights,
                                void* src_metadata,
                                void* psum_num_recv_tokens_per_rank,
                                void* buffer,
                                void* send_buffer,
                                void* workspace,
                                void* device_context,
                                const int& rank_idx, const int& num_ranks,
                                const int& num_max_tokens_per_rank,
                                const int& num_topk,
                                const int& hidden,
                                const int& num_ub_bytes,
                                const int& num_vec_cores,
                                const int64_t& num_timeout_cycles,
                                const bool& do_barrier,
                                bool has_topk_weights) {
    // Compile
    const auto kernel = jit->compile("combine_mte", std::format(R"(
#include <deep_ep/impls/ep/decode/combine.hpp>

using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::decode::combine_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", num_ranks, num_topk, hidden, num_max_tokens_per_rank, num_vec_cores,
        num_timeout_cycles, num_ub_bytes, do_barrier, has_topk_weights));

    // Launch
    jit->launch(
        kernel, {.num_blocks = num_vec_cores, .num_ubuf_bytes = num_ub_bytes},
        x,
        topk_weights,
        src_metadata,
        psum_num_recv_tokens_per_rank,
        buffer,
        send_buffer,
        workspace,
        device_context,
        rank_idx);
    return buffer;
}

static void launch_combine_reduce_epilogue_mte(void* combined_x,
                                               void* combined_topk_weights,
                                               void* combined_topk_idx,
                                               void* reduce_buffer,
                                               void* bias_0,
                                               void* bias_1,
                                               void* workspace,
                                               void* device_context,
                                               const int& rank_idx,
                                               const int& num_ranks,
                                               const int& num_combined_tokens,
                                               const int& num_max_tokens_per_rank,
                                               const int& num_experts, const int& num_topk,
                                               const int& hidden,
                                               const int& num_ub_bytes,
                                               const int& num_vec_cores,
                                               const int64_t& num_timeout_cycles,
                                               const bool& do_barrier = true) {
    // Compile
    const auto kernel = jit->compile("combine_reduce_epilogue", std::format(R"(
#include <deep_ep/impls/ep/decode/combine_reduce_epilogue.hpp>

using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::decode::combine_reduce_epilogue_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", num_ranks, num_experts, num_topk,
        hidden, num_max_tokens_per_rank, num_ub_bytes, num_vec_cores, num_timeout_cycles, do_barrier));

    // Launch
    jit->launch(
        kernel, {.num_blocks = num_vec_cores, .num_ubuf_bytes = num_ub_bytes},
        combined_x,
        combined_topk_weights,
        combined_topk_idx,
        reduce_buffer,
        bias_0,
        bias_1,
        workspace,
        device_context,
        rank_idx,
        num_combined_tokens);
}

}  // namespace deep_ep
