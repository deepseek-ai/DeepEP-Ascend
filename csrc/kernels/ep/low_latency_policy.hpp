#pragma once

#include <deep_ep/impls/ep/combine_layout.hpp>
#include <deep_ep/impls/ep/dispatch_direct_layout.hpp>
#include <deep_ep/layout/ep/token.hpp>

namespace deep_ep {

// Shared inclusive limit for dispatch, cached dispatch and combine.
constexpr int get_mte_threshold(int num_ranks) {
    switch (num_ranks) {
        case 8: return 128;
        case 16:
        case 32: return 32;
        case 64: return 16;
        default: return 0;
    }
}

constexpr bool is_decode_rank_count(int num_ranks) {
    return get_mte_threshold(num_ranks) > 0;
}

constexpr bool is_decode_geometry(int64_t hidden, int64_t num_topk, int num_experts,
                                  int num_vec_cores, int num_ub_bytes) {
    return hidden == 7168 and num_topk == 6 and num_experts == 384 and
           num_vec_cores == 64 and num_ub_bytes == 216 * 1024;
}

constexpr bool supports_dispatch_mte(int num_ranks, int num_max_tokens_per_rank, int64_t hidden, int64_t num_topk,
                                     int num_experts, int num_vec_cores, int num_ub_bytes, bool cached_mode) {
    if (num_max_tokens_per_rank <= 0 or num_max_tokens_per_rank > get_mte_threshold(num_ranks) or
        not is_decode_geometry(hidden, num_topk, num_experts, num_vec_cores, num_ub_bytes))
        return false;

    const auto topk = static_cast<int>(num_topk);
    const auto tokens_per_core = math::ceil_div<int64_t>(num_max_tokens_per_rank, num_vec_cores);
    const auto workspace_bytes = get_dispatch_routing_workspace_bytes(num_ranks, num_experts, tokens_per_core, topk);
    const auto hidden_stage_bytes = math::align<int64_t>(int64_t{2} * hidden, kNumUbAlignmentBytes);
    const auto metadata_bytes = layout::TokenLayout(0, 0, topk, not cached_mode).get_num_bytes();
    const auto stages = get_dispatch_buffer_stages(num_ub_bytes - workspace_bytes, hidden_stage_bytes,
                                                  metadata_bytes, tokens_per_core);
    return stages.fits() and stages.keeps_metadata_in_ub(0, tokens_per_core);
}

constexpr bool supports_combine_mte(int num_ranks, int num_max_tokens_per_rank, int64_t hidden, int64_t num_topk,
                                    int num_experts, int num_vec_cores, int num_ub_bytes) {
    if (num_max_tokens_per_rank <= 0 or num_max_tokens_per_rank > get_mte_threshold(num_ranks) or
        not is_decode_geometry(hidden, num_topk, num_experts, num_vec_cores, num_ub_bytes))
        return false;
    const auto topk = static_cast<int>(num_topk);
    const int64_t hidden_bytes = int64_t{2} * hidden;
    const int issue_bytes = num_ub_bytes - get_combine_fixed_bytes(num_ranks, topk);
    const auto reduce_slots = get_combine_hidden_slots(num_ub_bytes, hidden_bytes + get_combine_weight_bytes(topk));
    return topk <= get_combine_hidden_slots(issue_bytes, hidden_bytes) and
           math::min(num_ranks, topk) + 2 <= reduce_slots;
}

}  // namespace deep_ep
