#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <hccl/hccl.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

#include <deep_ep/common/reduction.hpp>
#include <deep_ep/layout/ep/workspace.hpp>

#include "low_latency_state.hpp"
#include "../kernels/comm/api.hpp"
#include "../kernels/ep/decode.hpp"
#include "../kernels/ep/dispatch.hpp"
#include "../utils/tensor.hpp"

namespace deep_ep::ep_mte {

inline void record_use(const torch::Tensor& tensor, const c10_npu::NPUStream& stream) {
    if (tensor.numel() != 0 and tensor.device().type() == TORCH_DEVICE_NPU)
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
}

inline pybind11::tuple run_epilogue(auto&& epilogue, bool deferred, bool async_with_compute_stream,
                                    const EPLowLatencyState& mte_state) {
    if (deferred) {
        EP_HOST_ASSERT(async_with_compute_stream);
        std::function<pybind11::object()> epilogue_hook = std::move(epilogue);
        return pybind11::make_tuple(
            pybind11::none(), std::optional<EventHandle>(EventHandle()), epilogue_hook);
    }
    const auto result = epilogue();
    const auto event = async_with_compute_stream ?
        std::optional<EventHandle>(mte_state.completion_event()) : std::nullopt;
    return pybind11::make_tuple(result, event, pybind11::none());
}

inline pybind11::tuple dispatch(
    const std::shared_ptr<comm::Context>& context, const std::shared_ptr<EPLowLatencyState>& mte_state,
    void* host_workspace, void* mapped_host_workspace,
    const torch::Tensor& x, const torch::Tensor& topk_idx,
    const std::optional<torch::Tensor>& topk_weights,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const std::optional<int>& cached_num_recv_tokens, const std::optional<int>& cached_num_expanded_tokens,
    const std::optional<std::vector<int>>& cached_num_recv_tokens_per_expert_list,
    const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_rank,
    const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_expert,
    const std::optional<torch::Tensor>& cached_num_unaligned_recv_tokens_per_expert,
    const std::optional<torch::Tensor>& cached_dst_buffer_slot_idx,
    const std::optional<torch::Tensor>& cached_dst_gsge_idx,
    const std::optional<torch::Tensor>& cached_recv_src_metadata,
    int num_max_tokens_per_rank, int num_experts, int expert_alignment,
    int num_used_vec_cores, int num_ub_bytes,
    bool async_with_compute_stream, bool do_cpu_sync, bool do_zero_padding, bool defer_epilogue) {
    const bool cached_mode = cached_num_recv_tokens.has_value();
    const auto num_tokens = static_cast<int>(x.size(0));
    const auto hidden = static_cast<int>(x.size(1));
    const auto num_hidden_bytes = hidden * static_cast<int>(x.element_size());
    const auto num_topk = static_cast<int>(topk_idx.size(1));
    const auto num_experts_per_rank = num_experts / context->num_ranks;

    // Handle tensors written by the dispatch notify path
    const auto int_options = at::TensorOptions(x.device()).dtype(torch::kInt);
    const auto psum_num_recv_tokens_per_rank = cached_mode ?
        cached_psum_num_recv_tokens_per_rank.value() :
        torch::empty({context->num_ranks}, int_options);
    const auto psum_num_recv_tokens_per_expert = cached_mode ?
        cached_psum_num_recv_tokens_per_expert.value() :
        torch::empty({num_experts_per_rank}, int_options);
    const auto num_unaligned_recv_tokens_per_expert = cached_mode ?
        cached_num_unaligned_recv_tokens_per_expert.value() :
        torch::empty({num_experts_per_rank}, int_options);
    const auto dst_buffer_slot_idx = cached_mode ?
        cached_dst_buffer_slot_idx.value() :
        torch::empty({num_tokens, num_topk}, int_options);
    const auto dst_gsge_idx = cached_mode ?
        cached_dst_gsge_idx.value() :
        torch::empty({num_tokens, num_topk}, int_options);
    if (cached_mode) {
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.dim() == 1 and
                       psum_num_recv_tokens_per_rank.size(0) == context->num_ranks);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.dim() == 1 and
                       psum_num_recv_tokens_per_expert.size(0) == num_experts_per_rank);
        EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.dim() == 1 and
                       num_unaligned_recv_tokens_per_expert.size(0) == num_experts_per_rank);
        EP_HOST_ASSERT(dst_buffer_slot_idx.dim() == 2 and
                       dst_buffer_slot_idx.size(0) == num_tokens and
                       dst_buffer_slot_idx.size(1) == num_topk);
        EP_HOST_ASSERT(dst_gsge_idx.sizes() == dst_buffer_slot_idx.sizes());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.is_contiguous());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.is_contiguous());
        EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.is_contiguous());
        EP_HOST_ASSERT(dst_buffer_slot_idx.is_contiguous());
        EP_HOST_ASSERT(dst_gsge_idx.is_contiguous());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(dst_buffer_slot_idx.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(dst_gsge_idx.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.device() == x.device());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_expert.device() == x.device());
        EP_HOST_ASSERT(num_unaligned_recv_tokens_per_expert.device() == x.device());
        EP_HOST_ASSERT(dst_buffer_slot_idx.device() == x.device());
        EP_HOST_ASSERT(dst_gsge_idx.device() == x.device());
    }

    mte_state->prepare();

    // Clean host workspace
    const auto host_workspace_layout = layout::EPWorkspaceLayout(host_workspace);
    if (not cached_mode) {
        std::fill_n(host_workspace_layout.get_host_rank_count_ptr(), context->num_ranks, 0);
        std::fill_n(host_workspace_layout.get_host_expert_count_ptr(), num_experts_per_rank, 0);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    // Direct launches may read inputs allocated on another NPU stream.
    const auto issue_stream = c10_npu::getCurrentNPUStream();
    record_use(x, issue_stream);
    record_use(topk_idx, issue_stream);
    if (topk_weights.has_value())
        record_use(*topk_weights, issue_stream);
    if (cumulative_local_expert_recv_stats.has_value())
        record_use(*cumulative_local_expert_recv_stats, issue_stream);
    if (cached_mode) {
        record_use(dst_buffer_slot_idx, issue_stream);
        record_use(psum_num_recv_tokens_per_rank, issue_stream);
    }

    // Launch dispatch
    const auto barrier_in_prologue = runtime->get_barrier_in_prologue();
    launch_dispatch_mte(
        x.data_ptr(), nullptr, topk_idx.data_ptr(),
        topk_weights.has_value() ? topk_weights->data_ptr() : nullptr, nullptr,
        cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr() : nullptr,
        psum_num_recv_tokens_per_rank.data_ptr<int>(), psum_num_recv_tokens_per_expert.data_ptr<int>(),
        num_unaligned_recv_tokens_per_expert.data_ptr<int>(), dst_buffer_slot_idx.data_ptr<int>(),
        dst_gsge_idx.data_ptr<int>(), context->buffer, context->workspace, mapped_host_workspace,
        context->hcomm_context->device_context, context->rank_idx, context->num_ranks,
        num_tokens, num_max_tokens_per_rank, num_experts, num_topk, expert_alignment,
        cached_mode, do_cpu_sync, num_hidden_bytes, 0, 0, 0, num_ub_bytes, num_used_vec_cores,
        context->num_gpu_timeout_cycles, barrier_in_prologue);

    auto epilogue = [=]() {
        if (cached_mode or defer_epilogue) {
            const auto copy_stream = c10_npu::getCurrentNPUStream();
            record_use(psum_num_recv_tokens_per_rank, copy_stream);
            record_use(psum_num_recv_tokens_per_expert, copy_stream);
            if (cached_mode)
                record_use(*cached_recv_src_metadata, copy_stream);
        }

        // Wait GPU notify or reuse cached allocation sizes
        int num_recv_tokens = context->num_ranks * num_max_tokens_per_rank;
        int num_expanded_tokens = 0;
        std::vector<int> num_recv_tokens_per_expert_list;
        if (cached_mode) {
            num_recv_tokens = cached_num_recv_tokens.value();
            num_expanded_tokens = cached_num_expanded_tokens.value();
            num_recv_tokens_per_expert_list = cached_num_recv_tokens_per_expert_list.value();
        } else if (do_cpu_sync) {
            const auto cpu_sync_deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(context->num_cpu_timeout_secs);

            // Wait rank status arrival
            num_recv_tokens = 0;
            for (int i = 0; i < context->num_ranks; ++ i) {
                const auto status = reduction::host::wait_ready(
                    host_workspace_layout.get_host_rank_count_ptr(i), context->num_ranks, cpu_sync_deadline);
                num_recv_tokens += reduction::get_reduction_value(status);
            }

            // Wait expert status arrival
            num_recv_tokens_per_expert_list.reserve(num_experts_per_rank);
            for (int i = 0; i < num_experts_per_rank; ++ i) {
                const auto status = reduction::host::wait_ready(
                    host_workspace_layout.get_host_expert_count_ptr(i), context->num_ranks, cpu_sync_deadline);
                const auto count = reduction::get_reduction_value(status);
                num_expanded_tokens += count;
                num_recv_tokens_per_expert_list.push_back(count);
            }
        } else {
            num_expanded_tokens = context->num_ranks * num_max_tokens_per_rank * std::min(num_topk, num_experts_per_rank);
            num_expanded_tokens += (expert_alignment - 1) * num_experts_per_rank;
            num_expanded_tokens = math::align(num_expanded_tokens, expert_alignment);
        }

        // Allocate output tensors
        auto recv_x = torch::empty({num_expanded_tokens, hidden}, x.options());
        auto recv_topk_weights = std::optional<torch::Tensor>();
        if (topk_weights.has_value())
            recv_topk_weights = torch::empty({num_expanded_tokens}, topk_weights->options());
        auto recv_src_metadata = cached_mode ?
            cached_recv_src_metadata.value() :
            torch::empty({num_recv_tokens, num_topk + 2}, int_options);
        if (cached_mode) {
            EP_HOST_ASSERT(num_recv_tokens >= 0 and num_expanded_tokens >= 0);
            EP_HOST_ASSERT(recv_src_metadata.dim() == 2 and
                           recv_src_metadata.size(0) == num_recv_tokens and
                           recv_src_metadata.size(1) == num_topk + 2);
            EP_HOST_ASSERT(recv_src_metadata.is_contiguous());
            EP_HOST_ASSERT(recv_src_metadata.scalar_type() == torch::kInt);
            EP_HOST_ASSERT(recv_src_metadata.device() == x.device());
        }

        launch_dispatch_copy_epilogue(
            context->buffer,
            context->workspace,
            context->hcomm_context->device_context,
            psum_num_recv_tokens_per_rank.data_ptr<int>(),
            psum_num_recv_tokens_per_expert.data_ptr<int>(),
            recv_x.data_ptr(),
            nullptr,
            recv_topk_weights.has_value() ? recv_topk_weights->data_ptr() : nullptr,
            recv_src_metadata.data_ptr<int>(),
            cached_mode,
            do_zero_padding,
            context->rank_idx, context->num_ranks,
            num_max_tokens_per_rank,
            num_experts, num_topk,
            expert_alignment,
            num_hidden_bytes,
            0,
            0, 0,
            num_ub_bytes,
            num_used_vec_cores,
            context->num_gpu_timeout_cycles,
            not barrier_in_prologue, false
        );

        mte_state->record_completion();

        return pybind11::make_tuple(
            recv_x, pybind11::none(), recv_topk_weights,
            num_recv_tokens,
            num_expanded_tokens,
            num_recv_tokens_per_expert_list,
            psum_num_recv_tokens_per_rank,
            psum_num_recv_tokens_per_expert,
            num_unaligned_recv_tokens_per_expert,
            recv_src_metadata,
            dst_buffer_slot_idx,
            dst_gsge_idx);
    };

    return run_epilogue(std::move(epilogue), defer_epilogue, async_with_compute_stream, *mte_state);
}

inline pybind11::tuple combine(
    const std::shared_ptr<comm::Context>& context, const std::shared_ptr<EPLowLatencyState>& mte_state,
    const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
    const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
    const torch::Tensor& src_metadata, const torch::Tensor& combined_topk_idx,
    const torch::Tensor& psum_num_recv_tokens_per_rank, int num_experts, int num_max_tokens_per_rank,
    int num_used_vec_cores, int num_ub_bytes, bool async_with_compute_stream, bool defer_epilogue) {
    const auto hidden = static_cast<int>(x.size(1));
    const auto num_topk = static_cast<int>(combined_topk_idx.size(1));
    const auto num_combined_tokens = static_cast<int>(combined_topk_idx.size(0));

    // Direct JIT launches bypass Torch's allocator stream tracking.
    mte_state->prepare();
    const auto issue_stream = c10_npu::getCurrentNPUStream();
    record_use(x, issue_stream);
    record_use(src_metadata, issue_stream);
    record_use(psum_num_recv_tokens_per_rank, issue_stream);
    if (topk_weights.has_value())
        record_use(*topk_weights, issue_stream);

    // Push data into remote reduce buffers
    const auto barrier_in_prologue = runtime->get_barrier_in_prologue();
    const auto reduce_buffer = launch_combine_mte(
        x.data_ptr(),
        topk_weights.has_value() ? topk_weights->data_ptr() : nullptr,
        src_metadata.data_ptr<int>(),
        psum_num_recv_tokens_per_rank.data_ptr<int>(),
        context->buffer,
        nullptr,
        context->workspace,
        context->hcomm_context->device_context,
        context->rank_idx, context->num_ranks,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        num_ub_bytes,
        num_used_vec_cores,
        context->num_gpu_timeout_cycles,
        barrier_in_prologue, topk_weights.has_value()
    );

    auto epilogue = [=]() {
        const auto reduce_stream = c10_npu::getCurrentNPUStream();
        record_use(combined_topk_idx, reduce_stream);
        if (bias_0.has_value())
            record_use(*bias_0, reduce_stream);
        if (bias_1.has_value())
            record_use(*bias_1, reduce_stream);

        // Allocate output tensors
        auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        auto combined_topk_weights = std::optional<torch::Tensor>();
        float* combined_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
            combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
        }

        // Reduce pushed data
        launch_combine_reduce_epilogue_mte(
            combined_x.data_ptr(),
            combined_topk_weights_ptr,
            combined_topk_idx.data_ptr<int64_t>(),
            reduce_buffer,
            bias_0.has_value() ? bias_0->data_ptr() : nullptr,
            bias_1.has_value() ? bias_1->data_ptr() : nullptr,
            context->workspace,
            context->hcomm_context->device_context,
            context->rank_idx, context->num_ranks,
            num_combined_tokens,
            num_max_tokens_per_rank,
            num_experts, num_topk,
            hidden,
            num_ub_bytes,
            num_used_vec_cores,
            context->num_gpu_timeout_cycles,
            not barrier_in_prologue
        );

        mte_state->record_completion();
        return pybind11::make_tuple(combined_x, combined_topk_weights);
    };

    return run_epilogue(std::move(epilogue), defer_epilogue, async_with_compute_stream, *mte_state);
}

}  // namespace deep_ep::ep_mte
