#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/common/reduction.hpp>

#include "base.hpp"
#include "ep_mte.hpp"
#include "../comm/api.hpp"
#include "../utils/tensor.hpp"
#include "../kernels/ep/api.hpp"
#include "../utils/event.hpp"

namespace deep_ep {

class EPBuffer: public BufferBase {
    int64_t num_buffer_bytes;
    int64_t num_lb_buffer_bytes;
    void* host_workspace = nullptr;
    void* mapped_host_workspace = nullptr;
    std::shared_ptr<EPLowLatencyState> low_latency_state;

public:
    std::shared_ptr<comm::Context> context;
    torch::Tensor lb_storage;

    EPBuffer(const int& rank_idx, const int& num_ranks, const comm::ProcessGroup& group,
             const int64_t& num_buffer_bytes, const int64_t& num_lb_buffer_bytes,
             const bool& use_huge1g_page,
             const int& num_cpu_timeout_secs, const int& num_gpu_timeout_secs,
             const bool& explicitly_destroy):
        BufferBase(explicitly_destroy), num_buffer_bytes(num_buffer_bytes), num_lb_buffer_bytes(num_lb_buffer_bytes) {
        EP_HOST_ASSERT(num_ranks <= kNumMaxEPRanks);
        EP_HOST_ASSERT(num_buffer_bytes > 0 and num_buffer_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_lb_buffer_bytes >= 0 and num_lb_buffer_bytes % kNumAllocationAlignmentBytes == 0);
        auto capabilities = EPLowLatencyState::local_capabilities(num_ranks);
        context = std::make_shared<comm::Context>(
            group, rank_idx, num_ranks, sizeof(layout::EPSignals), num_buffer_bytes + num_lb_buffer_bytes, 0,
            use_huge1g_page, num_cpu_timeout_secs, num_gpu_timeout_secs, nullptr,
            capabilities.has_value() ? &*capabilities : nullptr);
        main_context = context;
        if (capabilities and capabilities->mte_enabled)
            low_latency_state = std::make_shared<EPLowLatencyState>();
        auto& workspace = *static_cast<layout::EPSignals*>(context->workspace);
        context->set_barrier_signals(&workspace.barrier_signals);
        lb_storage = torch::from_blob(
            context->buffer, {num_buffer_bytes + num_lb_buffer_bytes}, [context = context](void*) {},
            torch::TensorOptions().dtype(torch::kByte).device(TORCH_DEVICE_NPU)
        ).narrow(0, num_buffer_bytes, num_lb_buffer_bytes);
        ACL_CHECK(aclrtMallocHost(&host_workspace, sizeof(layout::EPSignals)));
        ACL_CHECK(aclrtHostRegister(host_workspace, sizeof(layout::EPSignals), ACL_HOST_REGISTER_MAPPED, &mapped_host_workspace));
        EP_HOST_ASSERT(reinterpret_cast<uintptr_t>(host_workspace) % alignof(layout::EPSignals) == 0 and
                       reinterpret_cast<uintptr_t>(mapped_host_workspace) % alignof(layout::EPSignals) == 0);
        std::memset(host_workspace, 0, sizeof(layout::EPSignals));
    }

    ~EPBuffer() noexcept(false) override {
        destroy_on_destruction("EP");
    }

    void reset() {
        // All ranks must stop old work and restore the device before resetting.
        // Preserve the symmetric peer pointers and all communication resources.
        context->check_available();
        static_cast<layout::EPSignals*>(context->workspace)->reset();
        context->clear_error_status();
        if (low_latency_state)
            low_latency_state->reset();
    }

    void destroy() override {
        EP_HOST_ASSERT(not destroyed);
        comm::barrier(*context, true, true, false, true);
        ACL_CHECK(aclrtHostUnregister(host_workspace));
        ACL_CHECK(aclrtFreeHost(host_workspace));
        context->finalize();
        low_latency_state.reset();
        lb_storage = torch::Tensor();
        destroyed = true;
    }

    void resize(const int64_t& num_buffer_bytes, const int64_t& num_lb_buffer_bytes) {
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(num_buffer_bytes > 0 and num_buffer_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_lb_buffer_bytes >= 0 and num_lb_buffer_bytes % kNumAllocationAlignmentBytes == 0);
        context->resize(num_buffer_bytes + num_lb_buffer_bytes, 0,
            {this->num_buffer_bytes, this->num_lb_buffer_bytes},
            {num_buffer_bytes, num_lb_buffer_bytes});
        this->num_buffer_bytes = num_buffer_bytes;
        this->num_lb_buffer_bytes = num_lb_buffer_bytes;
        auto& workspace = *static_cast<layout::EPSignals*>(context->workspace);
        context->set_barrier_signals(&workspace.barrier_signals);
        lb_storage = torch::from_blob(
            context->buffer, {num_buffer_bytes + num_lb_buffer_bytes}, [context = context](void*) {},
            torch::TensorOptions().dtype(torch::kByte).device(TORCH_DEVICE_NPU)
        ).narrow(0, num_buffer_bytes, num_lb_buffer_bytes);
    }

    pybind11::tuple lb_get_redundancy_mapping(const torch::Tensor& topk_idx, const int& num_experts,
                                              const int& num_redundant_experts_per_rank, const int& token_alignment, const int& num_sms) const {
        // Checks
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(topk_idx.device().type() == TORCH_DEVICE_NPU and topk_idx.is_contiguous() and topk_idx.dim() == 2);
        EP_HOST_ASSERT(topk_idx.device() == lb_storage.device());
        EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(num_experts > 0 and num_experts <= kNumMaxExperts and num_experts % context->num_ranks == 0);
        EP_HOST_ASSERT(token_alignment > 0);
        EP_HOST_ASSERT(num_sms >= 0 and num_sms <= runtime->get_num_aicore_cores());
        const int num_main_experts_per_rank = num_experts / context->num_ranks;
        EP_HOST_ASSERT(num_redundant_experts_per_rank >= 0 and num_redundant_experts_per_rank <= num_main_experts_per_rank);
        EP_HOST_ASSERT(context->hcomm_context->num_scaleup_ranks == context->num_ranks);
        EP_HOST_ASSERT(topk_idx.numel() <= layout::LBPrepareSignals::kNumMaxPrepareRoutes);
        const int num_routes = static_cast<int>(topk_idx.numel());
        const int num_used_sms = num_sms == 0 ? runtime->get_num_aicore_cores() : num_sms;
        const int num_vec_cores = num_used_sms * runtime->get_num_vec_cores_per_ai_core();
        EP_HOST_ASSERT(static_cast<int64_t>(num_experts) * context->num_ranks <= layout::LBPrepareSignals::kNumMaxPrepareRoutes);

        // Allocate and launch on the current stream
        const auto stream = c10_npu::getCurrentNPUStream();
        const auto options = topk_idx.options().dtype(torch::kInt);
        const auto redundancy_mapping = torch::empty(
            {context->hcomm_context->num_scaleup_ranks, num_redundant_experts_per_rank}, options);
        const auto remapped_topk_idx = torch::empty_like(topk_idx);
        launch_lb_get_redundancy_mapping(*context, topk_idx, redundancy_mapping, remapped_topk_idx, num_experts, num_routes,
                                         token_alignment, num_vec_cores, num_redundant_experts_per_rank, stream);
        return pybind11::make_tuple(remapped_topk_idx, redundancy_mapping);
    }

    pybind11::tuple lb_prefetch_weights(const std::vector<torch::Tensor>& redundant_expert_weights,
                                        const std::vector<torch::Tensor>& expert_weights,
                                        const torch::Tensor& redundancy_mapping, const int& num_sms,
                                        const std::optional<EventHandle>& previous_event) const {
        // Checks
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(num_sms > 0 and num_sms <= runtime->get_num_aicore_cores());
        EP_HOST_ASSERT(redundant_expert_weights.size() == expert_weights.size());
        EP_HOST_ASSERT(not expert_weights.empty());
        EP_HOST_ASSERT(redundant_expert_weights.size() <= layout::kNumMaxWeightEntries);
        EP_HOST_ASSERT(context->hcomm_context->num_scaleup_ranks == context->num_ranks);
        EP_HOST_ASSERT(redundancy_mapping.device().type() == TORCH_DEVICE_NPU and redundancy_mapping.is_contiguous());
        EP_HOST_ASSERT(redundancy_mapping.dim() == 2);
        EP_HOST_ASSERT(redundancy_mapping.size(0) == context->hcomm_context->num_scaleup_ranks);
        EP_HOST_ASSERT(redundancy_mapping.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(redundancy_mapping.device() == lb_storage.device());

        const int num_redundant_experts_per_rank = redundancy_mapping.size(1);
        const int num_weights = static_cast<int>(expert_weights.size());
        EP_HOST_ASSERT(expert_weights.front().dim() >= 1);
        const int num_local_experts = expert_weights.front().size(0);
        EP_HOST_ASSERT(num_local_experts > 0);

        layout::EPWeightList weights;
        for (int i = 0; i < num_weights; ++ i) {
            const auto& redundant_expert_weight = redundant_expert_weights[i];
            const auto& expert_weight = expert_weights[i];
            EP_HOST_ASSERT(redundant_expert_weight.device().type() == TORCH_DEVICE_NPU and redundant_expert_weight.is_contiguous());
            EP_HOST_ASSERT(expert_weight.device().type() == TORCH_DEVICE_NPU and expert_weight.is_contiguous());
            EP_HOST_ASSERT(redundant_expert_weight.dim() >= 1);
            EP_HOST_ASSERT(expert_weight.dim() >= 1);
            EP_HOST_ASSERT(redundant_expert_weight.size(0) == num_redundant_experts_per_rank);
            EP_HOST_ASSERT(expert_weight.size(0) == num_local_experts);
            const int64_t num_bytes_per_expert = c10::multiply_integers(redundant_expert_weight.sizes().slice(1)) *
                                                  redundant_expert_weight.element_size();
            EP_HOST_ASSERT(num_bytes_per_expert == c10::multiply_integers(expert_weight.sizes().slice(1)) *
                                                   expert_weight.element_size());

            EP_HOST_ASSERT(num_bytes_per_expert % kNumTMAAlignmentBytes == 0);
            EP_HOST_ASSERT(expert_weight.device() == lb_storage.device());
            EP_HOST_ASSERT(redundant_expert_weight.device() == lb_storage.device());
            if (redundant_expert_weight.nbytes() > 0) {
                const auto begin = reinterpret_cast<uintptr_t>(lb_storage.data_ptr());
                const auto ptr = reinterpret_cast<uintptr_t>(redundant_expert_weight.data_ptr());
                EP_HOST_ASSERT(ptr >= begin and ptr - begin <= lb_storage.nbytes());
                EP_HOST_ASSERT(redundant_expert_weight.nbytes() <= lb_storage.nbytes() - (ptr - begin));
            }

            weights[i] = {
                .redundant_expert_weights = redundant_expert_weight.data_ptr(),
                .expert_weights = expert_weight.data_ptr(),
                .num_bytes_per_expert = num_bytes_per_expert
            };
        }

        // Launch
        const auto num_used_vec_cores = num_sms * runtime->get_num_vec_cores_per_ai_core();
        launch_lb_prefetch_weights(
            context->workspace, context->hcomm_context->device_context,
            context->rank_idx, context->num_ranks, num_weights, weights, redundancy_mapping.data_ptr<int>(),
            num_redundant_experts_per_rank, num_local_experts, num_used_vec_cores, static_cast<int>(runtime->get_num_ubuf_bytes_per_vec_core()),
            context->num_gpu_timeout_cycles);

        std::function<void()> epilogue = [context = context]() {
            comm::barrier(*context, false, true, false);
        };
        return pybind11::make_tuple(EventHandle(), epilogue);
    }

    pybind11::tuple lb_reduce_grads(const torch::Tensor& redundant_expert_grads,
                                    const torch::Tensor& expert_grads, const torch::Tensor& redundancy_mapping,
                                    const int& num_sms, const std::optional<EventHandle>& previous_event) const {
        // Checks
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(num_sms > 0 and num_sms <= runtime->get_num_aicore_cores());
        EP_HOST_ASSERT(redundant_expert_grads.device().type() == TORCH_DEVICE_NPU and redundant_expert_grads.is_contiguous());
        EP_HOST_ASSERT(expert_grads.device().type() == TORCH_DEVICE_NPU and expert_grads.is_contiguous());
        EP_HOST_ASSERT(redundancy_mapping.device().type() == TORCH_DEVICE_NPU and redundancy_mapping.is_contiguous());
        EP_HOST_ASSERT(context->hcomm_context->num_scaleup_ranks == context->num_ranks);
        EP_HOST_ASSERT(redundant_expert_grads.dim() == 2);
        EP_HOST_ASSERT(expert_grads.dim() == 2);
        EP_HOST_ASSERT(redundancy_mapping.dim() == 2);
        EP_HOST_ASSERT(redundancy_mapping.size(0) == context->hcomm_context->num_scaleup_ranks);
        EP_HOST_ASSERT(redundancy_mapping.scalar_type() == torch::kInt);

        const int num_redundant_experts_per_rank = redundancy_mapping.size(1);
        const int num_local_experts = expert_grads.size(0);
        const int64_t hidden = expert_grads.size(1);

        EP_HOST_ASSERT(redundant_expert_grads.size(0) == num_redundant_experts_per_rank);
        EP_HOST_ASSERT(redundant_expert_grads.size(1) == hidden);
        EP_HOST_ASSERT(redundant_expert_grads.scalar_type() == torch::kFloat);
        EP_HOST_ASSERT(expert_grads.scalar_type() == torch::kFloat);
        EP_HOST_ASSERT(num_local_experts > 0);
        EP_HOST_ASSERT(expert_grads.device() == lb_storage.device());
        EP_HOST_ASSERT(redundant_expert_grads.device() == lb_storage.device());
        EP_HOST_ASSERT(redundancy_mapping.device() == lb_storage.device());
        if (redundant_expert_grads.nbytes() > 0) {
            const auto begin = reinterpret_cast<uintptr_t>(lb_storage.data_ptr());
            const auto ptr = reinterpret_cast<uintptr_t>(redundant_expert_grads.data_ptr());
            EP_HOST_ASSERT(ptr >= begin and ptr - begin <= lb_storage.nbytes());
            EP_HOST_ASSERT(redundant_expert_grads.nbytes() <= lb_storage.nbytes() - (ptr - begin));
        }

        const auto num_ub_bytes = static_cast<int>(runtime->get_num_ubuf_bytes_per_vec_core());
        EP_HOST_ASSERT(num_ub_bytes > 0);

        // Launch: accumulate peers' redundant gradients into the local expert gradients
        const auto num_used_vec_cores = num_sms * runtime->get_num_vec_cores_per_ai_core();
        launch_lb_reduce_grads(
            context->workspace, context->hcomm_context->device_context,
            context->rank_idx, context->num_ranks, redundant_expert_grads.data_ptr<float>(), expert_grads.data_ptr<float>(),
            redundancy_mapping.data_ptr<int>(), num_redundant_experts_per_rank, num_local_experts, hidden,
            num_used_vec_cores, num_ub_bytes, context->num_gpu_timeout_cycles);

        std::function<void()> epilogue = [context = context]() {
            comm::barrier(*context, false, true, false);
        };
        return pybind11::make_tuple(EventHandle(), epilogue);
    }

    pybind11::tuple
    dispatch(const torch::Tensor& x,
             const std::optional<torch::Tensor>& sf,
             const torch::Tensor& topk_idx,
             const std::optional<torch::Tensor>& topk_weights,
             const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
             const std::optional<int>& cached_num_recv_tokens,
             const std::optional<int>& cached_num_expanded_tokens,
             const std::optional<std::vector<int>>& cached_num_recv_tokens_per_expert_list,
             const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_rank,
             const std::optional<torch::Tensor>& cached_psum_num_recv_tokens_per_expert,
             const std::optional<torch::Tensor>& cached_num_unaligned_recv_tokens_per_expert,
             const std::optional<torch::Tensor>& cached_dst_buffer_slot_idx,
             const std::optional<torch::Tensor>& cached_dst_gsge_idx,
             const std::optional<torch::Tensor>& cached_recv_src_metadata,
             const int& num_max_tokens_per_rank,
             const int& num_experts, const int& expert_alignment,
             const int& num_ai_cores,
             const std::optional<EventHandle>& previous_event,
             const bool& async_with_compute_stream,
             const bool& allocate_on_comm_stream,
             const bool& do_handle_copy, const bool& do_cpu_sync,
             const bool& do_expand, const bool& do_zero_padding,
             const bool& use_cube_aligned_col_major_sf,
             const bool& defer_epilogue) const {
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(context->hcomm_context->num_scaleout_ranks == 1 and
                       "hybrid EP dispatch is not implemented");

        // Ascend EP has some limitations over NVIDIA version
        EP_HOST_ASSERT(do_expand);
        EP_HOST_ASSERT(not do_handle_copy);

        // Cached dispatch is only supported for the expand-only, non-hybrid Ascend path
        const bool cached_mode = cached_num_recv_tokens.has_value();
        if (cached_mode) {
            EP_HOST_ASSERT(not do_cpu_sync and "Cannot do CPU sync with cached mode");
            EP_HOST_ASSERT(not cumulative_local_expert_recv_stats.has_value());
            EP_HOST_ASSERT(cached_num_expanded_tokens.has_value());
            EP_HOST_ASSERT(cached_num_recv_tokens_per_expert_list.has_value());
            EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_rank.has_value());
            EP_HOST_ASSERT(cached_psum_num_recv_tokens_per_expert.has_value());
            EP_HOST_ASSERT(cached_num_unaligned_recv_tokens_per_expert.has_value());
            EP_HOST_ASSERT(cached_dst_buffer_slot_idx.has_value());
            EP_HOST_ASSERT(cached_dst_gsge_idx.has_value());
            EP_HOST_ASSERT(cached_recv_src_metadata.has_value());
        }

        // Check data tensor
        const auto num_tokens = static_cast<int>(x.size(0));
        const auto hidden = static_cast<int>(x.size(1));
        const auto num_hidden_bytes = hidden * static_cast<int>(x.element_size());
        const auto num_experts_per_rank = num_experts / context->num_ranks;
        EP_HOST_ASSERT(num_experts % context->num_ranks == 0);
        EP_HOST_ASSERT(x.dim() == 2);
        EP_HOST_ASSERT(x.is_contiguous());
        EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);

        int num_sf_packs = 0;
        int sf_token_stride = 0;
        int sf_hidden_stride = 0;
        void* sf_ptr = nullptr;
        if (sf.has_value()) {
            EP_HOST_ASSERT(x.scalar_type() == torch::kFloat8_e4m3fn);
            EP_HOST_ASSERT(sf->dim() == 2 and sf->size(0) == num_tokens);
            EP_HOST_ASSERT(sf->element_size() == sizeof(sf_pack_t));
            EP_HOST_ASSERT(sf->device() == x.device());
            EP_HOST_ASSERT(sf->stride(0) == 1 or sf->stride(1) == 1);
            EP_HOST_ASSERT(sf->stride(0) <= std::numeric_limits<int>::max() and
                           sf->stride(1) <= std::numeric_limits<int>::max());
            num_sf_packs = static_cast<int>(sf->size(1));
            sf_ptr = sf->data_ptr();
            sf_token_stride = static_cast<int>(sf->stride(0));
            sf_hidden_stride = static_cast<int>(sf->stride(1));
        } else {
            EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
        }

        // Check top-k stuffs
        const auto num_topk = static_cast<int>(topk_idx.size(1));
        EP_HOST_ASSERT(topk_idx.size(0) == num_tokens);
        EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(topk_idx.is_contiguous());

        // Weights are optional for training backward
        float* topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->size(0) == num_tokens and topk_weights->size(1) == num_topk);
            EP_HOST_ASSERT(topk_weights->is_contiguous());
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        // Expert receiving counter
        int* cumulative_local_expert_recv_stats_ptr = nullptr;
        if (cumulative_local_expert_recv_stats.has_value()) {
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->dim() == 1 and
                           cumulative_local_expert_recv_stats->size(0) == num_experts_per_rank);
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == x.device());
            cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
        }

        // Resource configs
        EP_HOST_ASSERT(num_ai_cores > 0);
        const auto num_used_vec_cores = num_ai_cores * runtime->get_num_vec_cores_per_ai_core();
        const auto num_ub_bytes = static_cast<int>(runtime->get_num_ubuf_bytes_per_vec_core());
        EP_HOST_ASSERT(num_ub_bytes > 0);

        // Check buffer size
        EP_HOST_ASSERT(get_dispatch_buffer_size(
            num_max_tokens_per_rank, hidden, num_sf_packs, num_topk,
            static_cast<int>(x.element_size()), context->num_ranks) <= num_buffer_bytes);

        if (low_latency_state and not sf.has_value() and topk_idx.dim() == 2 and
            low_latency_state->can_use_dispatch_mte(
                context->num_ranks, num_max_tokens_per_rank, x.size(1), topk_idx.size(1),
                num_experts, num_used_vec_cores, num_ub_bytes, cached_mode)) {
            return ep_mte::dispatch(
                context, low_latency_state, host_workspace, mapped_host_workspace,
                x, topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                cached_num_recv_tokens, cached_num_expanded_tokens, cached_num_recv_tokens_per_expert_list,
                cached_psum_num_recv_tokens_per_rank, cached_psum_num_recv_tokens_per_expert,
                cached_num_unaligned_recv_tokens_per_expert, cached_dst_buffer_slot_idx,
                cached_dst_gsge_idx, cached_recv_src_metadata, num_max_tokens_per_rank, num_experts,
                expert_alignment, num_used_vec_cores, num_ub_bytes, async_with_compute_stream,
                do_cpu_sync, do_zero_padding, defer_epilogue);
        }

        // Handle tensors written by the dispatch notify path
        const auto int_options = at::TensorOptions(x.device()).dtype(torch::kInt);
        const auto metadata_send_buffer = torch::empty(
            {num_tokens, get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk).get_num_bytes(true)},
            x.options().dtype(torch::kByte));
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

        // Clean host workspace
        const auto host_workspace_layout = layout::EPWorkspaceLayout(host_workspace);
        if (not cached_mode) {
            std::fill_n(host_workspace_layout.get_host_rank_count_ptr(), context->num_ranks, 0);
            std::fill_n(host_workspace_layout.get_host_expert_count_ptr(), num_experts_per_rank, 0);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }

        // Launch dispatch
        const auto barrier_in_prologue = runtime->get_barrier_in_prologue();
        launch_dispatch(x.data_ptr(), sf_ptr,
                        topk_idx.data_ptr(), topk_weights_ptr,
                        metadata_send_buffer.data_ptr(),
                        cumulative_local_expert_recv_stats_ptr,
                        psum_num_recv_tokens_per_rank.data_ptr<int>(),
                        psum_num_recv_tokens_per_expert.data_ptr<int>(),
                        num_unaligned_recv_tokens_per_expert.data_ptr<int>(),
                        dst_buffer_slot_idx.data_ptr<int>(),
                        dst_gsge_idx.data_ptr<int>(),
                        context->buffer, context->workspace, mapped_host_workspace,
                        context->hcomm_context->device_context,
                        context->rank_idx, context->num_ranks,
                        num_tokens, num_max_tokens_per_rank,
                        num_experts, num_topk,
                        expert_alignment,
                        cached_mode,
                        do_cpu_sync,
                        num_hidden_bytes,
                        num_sf_packs,
                        sf_token_stride,
                        sf_hidden_stride,
                        num_ub_bytes,
                        num_used_vec_cores,
                        context->num_gpu_timeout_cycles,
                        barrier_in_prologue);

        // URMA still reads x and metadata_send_buffer after the issue kernel exits.
        // No NPU stream tracks that traffic; capture its sources until the epilogue queues the drain.
        auto epilogue = [=, x = x, metadata_send_buffer = metadata_send_buffer, context = context]() {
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
            auto recv_sf = std::optional<torch::Tensor>();
            int recv_sf_token_stride = 0;
            int recv_sf_hidden_stride = 0;
            void* recv_sf_ptr = nullptr;
            if (sf.has_value()) {
                recv_sf_token_stride = num_sf_packs;
                recv_sf_hidden_stride = 1;
                recv_sf = torch::empty_strided(
                    {num_expanded_tokens, num_sf_packs},
                    {recv_sf_token_stride, recv_sf_hidden_stride},
                    sf->options());
                recv_sf_ptr = recv_sf->data_ptr();
            }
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
                recv_sf_ptr,
                recv_topk_weights.has_value() ? recv_topk_weights->data_ptr() : nullptr,
                recv_src_metadata.data_ptr<int>(),
                cached_mode,
                do_zero_padding,
                context->rank_idx, context->num_ranks,
                num_max_tokens_per_rank,
                num_experts, num_topk,
                expert_alignment,
                num_hidden_bytes,
                num_sf_packs,
                recv_sf_token_stride,
                recv_sf_hidden_stride,
                num_ub_bytes,
                num_used_vec_cores,
                context->num_gpu_timeout_cycles,
                not barrier_in_prologue
            );

            // Convert row-major epilogue output to column-major
            if (recv_sf.has_value() and use_cube_aligned_col_major_sf)
                recv_sf = recv_sf->transpose(0, 1).contiguous().transpose(0, 1);

            return pybind11::make_tuple(
                recv_x, recv_sf, recv_topk_weights,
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

        // Defer epilogue and host sync
        if (defer_epilogue) {
            EP_HOST_ASSERT(async_with_compute_stream);
            std::function<pybind11::object()> epilogue_hook = std::move(epilogue);
            return pybind11::make_tuple(
                pybind11::none(), std::optional<EventHandle>(EventHandle()), epilogue_hook);
        }

        // Do epilogue immediately
        const auto result = epilogue();
        const auto event = async_with_compute_stream ?
            std::optional<EventHandle>(EventHandle()) : std::nullopt;
        return pybind11::make_tuple(result, event, pybind11::none());
    }

    pybind11::tuple
    combine(const torch::Tensor& x,
            const std::optional<torch::Tensor>& topk_weights,
            const std::optional<torch::Tensor>& bias_0,
            const std::optional<torch::Tensor>& bias_1,
            const torch::Tensor& src_metadata,
            const torch::Tensor& combined_topk_idx,
            const torch::Tensor& psum_num_recv_tokens_per_rank,
            const int& num_experts,
            const int& num_max_tokens_per_rank,
            const int& num_sms,
            const std::optional<EventHandle>& previous_event,
            const bool& async_with_compute_stream,
            const bool& allocate_on_comm_stream,
            const bool& defer_epilogue,
            const bool& use_fp32_output) const {
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(context->hcomm_context->num_scaleout_ranks == 1 and
                       "hybrid EP combine is not implemented");
        EP_HOST_ASSERT(num_experts % context->num_ranks == 0);

        // Check data tensor
        const auto num_tokens = static_cast<int>(x.size(0));
        const auto hidden = static_cast<int>(x.size(1));
        EP_HOST_ASSERT(x.dim() == 2);
        EP_HOST_ASSERT(x.is_contiguous());
        EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);

        // Check metadata from dispatch
        const auto num_combined_tokens = static_cast<int>(combined_topk_idx.size(0));
        const auto num_topk = static_cast<int>(combined_topk_idx.size(1));
        const auto num_reduced_tokens = static_cast<int>(src_metadata.size(0));
        EP_HOST_ASSERT(num_combined_tokens <= num_max_tokens_per_rank);
        EP_HOST_ASSERT(combined_topk_idx.dim() == 2);
        EP_HOST_ASSERT(combined_topk_idx.is_contiguous());
        EP_HOST_ASSERT(combined_topk_idx.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(src_metadata.dim() == 2 and src_metadata.size(1) == num_topk + 2);
        EP_HOST_ASSERT(src_metadata.size(0) <= context->num_ranks * num_max_tokens_per_rank);
        EP_HOST_ASSERT(src_metadata.is_contiguous());
        EP_HOST_ASSERT(src_metadata.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.dim() == 1);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.size(0) == context->num_ranks);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.is_contiguous());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_rank.scalar_type() == torch::kInt);

        // Check optional tensors
        float* topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->dim() == 1 and topk_weights->size(0) == num_tokens);
            EP_HOST_ASSERT(topk_weights->is_contiguous());
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat);
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        const std::optional<torch::Tensor> bias_opts[2] = {bias_0, bias_1};
        for (int i = 0; i < 2; ++ i) {
            if (bias_opts[i].has_value()) {
                const auto& bias = bias_opts[i].value();
                EP_HOST_ASSERT(bias.dim() == 2);
                EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
                EP_HOST_ASSERT(bias.is_contiguous());
                EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            }
        }

        // Resource configs
        EP_HOST_ASSERT(num_sms > 0);
        const auto num_used_vec_cores = num_sms * runtime->get_num_vec_cores_per_ai_core();
        const auto num_ub_bytes = static_cast<int>(runtime->get_num_ubuf_bytes_per_vec_core());
        EP_HOST_ASSERT(num_ub_bytes > 0);

        // Check buffer size
        EP_HOST_ASSERT(get_combine_buffer_size(
            context->num_ranks, num_max_tokens_per_rank, hidden, num_topk) <= num_buffer_bytes);

        if (low_latency_state and not use_fp32_output and low_latency_state->can_use_combine_mte(
                context->num_ranks, num_max_tokens_per_rank, x.size(1), combined_topk_idx.size(1),
                num_experts, num_used_vec_cores, num_ub_bytes)) {
            return ep_mte::combine(
                context, low_latency_state, x, topk_weights, bias_0, bias_1, src_metadata, combined_topk_idx,
                psum_num_recv_tokens_per_rank, num_experts, num_max_tokens_per_rank,
                num_used_vec_cores, num_ub_bytes, async_with_compute_stream, defer_epilogue);
        }

        const auto token_layout = get_combine_token_layout(
            hidden * static_cast<int>(sizeof(uint16_t)), num_topk);
        const auto send_buffer = torch::empty(
            {num_reduced_tokens, token_layout.get_num_bytes()}, x.options().dtype(torch::kByte));

        // Push data into remote reduce buffers
        const auto barrier_in_prologue = runtime->get_barrier_in_prologue();
        const auto reduce_buffer = launch_combine(
            x.data_ptr(),
            topk_weights_ptr,
            src_metadata.data_ptr<int>(),
            psum_num_recv_tokens_per_rank.data_ptr<int>(),
            context->buffer,
            send_buffer.data_ptr(),
            context->workspace,
            context->hcomm_context->device_context,
            context->rank_idx, context->num_ranks,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            num_ub_bytes,
            num_used_vec_cores,
            context->num_gpu_timeout_cycles,
            barrier_in_prologue
        );

        // URMA still reads x (direct sends) and send_buffer after the issue kernel exits.
        // No NPU stream tracks that traffic; capture its sources until the epilogue queues the drain.
        auto epilogue = [=, x = x, send_buffer = send_buffer, context = context]() {
            // Allocate output tensors
            auto combined_x = torch::empty(
                {num_combined_tokens, hidden}, x.options().dtype(use_fp32_output ? torch::kFloat : torch::kBFloat16));
            auto combined_topk_weights = std::optional<torch::Tensor>();
            float* combined_topk_weights_ptr = nullptr;
            if (topk_weights.has_value()) {
                combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
                combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
            }

            // Reduce pushed data
            launch_combine_reduce_epilogue(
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
                use_fp32_output,
                not barrier_in_prologue
            );

            return pybind11::make_tuple(combined_x, combined_topk_weights);
        };

        // Defer epilogue
        if (defer_epilogue) {
            EP_HOST_ASSERT(async_with_compute_stream);
            std::function<pybind11::object()> epilogue_hook = std::move(epilogue);
            return pybind11::make_tuple(
                pybind11::none(), std::optional<EventHandle>(EventHandle()), epilogue_hook);
        }

        // Do epilogue immediately
        const auto result = epilogue();
        const auto event = async_with_compute_stream ?
            std::optional<EventHandle>(EventHandle()) : std::nullopt;
        return pybind11::make_tuple(result, event, pybind11::none());
    }

    static int64_t get_dispatch_buffer_size(const int& num_max_tokens_per_rank,
                                            const int& hidden, const int& num_sf_packs,
                                            const int& num_topk, const int& element_size,
                                            const int& num_ranks) {
        const auto token_layout = get_dispatch_token_layout(
            hidden * element_size, num_sf_packs, num_topk);
        const auto recv_buffer_layout = layout::BufferLayout(
            token_layout, num_ranks, num_max_tokens_per_rank);
        return recv_buffer_layout.get_num_bytes();
    }

    static int64_t get_combine_buffer_size(const int& num_ranks,
                                           const int& num_max_tokens_per_rank,
                                           const int& hidden, const int& num_topk) {
        const auto token_layout = get_combine_token_layout(
            hidden * static_cast<int>(sizeof(uint16_t)), num_topk);
        const auto reduce_buffer_layout = layout::BufferLayout(
            token_layout, std::min(num_topk, num_ranks), num_max_tokens_per_rank);
        return reduce_buffer_layout.get_num_bytes();
    }

    static int64_t calculate_buffer_size(const int& num_ranks,
                                         const int& num_max_tokens_per_rank, const int& hidden,
                                         int num_topk, const bool& use_fp8_dispatch) {
        EP_HOST_ASSERT(num_ranks > 0);
        EP_HOST_ASSERT(num_max_tokens_per_rank > 0);
        EP_HOST_ASSERT(hidden > 0);
        EP_HOST_ASSERT(num_topk >= 0);

        // NOTES: dispatch requires `kNumTopk <= 32`, so reserve the maximum when top-k is unspecified
        num_topk = num_topk == 0 ? 32 : num_topk;

        // Dispatch layout
        // NOTES: approximate the SF pack count because the size-hint API does not receive an SF tensor
        const auto num_sf_packs = use_fp8_dispatch ? math::ceil_div(hidden, 32) : 0;
        const auto elem_size = use_fp8_dispatch ? sizeof(c10::Float8_e4m3fn) : sizeof(c10::BFloat16);
        const auto num_dispatch_bytes = get_dispatch_buffer_size(
            num_max_tokens_per_rank, hidden, num_sf_packs, num_topk, elem_size, num_ranks);

        // Combine layout
        const auto num_combine_bytes = get_combine_buffer_size(
            num_ranks, num_max_tokens_per_rank, hidden, num_topk);

        // Return the maximum of those layouts, aligned to 2 MB
        return math::align(std::max(num_dispatch_bytes, num_combine_bytes), kNumAllocationAlignmentBytes);
    }
};

}  // namespace deep_ep
