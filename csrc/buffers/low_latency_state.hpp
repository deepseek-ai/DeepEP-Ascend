#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "../comm/decode_capabilities.hpp"
#include "../runtime/jit.hpp"
#include "../kernels/ep/low_latency_policy.hpp"
#include "../utils/event.hpp"

namespace deep_ep {

class EPLowLatencyState {
    struct Completion {
        c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
        EventHandle event{stream};
    };

    std::optional<Completion> last_completion;

    static bool stream_is_captured() {
        aclmdlRICaptureStatus status{};
        aclmdlRI model = nullptr;
        ACL_CHECK(aclmdlRICaptureGetInfo(c10_npu::getCurrentNPUStream(), &status, &model));
        return status != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    }

public:
    static std::optional<comm::DecodeCapabilities> local_capabilities(int num_ranks) {
        // Only the group size can rule out negotiation. A locally ineligible rank must still participate.
        if (not is_decode_rank_count(num_ranks))
            return std::nullopt;
        const auto* soc = aclrtGetSocName();
        const bool capable = soc and std::string_view(soc) == "Ascend950DT_9582" and
            runtime->get_npu_arch() == 3510 and
            runtime->get_num_vec_cores() >= 64 and runtime->get_num_vec_cores_per_ai_core() == 2 and
            runtime->get_num_ubuf_bytes_per_vec_core() == 216 * 1024;
        return comm::DecodeCapabilities(capable ? runtime->get_num_vec_cores() : 0);
    }

    void reset() {
        last_completion.reset();
    }

    void prepare() const {
        if (last_completion and last_completion->stream != c10_npu::getCurrentNPUStream())
            last_completion->event.current_stream_wait();
    }

    bool can_use_dispatch_mte(int num_ranks, int num_max_tokens_per_rank, int64_t hidden, int64_t num_topk,
                              int num_experts, int num_vec_cores, int num_ub_bytes, bool cached_mode) const {
        return supports_dispatch_mte(num_ranks, num_max_tokens_per_rank, hidden, num_topk,
                                     num_experts, num_vec_cores, num_ub_bytes, cached_mode) and
               not stream_is_captured();
    }

    bool can_use_combine_mte(int num_ranks, int num_max_tokens_per_rank, int64_t hidden, int64_t num_topk,
                             int num_experts, int num_vec_cores, int num_ub_bytes) const {
        return supports_combine_mte(num_ranks, num_max_tokens_per_rank, hidden, num_topk,
                                    num_experts, num_vec_cores, num_ub_bytes) and
               not stream_is_captured();
    }

    // Track MTE epilogues only. Native uses the public current-stream event.
    void record_completion() {
        last_completion.emplace();
    }

    EventHandle completion_event() const {
        return last_completion.value().event;
    }
};

}  // namespace deep_ep
