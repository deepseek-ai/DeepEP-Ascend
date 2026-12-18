#pragma once

#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

#include <acl/acl_rt.h>
#include <hcomm/hcomm_res.h>

#include <deep_ep/common/exception.hpp>

namespace deep_ep::comm {

template <typename Enumerate>
EndpointDesc select_scaleup_endpoint(std::string_view eid, int topology_device, int num_scaleout_ranks,
                                     bool use_direct_eid, Enumerate enumerate) {
    EP_HOST_ASSERT(eid.size() == sizeof(CommAddr{}.eid) and "the scale-up endpoint id is malformed");
    if (not use_direct_eid or num_scaleout_ranks != 1) {
        std::optional<EndpointDesc> match;
        for (const auto& candidate: enumerate())
            if (candidate.protocol == COMM_PROTOCOL_UBC_CTP and
                std::memcmp(candidate.commAddr.raws, eid.data(), eid.size()) == 0)
                match = candidate;
        EP_HOST_ASSERT(match.has_value() and "the device reports no UBC_CTP endpoint");
        return *match;
    }

    // Enumerating every endpoint can fail during IP resolution for an unrelated
    // transport. Single-domain CLOS groups already have the local layer-1 EID.
    EP_HOST_ASSERT(eid.find_first_not_of('\0') != std::string_view::npos and "invalid all-zero CLOS EID");
    int32_t device = -1, physical_device = -1;
    ACL_CHECK(aclrtGetDevice(&device));
    ACL_CHECK(aclrtGetPhyDevIdByUserDevId(device, &physical_device));
    EP_HOST_ASSERT(physical_device >= 0 and physical_device == topology_device and
                   "the current device does not match the cached CLOS topology");

    EndpointDesc desc{};
    desc.protocol = COMM_PROTOCOL_UBC_CTP;
    desc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    desc.loc.device.devPhyId = physical_device;
    desc.commAddr.type = COMM_ADDR_TYPE_EID;
    std::memcpy(desc.commAddr.eid, eid.data(), eid.size());
    return desc;
}

}  // namespace deep_ep::comm
