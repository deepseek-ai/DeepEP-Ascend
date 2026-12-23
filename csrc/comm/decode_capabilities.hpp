#pragma once

#include <vector>

namespace deep_ep::comm {

struct DecodeCapabilities {
    int num_vec_cores;
    bool mte_enabled = false;

    explicit DecodeCapabilities(int num_vec_cores): num_vec_cores(num_vec_cores) {}

    template <typename Endpoints, typename Gather>
    std::vector<Endpoints> exchange_endpoints(const Endpoints& local, Gather&& gather) {
        struct Record {
            Endpoints endpoints;
            int num_vec_cores;
        };
        const auto peers = gather(Record{local, num_vec_cores});
        std::vector<Endpoints> endpoints;
        endpoints.reserve(peers.size());
        // The default launch uses the local core count. Every rank must agree.
        mte_enabled = num_vec_cores > 0;
        for (const auto& peer: peers) {
            mte_enabled = mte_enabled and peer.num_vec_cores == num_vec_cores;
            endpoints.push_back(peer.endpoints);
        }
        return endpoints;
    }
};

}  // namespace deep_ep::comm
