#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_trellis() { return (const void*) dm_peer_kernel<false, false, true>; }
}  // namespace basalt::kernels
