// Peer prompt staging after the last whole-layer retry, plus shared pass allocation.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_tiles.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {
namespace mx = basalt::prefill::mxfp8;

bool PromptPath::plan_peer_tiles(int rows, int want, int most, uint64_t avail, int& pass, std::string& err) {
    const Geometry& g = m_.geo();
    auto* tier = m_.tier();
    const int NE = g.n_expert;
    const uint64_t slot = m_.stage_slot();
    const auto work = [&](int width) { return work_bytes(width) - layout_savings(width) + kMargin; };
    const auto added = [&](int n, int width) {
        return tiles::extra_bytes(n, width, (uint64_t) kStreams * g.n_embd, g.n_used, g.n_latent,
                                  NE, mx::act_bytes(width, g.n_latent), kPassChunks);
    };
    const auto borrow = [&](uint64_t bytes) {
        return !tier->tier_failed() && tier->partial_lend() && tier->lend(bytes, true);
    };
    for (int target = want;; target = tiles::narrower(rows, target, kMinChunk)) {
        const auto plan = tiles::plan(rows, target, kMinChunk, kRows, most, slot, avail, work, added, borrow);
        if (tier->tier_failed()) {
            err = "cannot prepare prompt expert tiles";
            return false;
        }
        if (plan.experts) {
            tier->settle();
            rows_ = plan.width;
            fit_ = target;
            pass = plan.chunks;
            tile_ = plan.experts;
            extra_pass_bytes_ = plan.extra;
            if (!tier->frozen()) {
                recent_rows_.assign(g.n_moe, 0);
                recent_.resize((size_t) kRecentRows * g.n_used * g.n_moe);
            }
            offsets_.resize((size_t) pass * (NE + 1));
            basalt::log::info("basalt mistral5", "prompt path: %d x %d rows, two banks of %d experts, %llu MiB staging",
                              pass, rows_, tile_, (unsigned long long) (plan.staging >> 20));
            break;
        }
        if (target == kMinChunk) return true;
    }
    return true;
}

void PromptPath::take_tile_group(bool& ok) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    auto take = [&](size_t bytes) -> void* { return ok ? bufs_.take(bytes, ok) : nullptr; };
    const size_t pairs = (size_t) rows_ * g.n_used;
    Group group{(float*) take(pairs * 4), (float*) take(pairs * g.n_latent * 4),
                take(mx::act_bytes(rows_, g.n_latent)), eb_};
    group.products.bounds = (int32_t*) take((NE + 1) * 4);
    group.products.tok = (int32_t*) take(pairs * 4);
    group.products.dst = (int32_t*) take(pairs * 4);
    if (ok) groups_.push_back(group);
}

// Each additional tiled chunk needs a complete routing group. A stream alone
// suffices only for a layer staged in full.
bool PromptPath::alloc_pass(int pass, int tail_rows, std::string& err) {
    const Geometry& g = m_.geo();
    if (tile_) groups_.push_back({w_->rw, w_->ex_rows, w_->exq, eb_});
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok && tile_) take_tile_group(ok);
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (!tile_ && tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    return true;
}

}  // namespace basalt::models::mistral5
