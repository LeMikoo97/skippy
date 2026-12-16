#pragma once

// Ownership, top down:
//   PlanStore   owns the current PlanIndex (shared with every lease and
//               snapshot holder; replaced whole by CAS)
//   PlanLease   co-owns one PlanIndex for as long as its configs are read
//   PlanIndex   owns every StagePlan published under it
// Cleanup is RAII only: the last shared_ptr to an index frees its plans.
//
// Nothing here depends on llama.cpp.

#include "atomic_shared.h"
#include "skippy/poison.h"
#include "stage_load.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace skippy {

/// The immutable index of realized plans. Copy-on-write: publishers build a
/// new one and install it with a compare-and-swap, so readers always see a
/// complete index and never block.
struct PlanIndex {
    std::unordered_map<std::string, std::vector<std::shared_ptr<const StagePlan>>> by_key;
};

/// A read lease over the plan store; immutable after construction. The
/// configs hold `string_view`s into plans the index owns, so the lease pins
/// the index (and with it every plan it references) for exactly as long as
/// the configs are alive — with no lock held. This is also what makes a
/// borrowed-from-temporary safe: the pinned index outlives the backend that
/// produced it.
class PlanLease {
public:
    /// An empty lease pins nothing and borrows nothing.
    PlanLease() = default;
    PlanLease(std::shared_ptr<const PlanIndex> pinned,
              std::vector<StageLoadConfig> configs) noexcept
        : pinned_(std::move(pinned)),
          configs_(pinned_ != nullptr ? std::move(configs) : std::vector<StageLoadConfig>{}) {}

    PlanLease(PlanLease&&) noexcept = default;
    PlanLease& operator=(PlanLease&& other) noexcept {
        if (this != &other) {
            // Drop borrowed views before releasing the previous pinned index.
            configs_.clear();
            pinned_ = std::move(other.pinned_);
            configs_ = std::move(other.configs_);
        }
        return *this;
    }
    PlanLease(const PlanLease&) = delete;
    PlanLease& operator=(const PlanLease&) = delete;

    /// View into `configs_`.
    [[nodiscard]] std::span<const StageLoadConfig> configs() const& noexcept { return configs_; }
    [[nodiscard]] std::span<const StageLoadConfig> configs() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the configs it borrows; name the lease first");

private:
    // Declared before configs_, so destroyed after it: the plans the configs
    // borrow from outlive every view into them.
    std::shared_ptr<const PlanIndex> pinned_;
    std::vector<StageLoadConfig> configs_;
};

/// Lock-free plan storage: readers snapshot an atomic index pointer, writers
/// publish copy-on-write via CAS. The handoff is
/// `skippy::detail::atomic_shared_ptr` — `std::atomic<std::shared_ptr<T>>`
/// where the library provides it — and both spellings use a short internal
/// spin on libc++ rather than being truly lock-free. Reads dominate (one per
/// plan call) and publishes are once per model version, so the snapshot stays
/// a few uncontended instructions.
class PlanStore {
public:
    PlanStore() : index_(std::make_shared<const PlanIndex>()) {}

    /// A consistent snapshot. Holding the returned pointer keeps every plan in
    /// it alive; dropping it may free plans nobody else references.
    [[nodiscard]] std::shared_ptr<const PlanIndex> snapshot() const noexcept {
        return index_.load(std::memory_order_acquire);
    }

    /// Publishes `plans` under `key` unless a racing publisher got there
    /// first; either way returns the index that won, so callers observe the
    /// other thread's work instead of planning twice.
    [[nodiscard]] std::shared_ptr<const PlanIndex>
    publish(const std::string& key, const std::vector<std::shared_ptr<const StagePlan>>& plans) {
        std::shared_ptr<const PlanIndex> current = index_.load(std::memory_order_acquire);
        // NOLINTNEXTLINE(skippy-no-raw-loops): a CAS retry loop; the failed exchange refreshes `current`
        for (;;) {
            if (current->by_key.contains(key)) return current; // a racing publisher won
            auto next = std::make_shared<PlanIndex>(*current); // copy-on-write
            next->by_key.emplace(key, plans);
            // CAS on the index handle: the winner installs its index, the loser's
            // `current` is refreshed by the failed exchange and the loop observes
            // the winner.
            if (index_.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                return next;
            }
        }
    }

private:
    skippy::detail::atomic_shared_ptr<const PlanIndex> index_;
};

} // namespace skippy
