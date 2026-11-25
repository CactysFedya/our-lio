#pragma once

#include "our_lio/common/types.hpp"

#include <array>
#include <vector>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace our_lio {

enum class ScanPhase {
    imu, deskew, registration, eskf, evidence, hmm, persistence,
    transform, fusion, finalize, registration_lookup, evidence_lookup, fusion_lookup, count
};

struct FixedPlanePair {
    Vec3 local, center, normal;
    double prefit;
    std::size_t point_index;
    std::array<int,3> voxel;
};
struct SurfelObservation {
    int x,y,z;
    std::uint64_t scan,birth,last_geometry;
    std::size_t points,updates;
    double normalized_residual,persistent,transient,dynamic,trust_before,trust_after;
};

struct SurfaceInformation {
    std::array<int,3> voxel;
    Mat6 information;
    std::size_t pairs;
};

struct ScanProfile {
    bool paired_diagnostics = false;
    bool surfel_history = false;
    bool surface_information = false;
    std::vector<SurfaceInformation> surface_terms;
    std::vector<FixedPlanePair> fixed_pairs;
    std::vector<SurfelObservation> history;
    double fixed_postfit_abs_sum_m = 0;
    double fixed_prefit_abs_sum_m = 0;
    static constexpr std::array<std::string_view, static_cast<std::size_t>(ScanPhase::count)> names{
        "imu", "deskew", "registration", "eskf", "evidence", "hmm", "persistence",
        "transform", "fusion", "finalize", "registration_lookup", "evidence_lookup", "fusion_lookup"
    };
    std::array<double, names.size()> milliseconds{};
    std::array<std::size_t, names.size()> calls{};
    std::array<std::uint64_t, 3> association_digest{
        14695981039346656037ULL, 14695981039346656037ULL, 14695981039346656037ULL};
    std::array<std::size_t, 3> association_matches{};
    double prefit_signed_sum_m = 0;
    double postfit_signed_sum_m = 0;
    double postfit_abs_sum_m = 0;
    std::size_t finalize_visited = 0;
    std::size_t finalize_eigensolves = 0;
};

// Привязка только на текущем потоке и только на время одного вызова.
inline thread_local ScanProfile* active_scan_profile = nullptr;

template<class Match>
void recordAssociation(std::size_t stage, const Match& match) noexcept {
    if (!active_scan_profile) return;
    auto& hash = active_scan_profile->association_digest[stage];
    const auto push = [&](std::uint32_t value) {
        hash = (hash ^ value) * 1099511628211ULL;
    };
    push(match.has_value());
    if (!match) return;
    ++active_scan_profile->association_matches[stage];
    push(static_cast<std::uint32_t>(match->key.x));
    push(static_cast<std::uint32_t>(match->key.y));
    push(static_cast<std::uint32_t>(match->key.z));
}

class ScanProfileScope {
public:
    explicit ScanProfileScope(ScanProfile* profile) noexcept : previous_(active_scan_profile) {
        active_scan_profile = profile;
    }
    ~ScanProfileScope() { active_scan_profile = previous_; }
    ScanProfileScope(const ScanProfileScope&) = delete;
    ScanProfileScope& operator=(const ScanProfileScope&) = delete;

private:
    ScanProfile* previous_;
};

class ScanTimer {
public:
    explicit ScanTimer(ScanPhase phase) noexcept
        : profile_(active_scan_profile), phase_(static_cast<std::size_t>(phase)) {
        if (profile_) started_ = Clock::now();
    }
    ~ScanTimer() { stop(); }
    ScanTimer(const ScanTimer&) = delete;
    ScanTimer& operator=(const ScanTimer&) = delete;

    void stop() noexcept {
        if (!profile_) return;
        profile_->milliseconds[phase_] +=
            std::chrono::duration<double, std::milli>(Clock::now() - started_).count();
        ++profile_->calls[phase_];
        profile_ = nullptr;
    }

private:
    using Clock = std::chrono::steady_clock;
    ScanProfile* profile_;
    std::size_t phase_;
    Clock::time_point started_{};
};

}  // namespace our_lio
