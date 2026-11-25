#include "our_lio/common/checkpoint_io.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>

namespace our_lio {
namespace {
using namespace checkpoint;
constexpr std::uint64_t legacy_format=0x4f4c564d00000001ULL;
constexpr std::uint64_t eigensupport_format=0x4f4c564d00000002ULL;
constexpr std::uint64_t rank_format=0x4f4c564d00000003ULL;
std::uint64_t formatFor(PlaneValidity validity) {
    switch (validity) {
    case PlaneValidity::legacy: return legacy_format;
    case PlaneValidity::eigensupport: return eigensupport_format;
    case PlaneValidity::rank: return rank_format;
    }
    throw std::runtime_error("Unknown plane validity");
}
void keyOut(std::ostream& o,const VoxelKey& k) {put(o,k.x);put(o,k.y);put(o,k.z);}
VoxelKey keyIn(std::istream& i) {return {get<int>(i),get<int>(i),get<int>(i)};}
void probabilities(std::ostream& o,const StabilityProbabilities& p) {
    put(o,p.persistent);put(o,p.transient);put(o,p.dynamic);
}
StabilityProbabilities probabilities(std::istream& i) {
    return {get<double>(i),get<double>(i),get<double>(i)};
}
void surfel(std::ostream& o,const Surfel& s) {
    matrix(o,s.mean);matrix(o,s.covariance);matrix(o,s.normal);
    put(o,s.observations);put(o,s.effective_observations);put(o,s.planarity);flag(o,s.valid);
    probabilities(o,s.stability);put(o,s.stability_updates);put(o,s.map_persistence_trust);
    put(o,s.map_persistence_updates);
}
Surfel surfel(std::istream& i) {
    Surfel s;
    s.mean=matrix<Vec3>(i);s.covariance=matrix<Mat3>(i);s.normal=matrix<Vec3>(i);
    s.observations=get<std::size_t>(i);s.effective_observations=get<double>(i);
    s.planarity=get<double>(i);s.valid=flag(i);s.stability=probabilities(i);
    s.stability_updates=get<std::size_t>(i);s.map_persistence_trust=get<double>(i);
    s.map_persistence_updates=get<std::size_t>(i);
    return s;
}
template<class Map>
std::vector<VoxelKey> sortedKeys(const Map& map) {
    std::vector<VoxelKey> keys;
    keys.reserve(map.size());
    for (const auto& entry:map) keys.push_back(entry.first);
    std::sort(keys.begin(),keys.end(),[](const VoxelKey& a,const VoxelKey& b){
        return std::tie(a.x,a.y,a.z)<std::tie(b.x,b.y,b.z);
    });
    return keys;
}
std::size_t count(std::istream& i) {
    auto n=get<std::size_t>(i);
    if (n>5000000) throw std::runtime_error("Checkpoint map record limit exceeded");
    return n;
}
}  // namespace

void VoxelMap::saveCheckpoint(std::ostream& o) const {
    put(o,formatFor(plane_validity_));
    put(o,voxel_size_);put(o,observation_scan_);put(o,voxels_.size());
    for (const auto& key:sortedKeys(voxels_)) {
        const auto& v=voxels_.at(key);
        keyOut(o,key);matrix(o,v.sum);matrix(o,v.sum_outer);put(o,v.count);put(o,v.weight_sum);
        surfel(o,v.surfel);probabilities(o,v.stability);put(o,v.stability_updates);
        put(o,v.map_persistence_trust);put(o,v.map_persistence_updates);
        flag(o,v.has_stability_scan);put(o,v.last_stability_scan);put(o,v.birth_scan);
        put(o,v.last_geometry_scan);
    }
    put(o,dirty_keys_.size());
    for(const auto& key:dirty_keys_) keyOut(o,key);
    put(o,candidates_.size());
    for(const auto& key:sortedKeys(candidates_)) {
        const auto& c=candidates_.at(key);
        keyOut(o,key);
        put(o,c.options_.required_observation_scans);put(o,c.options_.max_missed_scans);
        put(o,c.state_.options_.required_observation_scans);put(o,c.state_.options_.max_missed_scans);
        flag(o,c.state_.has_observation_);put(o,c.state_.last_seen_scan_);
        put(o,c.state_.observation_scans_);flag(o,c.state_.promoted_);
        flag(o,c.has_scan_);put(o,c.last_scan_id_);
        matrix(o,c.sum_);matrix(o,c.sum_outer_);put(o,c.weight_sum_);put(o,c.point_count_);
    }
}

void VoxelMap::loadCheckpoint(std::istream& i) {
    const auto expected=formatFor(plane_validity_);
    if(get<std::uint64_t>(i)!=expected || get<double>(i)!=voxel_size_)
        throw std::runtime_error("Checkpoint format, plane criterion or voxel size mismatch");
    VoxelMap next(voxel_size_,finalize_mode_,plane_validity_);
    next.observation_scan_=get<std::uint64_t>(i);
    const auto n=count(i);
    next.voxels_.reserve(n);
    for(std::size_t x=0;x<n;++x) {
        const auto key=keyIn(i);
        auto [entry,inserted]=next.voxels_.try_emplace(key);
        if(!inserted) throw std::runtime_error("Duplicate checkpoint voxel");
        auto& v=entry->second;
        v.sum=matrix<Vec3>(i);v.sum_outer=matrix<Mat3>(i);v.count=get<std::size_t>(i);
        v.weight_sum=get<double>(i);v.surfel=surfel(i);v.stability=probabilities(i);
        v.stability_updates=get<std::size_t>(i);v.map_persistence_trust=get<double>(i);
        v.map_persistence_updates=get<std::size_t>(i);v.has_stability_scan=flag(i);
        v.last_stability_scan=get<std::uint64_t>(i);v.birth_scan=get<std::uint64_t>(i);
        v.last_geometry_scan=get<std::uint64_t>(i);
    }
    const auto dirty=count(i);
    for(std::size_t x=0;x<dirty;++x) {
        const auto key=keyIn(i);
        auto& v=next.voxels_.at(key);
        if(v.geometry_dirty) throw std::runtime_error("Duplicate checkpoint dirty key");
        v.geometry_dirty=true;next.dirty_keys_.push_back(key);
    }
    const auto candidates=count(i);
    next.candidates_.reserve(candidates);
    for(std::size_t x=0;x<candidates;++x) {
        const auto key=keyIn(i);
        const GeometryCandidateOptions options{get<std::size_t>(i),get<std::uint64_t>(i)};
        auto [entry,inserted]=next.candidates_.try_emplace(key,options);
        if(!inserted) throw std::runtime_error("Duplicate checkpoint candidate");
        auto& c=entry->second;
        c.state_.options_={get<std::size_t>(i),get<std::uint64_t>(i)};
        c.state_.has_observation_=flag(i);c.state_.last_seen_scan_=get<std::uint64_t>(i);
        c.state_.observation_scans_=get<std::size_t>(i);c.state_.promoted_=flag(i);
        c.has_scan_=flag(i);c.last_scan_id_=get<std::uint64_t>(i);c.sum_=matrix<Vec3>(i);
        c.sum_outer_=matrix<Mat3>(i);c.weight_sum_=get<double>(i);c.point_count_=get<std::size_t>(i);
    }
    // Моменты dirty сохраняются, если снимок сделан до finalize; очередь full не нужна.
    if (finalize_mode_==FinalizeMode::full) {
        for(const auto& key:next.dirty_keys_) next.voxels_.at(key).geometry_dirty=false;
        next.dirty_keys_.clear();
    }
    *this=std::move(next);
}

}  // namespace our_lio
