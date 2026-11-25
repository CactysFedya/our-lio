// Переиспользуем входы исторического движущегося A/B без изменения генераторов.
#define main historical_benchmark_main
#include "dynamic_motion_ab_benchmark.cpp"
#undef main
#include "our_lio/common/scan_profile.hpp"
#include <stdexcept>

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equalSurfel(const Surfel& a, const Surfel& b) {
    check(a.mean==b.mean && a.normal==b.normal && a.covariance==b.covariance &&
          a.planarity==b.planarity && a.valid==b.valid && a.observations==b.observations &&
          a.effective_observations==b.effective_observations &&
          a.stability.persistent==b.stability.persistent &&
          a.stability.transient==b.stability.transient && a.stability.dynamic==b.stability.dynamic &&
          a.map_persistence_trust==b.map_persistence_trust &&
          a.stability_updates==b.stability_updates &&
          a.map_persistence_updates==b.map_persistence_updates, "surfel differs");
}

void equalMaps(const VoxelMap& a, const VoxelMap& b) {
    check(a.voxelCount()==b.voxelCount() && a.candidateCount()==b.candidateCount(), "map counts differ");
    const auto x=a.surfelSnapshot(), y=b.surfelSnapshot();
    check(x.size()==y.size(), "valid surfel set differs");
    // Порядок вставок и ключи одинаковы. Отдельно проверяем ассоциации.
    for(std::size_t i=0;i<x.size();++i) equalSurfel(x[i],y[i]);
}

PointCloud plane(double offset) {
    PointCloud cloud;
    for(int x=1;x<=8;++x) for(int y=1;y<=8;++y)
        cloud.push_back({Vec3(offset+0.08*x,0.08*y,0.1),0});
    return cloud;
}

void mutationPaths() {
    VoxelMap full(1, FinalizeMode::full), dirty(1, FinalizeMode::dirty);
    auto base=plane(0);
    auto thin=plane(8);
    thin.resize(3);
    full.insert(base); dirty.insert(base);
    full.insert(thin); dirty.insert(thin);
    full.finalize(); dirty.finalize();
    check(!dirty.findSurfel({8,0,0}), "underpopulated voxel valid");
    equalMaps(full,dirty);
    auto refill=plane(8);
    full.insert(refill); dirty.insert(refill);
    full.finalize(); dirty.finalize();
    check(dirty.findSurfel({8,0,0}).has_value(), "voxel should become valid");
    equalMaps(full,dirty);

    SurfelEvidenceAccumulator evidence;
    evidence.add({0,0,0},0.35,0.02);
    for (std::uint64_t i=1;i<=8;++i) {
        full.applyStabilityEvidence(evidence,i);
        dirty.applyStabilityEvidence(evidence,i);
    }
    ScanProfile no_geometry;
    full.finalize();
    { ScanProfileScope capture(&no_geometry); dirty.finalize(); }
    check(no_geometry.finalize_visited==0, "P/T/D update marked geometry dirty");
    equalMaps(full,dirty);

    StabilityMapFusionOptions zero;
    zero.unmatched_geometry_weight=0;
    zero.minimum_geometry_weight=0;
    full.insertStabilityAware(plane(16),zero);
    dirty.insertStabilityAware(plane(16),zero);
    full.finalize(); dirty.finalize();
    check(!dirty.findSurfel({16,0,0}), "zero-weight geometry should not become valid");
    equalMaps(full,dirty);

    StabilityMapFusionOptions probation;
    probation.enable_candidate_probation=true;
    probation.candidate.required_observation_scans=3;
    for (std::uint64_t i=1;i<=3;++i) {
        const auto a=full.insertStabilityAware(plane(20),i,probation);
        const auto b=dirty.insertStabilityAware(plane(20),i,probation);
        check(a.promoted_candidates==b.promoted_candidates,"promotion differs");
        full.finalize(); dirty.finalize();
        equalMaps(full,dirty);
    }
    check(dirty.findSurfel({20,0,0}).has_value(), "candidate promotion not exercised");
    dirty.insert(plane(24));
    auto copy=dirty;
    dirty.clear();
    dirty.finalize();
    check(dirty.voxelCount()==0,"clear left stale keys");
    copy.finalize();
    check(copy.findSurfel({24,0,0}).has_value(),"copy lost pending keys");
}

void sequence(const TightlyCoupledLioOptions& full_opts) {
    auto dirty_opts=full_opts;
    dirty_opts.finalize_mode=FinalizeMode::dirty;
    const auto environment=makeEnvironment();
    const auto reference=initialReferenceCloud(environment);
    ImuState seed;
    seed.pose=truthPose(0);
    seed.velocity=kVelocityWorld;
    TightlyCoupledLioOdometry full(full_opts), dirty(dirty_opts), unprofiled(full_opts);
    for (auto* runner : {&full,&dirty,&unprofiled}) runner->initialize(reference,seed);
    std::size_t visited_full=0, visited_dirty=0;
    for(int i=0;i<kWarmupScans+kDynamicScans;++i) {
        const auto start=static_cast<std::uint64_t>(i)*kScanDurationNs;
        const auto end=start+kScanDurationNs;
        const auto scan=makeRawScan(environment,start,end);
        const auto imu=makeImu(start,end);
        ScanProfile pf,pd;
        const auto process=[&](auto& runner,ScanProfile* profile) {
            ScanProfileScope capture(profile);
            return runner.process(scan,imu,end);
        };
        const auto a=process(full,&pf), b=process(dirty,&pd), c=process(unprofiled,nullptr);
        check(a.success && b.success && c.success,"synthetic scan failed");
        for(const auto* x:{&b,&c}) {
            check(a.corrected_pose.translation==x->corrected_pose.translation &&
                  a.corrected_pose.rotation==x->corrected_pose.rotation &&
                  a.covariance==x->covariance &&
                  a.lidar_linearization.normal_matrix==x->lidar_linearization.normal_matrix &&
                  a.lidar_linearization.gradient==x->lidar_linearization.gradient &&
                  a.lidar_linearization.correspondences==x->lidar_linearization.correspondences,
                  "state/covariance/matching differs");
        }
        check(full.state().velocity==dirty.state().velocity &&
              full.state().gyro_bias==dirty.state().gyro_bias &&
              full.state().accel_bias==dirty.state().accel_bias,"velocity/bias differs");
        check(pf.association_digest==pd.association_digest &&
              pf.association_matches==pd.association_matches,"association trace differs");
        equalMaps(full.map(),dirty.map());
        equalMaps(full.map(),unprofiled.map());
        visited_full+=pf.finalize_visited;
        visited_dirty+=pd.finalize_visited;
    }
    check(visited_dirty<visited_full,"dirty path never omitted clean voxels");
    std::cout << "synthetic visited full=" << visited_full << " dirty=" << visited_dirty << '\n';
}
}  // namespace

int main() try {
    mutationPaths();
    sequence(baselineOptions());
    sequence(stabilityOptions());
    return 0;
} catch(const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
