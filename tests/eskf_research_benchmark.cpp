#define main historical_benchmark_main
#include "dynamic_motion_ab_benchmark.cpp"
#undef main

#include <Eigen/Cholesky>
#include <sstream>
#include <random>
#include "our_lio/common/scan_profile.hpp"
#include <stdexcept>
#include <string_view>

namespace {
std::string mapBytes(const VoxelMap& map) {
    std::ostringstream s(std::ios::binary);
    map.saveCheckpoint(s);
    return s.str();
}
const char* label(bool b1,bool b2,bool dirty) {
    if(b1&&b2) return "B1+B2";
    if(b1) return "B1";
    if(b2) return "B2";
    return dirty?"V1+dirty":"V1";
}
struct Aggregate {
    double t2=0,r2=0,dt2=0,dr2=0,nees=0;
    double imu_ms=0,core_ms=0;
    std::size_t good=0;
};
void sameState(const TightlyCoupledLioOdometry& a,const TightlyCoupledLioOdometry& b) {
    if(a.state().timestamp_ns!=b.state().timestamp_ns ||
       a.state().pose.translation!=b.state().pose.translation ||
       a.state().pose.rotation!=b.state().pose.rotation ||
       a.state().velocity!=b.state().velocity || a.state().gyro_bias!=b.state().gyro_bias ||
       a.state().accel_bias!=b.state().accel_bias || a.covariance()!=b.covariance())
        throw std::runtime_error("Checkpoint continuation changed the estimated state");
}
void checkedCheckpoint(const TightlyCoupledLioOptions& opts,const Environment& environment,
                       const PointCloud& reference,const ImuState& seed) {
    VoxelMap original_map(1,FinalizeMode::dirty), restored_map(1,FinalizeMode::dirty);
    PointCloud candidate, ordinary;
    for(int x=1;x<=3;++x) for(int y=1;y<=3;++y) {
        candidate.push_back({Vec3(5+x*.1,y*.1,.1),0});
        ordinary.push_back({Vec3(x*.1,y*.1,.1),0});
    }
    original_map.insert(ordinary); // Снимок до finalize: очередь dirty тоже нужна.
    StabilityMapFusionOptions probation;
    probation.enable_candidate_probation=true;
    probation.candidate.required_observation_scans=3;
    for(std::uint64_t scan : {1,2}) {
        const auto r=original_map.insertStabilityAware(candidate,scan,probation);
        if(r.promoted_candidates) throw std::runtime_error("Fixture prematurely promoted candidate");
    }
    std::istringstream map_checkpoint(mapBytes(original_map));
    restored_map.loadCheckpoint(map_checkpoint);
    for(auto* map : {&original_map,&restored_map}) {
        const auto r=map->insertStabilityAware(candidate,3,probation);
        map->finalize();
        if(r.promoted_candidates!=1 || map->surfelSnapshot().size()!=2)
            throw std::runtime_error("Checkpoint lost probation state or dirty geometry");
    }
    if(mapBytes(original_map)!=mapBytes(restored_map))
        throw std::runtime_error("Checkpoint probation continuation differs");

    TightlyCoupledLioOdometry a(opts), restored(opts);
    a.initialize(reference,seed);
    for(int k=0;k<8;++k) {
        const auto begin=static_cast<std::uint64_t>(k)*kScanDurationNs;
        const auto end=begin+kScanDurationNs;
        const auto scan=makeRawScan(environment,begin,end);
        const auto imu=makeImu(begin,end);
        if(!a.process(scan,imu,end).success) throw std::runtime_error("Checkpoint fixture failed");
        if(k==3) {
            std::stringstream bytes;
            a.saveCheckpoint(bytes);
            restored.loadCheckpoint(bytes);
            sameState(a,restored);
            auto frozen_opts=opts;
            frozen_opts.frozen_map=true;
            TightlyCoupledLioOdometry frozen(frozen_opts);
            bytes.seekg(0);
            frozen.loadCheckpoint(bytes);
            const auto before=mapBytes(frozen.map());
            const auto target=end+kScanDurationNs;
            if(!frozen.process(makeRawScan(environment,end,target),makeImu(end,target),target).success ||
               before!=mapBytes(frozen.map()) || frozen.state().timestamp_ns!=target)
                throw std::runtime_error("Frozen map mutated or replay failed");
            std::istringstream truncated(bytes.str().substr(0,71));
            try {
                restored.loadCheckpoint(truncated);
                throw std::logic_error("Accepted truncated checkpoint");
            } catch(const std::runtime_error&) { sameState(a,restored); }
        } else if (k>3) {
            const auto r=restored.process(scan,imu,end);
            if(!r.success) throw std::runtime_error("Restored fixture failed");
            sameState(a,restored);
            if(mapBytes(a.map())!=mapBytes(restored.map()))
                throw std::runtime_error("Restored full map checkpoint differs");
        }
    }
}
}  // namespace

int main(int argc,char** argv) try {
    const auto environment=makeEnvironment();
    const auto reference=initialReferenceCloud(environment);
    ImuState seed;
    seed.pose=truthPose(0);
    seed.velocity=kVelocityWorld;
    if(argc==2 && std::string_view(argv[1])=="--checkpoint-test") {
        auto opts=stabilityOptions();
        opts.finalize_mode=FinalizeMode::dirty;
        checkedCheckpoint(opts,environment,reference,seed);
        std::cout<<"PASS state continuation, frozen map and truncated snapshot\n";
        return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="--nis-test") {
        std::mt19937_64 rng(5105);
        std::normal_distribution<double> gaussian;
        constexpr double P=2, R=0.25;
        constexpr int samples=6000;
        double nis=0,nees=0;
        const Mat15 prior=Mat15::Identity()*P;
        Mat15 information=Mat15::Zero();
        information(3,3)=1/R;
        for(int i=0;i<samples;++i) {
            const double truth=std::sqrt(P)*gaussian(rng);
            const double measure=truth+std::sqrt(R)*gaussian(rng);
            Vec15 gradient=Vec15::Zero();
            gradient(3)=-measure/R;
            ErrorStateFilter filter({},prior);
            if(filter.correctChecked(information,gradient)!=CorrectionStatus::accepted)
                throw std::runtime_error("Checked solver rejected Gaussian fixture");
            const double estimate=filter.state().pose.translation.x();
            if(std::abs(estimate-P/(P+R)*measure)>1e-13)
                throw std::runtime_error("Repeated prior or incorrect weighting");
            nis+=measure*measure/(P+R);
            nees+=(truth-estimate)*(truth-estimate)/filter.covariance()(3,3);
        }
        nis/=samples;nees/=samples;
        if(std::abs(nis-1)>.06 || std::abs(nees-1)>.06)
            throw std::runtime_error("Scalar NIS/NEES coverage differs");
        std::cout<<"PASS independent Gaussian NIS="<<nis<<" NEES="<<nees<<" n="<<samples<<'\n';
        return 0;
    }
    std::cout<<"profile,successful,translation_ate_m,angle_rmse_deg,rpe_translation_m,rpe_angle_deg,"
               "mean_pose_nees,imu_ms_per_scan,core_ms_per_scan,ceiling_surfels,ceiling_z_rmse_m\n";
    for(int mode=0;mode<9;++mode) {
        auto opts=stabilityOptions();
        const bool dirty=mode!=0;
        const bool b1=mode==2 || mode>=4;
        const bool b2=mode==3 || mode>=4;
        opts.finalize_mode=dirty?FinalizeMode::dirty:FinalizeMode::full;
        opts.checked_correction=b1;opts.reset_covariance=b2;
        opts.imu_model.midpoint=mode==5 || mode>=7;
        opts.imu_model.discretization=(mode==6 || mode==7)?ImuDiscretization::simpson:
            mode==8?ImuDiscretization::van_loan:ImuDiscretization::legacy;
        const char* name=mode==5?"B1+B2+midpoint":mode==6?"B1+B2+simpson":
            mode==7?"B1+B2+midpoint+simpson":mode==8?"B1+B2+midpoint+van_loan":
            label(b1,b2,dirty);
        TightlyCoupledLioOdometry odometry(opts);
        odometry.initialize(reference,seed);
        Aggregate m;
        Pose previous_estimate=seed.pose,previous_truth=seed.pose;
        for(int k=0;k<kWarmupScans+kDynamicScans;++k) {
            const auto begin=static_cast<std::uint64_t>(k)*kScanDurationNs;
            const auto end=begin+kScanDurationNs;
            const auto scan=makeRawScan(environment,begin,end);
            const auto imu=makeImu(begin,end);
            ScanProfile profile;
            const auto started=std::chrono::steady_clock::now();
            const auto result=[&]{ScanProfileScope scope(&profile);return odometry.process(scan,imu,end);}();
            m.core_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            m.imu_ms+=profile.milliseconds[static_cast<std::size_t>(ScanPhase::imu)];
            if(!result.success) throw std::runtime_error("Ablation estimator rejected synthetic scan");
            const auto truth=truthPose(end);
            const auto estimate=result.corrected_pose;
            const double e=rotationErrorDegrees(estimate.rotation,truth.rotation);
            const double dr=rotationErrorDegrees(previous_estimate.rotation.transpose()*estimate.rotation,
                                                   previous_truth.rotation.transpose()*truth.rotation);
            m.t2+=(estimate.translation-truth.translation).squaredNorm();
            m.r2+=e*e;
            m.dt2+=(previous_estimate.inverse().transform(estimate.translation)-
                   previous_truth.inverse().transform(truth.translation)).squaredNorm();
            m.dr2+=dr*dr;
            Eigen::Matrix<double,6,1> error;
            const Eigen::AngleAxisd attitude(estimate.rotation.transpose()*truth.rotation);
            error.head<3>()=attitude.axis()*attitude.angle();
            error.tail<3>()=truth.translation-estimate.translation;
            const Mat6 P=result.covariance.block<6,6>(0,0);
            m.nees+=error.dot(P.ldlt().solve(error));
            ++m.good;
            previous_estimate=estimate;previous_truth=truth;
        }
        std::size_t planes=0;
        double z2=0;
        for(const auto& surfel:odometry.map().surfelSnapshot()) {
            const auto& center=surfel.mean;
            if (std::abs(center.x())<3.7 && std::abs(center.y())<3.7 &&
                std::abs(center.z()-3.)<.35 && std::abs(surfel.normal.z())>.85) {
                ++planes;
                z2+=(center.z()-3.)*(center.z()-3.);
            }
        }
        if (!planes) throw std::runtime_error("Synthetic ceiling has no valid samples");
        std::cout<<name<<','<<m.good<<','<<std::sqrt(m.t2/m.good)<<','
                 <<std::sqrt(m.r2/m.good)<<','<<std::sqrt(m.dt2/m.good)<<','
                 <<std::sqrt(m.dr2/m.good)<<','<<m.nees/m.good<<','<<m.imu_ms/m.good<<','
                 <<m.core_ms/m.good<<','<<planes<<','<<std::sqrt(z2/planes)<<'\n';
    }
    return 0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
