#define main historical_benchmark_main
#include "dynamic_motion_ab_benchmark.cpp"
#undef main

#include <Eigen/Cholesky>
#include <sstream>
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
    std::cout<<"profile,successful,translation_ate_m,angle_rmse_deg,rpe_translation_m,rpe_angle_deg,mean_pose_nees\n";
    for(int mode=0;mode<5;++mode) {
        auto opts=stabilityOptions();
        const bool dirty=mode!=0;
        const bool b1=mode==2 || mode==4;
        const bool b2=mode==3 || mode==4;
        opts.finalize_mode=dirty?FinalizeMode::dirty:FinalizeMode::full;
        opts.checked_correction=b1;opts.reset_covariance=b2;
        TightlyCoupledLioOdometry odometry(opts);
        odometry.initialize(reference,seed);
        Aggregate m;
        Pose previous_estimate=seed.pose,previous_truth=seed.pose;
        for(int k=0;k<kWarmupScans+kDynamicScans;++k) {
            const auto begin=static_cast<std::uint64_t>(k)*kScanDurationNs;
            const auto end=begin+kScanDurationNs;
            const auto result=odometry.process(makeRawScan(environment,begin,end),makeImu(begin,end),end);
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
        std::cout<<label(b1,b2,dirty)<<','<<m.good<<','<<std::sqrt(m.t2/m.good)<<','
                 <<std::sqrt(m.r2/m.good)<<','<<std::sqrt(m.dt2/m.good)<<','
                 <<std::sqrt(m.dr2/m.good)<<','<<m.nees/m.good<<'\n';
    }
    return 0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
