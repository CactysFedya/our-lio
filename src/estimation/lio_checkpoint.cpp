#include "our_lio/common/checkpoint_io.hpp"
#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

namespace our_lio {
using namespace checkpoint;
constexpr std::uint64_t format=0x4f4c434f56310001ULL;

void TightlyCoupledLioOdometry::saveCheckpoint(std::ostream& out) const {
    put(out,format);flag(out,initialized_);put(out,next_stability_scan_id_);
    put(out,state_.timestamp_ns);matrix(out,state_.pose.rotation);matrix(out,state_.pose.translation);
    matrix(out,state_.velocity);matrix(out,state_.gyro_bias);matrix(out,state_.accel_bias);
    matrix(out,state_.gravity);matrix(out,covariance_);map_.saveCheckpoint(out);
}

void TightlyCoupledLioOdometry::loadCheckpoint(std::istream& in) {
    if (get<std::uint64_t>(in)!=format) throw std::runtime_error("LIO checkpoint format mismatch");
    const bool initialized=flag(in);
    const auto scan=get<std::uint64_t>(in);
    ImuState state;
    state.timestamp_ns=get<std::uint64_t>(in);
    state.pose.rotation=matrix<Mat3>(in);state.pose.translation=matrix<Vec3>(in);
    state.velocity=matrix<Vec3>(in);state.gyro_bias=matrix<Vec3>(in);
    state.accel_bias=matrix<Vec3>(in);state.gravity=matrix<Vec3>(in);
    const auto covariance=matrix<Mat15>(in);
    map_.loadCheckpoint(in);
    initialized_=initialized;
    next_stability_scan_id_=scan;
    state_=state;
    covariance_=covariance;
}
}  // namespace our_lio
