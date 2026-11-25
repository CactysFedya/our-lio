#include "our_lio/imu/imu_propagator.hpp"

#include <Eigen/Geometry>

#include <cmath>

namespace our_lio {

namespace {

Mat3 expSO3(const Vec3& omega) {
    const double angle = omega.norm();

    if (angle < 1e-12) {
        Mat3 skew;

        skew <<
            0.0,       -omega.z(),  omega.y(),
            omega.z(),  0.0,       -omega.x(),
           -omega.y(),  omega.x(),  0.0;

        return Mat3::Identity() + skew;
    }

    return Eigen::AngleAxisd(
        angle,
        omega / angle
    ).toRotationMatrix();
}

}  // namespace

ImuState ImuPropagator::propagate(
    const ImuState& state,
    const ImuSample& previous,
    const ImuSample& current,
    bool midpoint
) {
    ImuState out = state;

    if (current.timestamp_ns <= previous.timestamp_ns) {
        return out;
    }

    const double dt =
        static_cast<double>(
            current.timestamp_ns -
            previous.timestamp_ns
        ) * 1e-9;

    const Vec3 gyro =
        0.5 *
        (
            previous.angular_velocity_rps +
            current.angular_velocity_rps
        ) -
        state.gyro_bias;

    const Vec3 accel =
        0.5 *
        (
            previous.acceleration_mps2 +
            current.acceleration_mps2
        ) -
        state.accel_bias;

    /*
     * Acceleration is first projected using the
     * orientation at the beginning of the interval.
     *
     * This is sufficient for the first deterministic
     * propagation implementation. Later we will use
     * midpoint orientation and covariance propagation.
     */
    Mat3 acceleration_rotation=state.pose.rotation;
    if(midpoint) acceleration_rotation*=expSO3(gyro*(0.5*dt));
    const Vec3 acceleration_world=acceleration_rotation*accel+state.gravity;

    out.pose.translation =
        state.pose.translation +
        state.velocity * dt +
        0.5 * acceleration_world * dt * dt;

    out.velocity =
        state.velocity +
        acceleration_world * dt;

    out.pose.rotation =
        state.pose.rotation *
        expSO3(gyro * dt);

    out.timestamp_ns =
        current.timestamp_ns;

    return out;
}

}  // namespace our_lio
