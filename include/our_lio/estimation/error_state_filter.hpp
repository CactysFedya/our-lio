#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/imu/imu_propagator.hpp"

#include <Eigen/Core>

namespace our_lio {

using Vec15 =
    Eigen::Matrix<double, 15, 1>;

using Mat15 =
    Eigen::Matrix<double, 15, 15>;

using Mat6x15 =
    Eigen::Matrix<double, 6, 15>;

using Mat15x6 =
    Eigen::Matrix<double, 15, 6>;

struct EskfNoise {
    double gyro_noise_density = 0.002;
    double accel_noise_density = 0.05;

    double gyro_bias_random_walk = 1e-4;
    double accel_bias_random_walk = 1e-3;
};

class ErrorStateFilter {
public:
    explicit ErrorStateFilter(
        const ImuState& initial_state = {},
        const Mat15& initial_covariance =
            Mat15::Identity() * 1e-3,
        EskfNoise noise = {}
    );

    void predict(
        const ImuSample& previous,
        const ImuSample& current
    );

    void correctPose(
        const Pose& measured_pose,
        const Mat6& measurement_covariance
    );

    void correctLinearizedLeastSquares(
        const Mat15& normal_matrix,
        const Vec15& gradient
    );

    [[nodiscard]]
    const ImuState& state() const noexcept;

    [[nodiscard]]
    const Mat15& covariance() const noexcept;

private:
    ImuState state_;

    Mat15 covariance_;

    EskfNoise noise_;
};

}  // namespace our_lio
