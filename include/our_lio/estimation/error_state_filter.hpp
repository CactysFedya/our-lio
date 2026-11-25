#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/imu/imu_propagator.hpp"

#include <Eigen/Core>
#include <functional>
#include <vector>

namespace our_lio {

using Vec15 =
    Eigen::Matrix<double, 15, 1>;

using Mat15 =
    Eigen::Matrix<double, 15, 15>;

using Mat6x15 =
    Eigen::Matrix<double, 6, 15>;

using Mat15x6 =
    Eigen::Matrix<double, 15, 6>;

enum class ImuDiscretization { legacy, simpson, van_loan };

struct ImuModelOptions {
    bool midpoint = false;
    ImuDiscretization discretization = ImuDiscretization::legacy;
};

struct DiscreteImuNoise {
    Mat15 transition;
    Mat15 covariance;
};

[[nodiscard]] Mat15 imuErrorDynamics(const Vec3& omega,const Vec3& acceleration,
                                    const Mat3& rotation);
[[nodiscard]] DiscreteImuNoise discretizeImuNoise(const Mat15& F,const Mat15& Qc,
                                                 double dt,ImuDiscretization mode);

struct EskfNoise {
    double gyro_noise_density = 0.002;
    double accel_noise_density = 0.05;

    double gyro_bias_random_walk = 1e-4;
    double accel_bias_random_walk = 1e-3;
};

// Правая ошибка вращения; положение и скорость аддитивны в мировой системе.
enum class CorrectionStatus {
    accepted, not_attempted, deskew_rejected, insufficient_correspondences,
    invalid_measurement, invalid_prediction,
    invalid_prior, invalid_posterior, ill_conditioned, inaccurate_solve, invalid_candidate
};

// Якобиан log(Exp(-delta) Exp(delta + epsilon)) по epsilon при epsilon=0.
[[nodiscard]] Mat3 rightErrorResetJacobian(const Vec3& delta);

struct IteratedSystem {
    Mat15 information = Mat15::Zero();
    Vec15 gradient = Vec15::Zero();
    double cost = 0.0;
    double residual_abs_sum = 0.;
    double variance_std_sum = 0.;
    double stability_sum = 0.;
};

struct IteratedModel {
    std::vector<std::size_t> indices;
    std::function<IteratedSystem(const Pose&)> evaluate;
    std::function<void(const Pose&)> record;
};

struct IteratedOptions {
    unsigned max_iterations = 0;
    bool rematch = false;
};

struct IteratedReport {
    unsigned steps = 0;
    unsigned rematches = 0;
    unsigned rejected_rematches = 0;
    double cost_initial = 0.0;
    double cost_final = 0.0;
    std::size_t correspondences = 0;
    IteratedSystem final_system;
};

class ErrorStateFilter {
public:
    explicit ErrorStateFilter(
        const ImuState& initial_state = {},
        const Mat15& initial_covariance =
            Mat15::Identity() * 1e-3,
        EskfNoise noise = {},
        ImuModelOptions imu_model = {}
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

    [[nodiscard]] CorrectionStatus correctChecked(
        const Mat15& normal_matrix, const Vec15& gradient, bool reset_covariance = false);
    [[nodiscard]] CorrectionStatus correctResetOnly(
        const Mat15& normal_matrix, const Vec15& gradient);
    [[nodiscard]] bool validPrediction() const;
    [[nodiscard]] CorrectionStatus correctIterated(
        const std::function<IteratedModel(const Pose&)>& build, IteratedOptions options,
        std::size_t minimum_pairs, IteratedReport& report);

    [[nodiscard]]
    const ImuState& state() const noexcept;

    [[nodiscard]]
    const Mat15& covariance() const noexcept;

private:
    ImuState state_;

    Mat15 covariance_;

    EskfNoise noise_;
    ImuModelOptions imu_model_;
};

}  // namespace our_lio
