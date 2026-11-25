#include "our_lio/estimation/error_state_filter.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>

namespace our_lio {

namespace {

Mat3 skew(const Vec3& v) {
    Mat3 result;

    result <<
        0.0,   -v.z(),  v.y(),
        v.z(),  0.0,   -v.x(),
       -v.y(),  v.x(),  0.0;

    return result;
}

Mat3 expSO3(const Vec3& omega) {
    const double angle =
        omega.norm();

    if (angle < 1e-12) {
        return
            Mat3::Identity() +
            skew(omega);
    }

    return Eigen::AngleAxisd(
        angle,
        omega / angle
    ).toRotationMatrix();
}

Vec3 logSO3(const Mat3& rotation) {
    Eigen::AngleAxisd aa(
        rotation
    );

    const double angle =
        aa.angle();

    if (
        !std::isfinite(angle) ||
        angle < 1e-12
    ) {
        return Vec3::Zero();
    }

    return
        aa.axis() *
        angle;
}

constexpr double symmetry_tolerance = 1e-12;
constexpr double min_rcond = 1e-12;
constexpr double solve_tolerance = 1e-10;

bool symmetricFinite(const Mat15& a) {
    if (!a.allFinite()) return false;
    return (a-a.transpose()).cwiseAbs().maxCoeff() <=
           symmetry_tolerance * std::max(a.cwiseAbs().maxCoeff(), 1e-30);
}

bool validState(const ImuState& s) {
    const auto& R=s.pose.rotation;
    return R.allFinite() && s.pose.translation.allFinite() && s.velocity.allFinite() &&
           s.gyro_bias.allFinite() && s.accel_bias.allFinite() && s.gravity.allFinite() &&
           (R.transpose()*R-Mat3::Identity()).norm()<1e-8 && std::abs(R.determinant()-1)<1e-8;
}

class CheckedFactor {
public:
    CorrectionStatus compute(const Mat15& a, CorrectionStatus invalid) {
        if (!symmetricFinite(a) || (a.diagonal().array()<=0).any()) return invalid;
        scale_=a.diagonal().array().sqrt().inverse().matrix();
        if (!scale_.allFinite()) return invalid;
        matrix_=scale_.asDiagonal()*(0.5*(a+a.transpose()))*scale_.asDiagonal();
        if (!matrix_.allFinite()) return invalid;
        factor_.compute(matrix_);
        if (factor_.info()!=Eigen::Success || !factor_.vectorD().allFinite() ||
            (factor_.vectorD().array()<=0).any()) return invalid;
        const double rcond=factor_.rcond();
        if (!std::isfinite(rcond) || rcond<min_rcond) return CorrectionStatus::ill_conditioned;
        return CorrectionStatus::accepted;
    }

    // Решаем D A D y = D b; x = D y. Невязка проверяется в той же системе масштаба.
    bool inverse(Mat15& inverse) const {
        const Mat15 identity=Mat15::Identity();
        const Mat15 y=factor_.solve(identity);
        if (!good(y,identity)) return false;
        inverse=scale_.asDiagonal()*y*scale_.asDiagonal();
        inverse=(0.5*(inverse+inverse.transpose())).eval();
        return inverse.allFinite();
    }

    bool step(const Vec15& b, Vec15& x) const {
        const Vec15 rhs=scale_.asDiagonal()*b;
        const Vec15 y=factor_.solve(rhs);
        if (!good(y,rhs)) return false;
        x=scale_.asDiagonal()*y;
        return x.allFinite();
    }

private:
    template<class M>
    bool good(const M& y,const M& rhs) const {
        if (!y.allFinite() || !rhs.allFinite()) return false;
        const double error=(matrix_*y-rhs).norm();
        const double scale=matrix_.norm()*y.norm()+rhs.norm();
        return std::isfinite(error) && std::isfinite(scale) &&
               error <= solve_tolerance*std::max(scale,1e-30);
    }

    Vec15 scale_;
    Mat15 matrix_;
    Eigen::LDLT<Mat15> factor_;
};

bool validNormalMatrix(const Mat15& a) {
    if (!symmetricFinite(a)) return false;
    const double scale=a.cwiseAbs().maxCoeff();
    if (scale==0) return true;
    Eigen::SelfAdjointEigenSolver<Mat15> eigen((a/scale).eval(), Eigen::EigenvaluesOnly);
    return eigen.info()==Eigen::Success && eigen.eigenvalues().allFinite() &&
           eigen.eigenvalues().minCoeff()>=-symmetry_tolerance;
}

ImuState injected(const ImuState& state, const Vec15& delta) {
    auto candidate=state;
    candidate.pose.rotation=state.pose.rotation*expSO3(delta.head<3>());
    candidate.pose.translation+=delta.segment<3>(3);
    candidate.velocity+=delta.segment<3>(6);
    candidate.gyro_bias+=delta.segment<3>(9);
    candidate.accel_bias+=delta.segment<3>(12);
    return candidate;
}

}  // namespace

Mat3 rightErrorResetJacobian(const Vec3& delta) {
    const double squared=delta.squaredNorm();
    const auto cross=skew(delta);
    double a,b;
    if (squared<1e-6) {
        a=0.5-squared/24+squared*squared/720;
        b=1.0/6-squared/120+squared*squared/5040;
    } else {
        const double angle=std::sqrt(squared);
        a=(1-std::cos(angle))/squared;
        b=(angle-std::sin(angle))/(squared*angle);
    }
    return Mat3::Identity()-a*cross+b*cross*cross;
}

namespace {
Mat15 resetCovariance(const Mat15& p,const Vec3& delta) {
    Mat15 G=Mat15::Identity();
    G.block<3,3>(0,0)=rightErrorResetJacobian(delta);
    const Mat15 updated=G*p*G.transpose();
    return 0.5*(updated+updated.transpose());
}
}  // namespace

ErrorStateFilter::ErrorStateFilter(
    const ImuState& initial_state,
    const Mat15& initial_covariance,
    EskfNoise noise,
    ImuModelOptions imu_model
)
    : state_(initial_state),
      covariance_(initial_covariance),
      noise_(noise), imu_model_(imu_model) {}

void ErrorStateFilter::predict(
    const ImuSample& previous,
    const ImuSample& current
) {
    if (
        current.timestamp_ns <=
        previous.timestamp_ns
    ) {
        return;
    }

    const double dt =
        static_cast<double>(
            current.timestamp_ns -
            previous.timestamp_ns
        ) *
        1e-9;

    /*
     * State used for linearization before nominal
     * propagation.
     */
    const ImuState linearization_state =
        state_;

    const Vec3 omega =
        0.5 *
        (
            previous.angular_velocity_rps +
            current.angular_velocity_rps
        ) -
        linearization_state.gyro_bias;

    const Vec3 acceleration =
        0.5 *
        (
            previous.acceleration_mps2 +
            current.acceleration_mps2
        ) -
        linearization_state.accel_bias;

    Mat3 rotation=linearization_state.pose.rotation;
    if(imu_model_.midpoint) rotation*=expSO3(omega*(0.5*dt));

    /*
     * Nominal-state propagation.
     */
    state_ =
        ImuPropagator::propagate(
            state_,
            previous,
            current,
            imu_model_.midpoint
        );

    /*
     * Continuous error-state dynamics:
     *
     * dtheta_dot =
     *   -[omega]x dtheta - dbg
     *
     * dp_dot = dv
     *
     * dv_dot =
     *   -R[a]x dtheta - R dba
     */
    const Mat15 F=imuErrorDynamics(omega,acceleration,rotation);

    /*
     * Noise covariance.
     *
     * Error-state order:
     * theta, position, velocity, bg, ba.
     */
    Mat15 Q =
        Mat15::Zero();

    const double gyro_var =
        noise_.gyro_noise_density *
        noise_.gyro_noise_density;

    const double accel_var =
        noise_.accel_noise_density *
        noise_.accel_noise_density;

    const double gyro_bias_var =
        noise_.gyro_bias_random_walk *
        noise_.gyro_bias_random_walk;

    const double accel_bias_var =
        noise_.accel_bias_random_walk *
        noise_.accel_bias_random_walk;

    Q.block<3, 3>(0, 0) =
        Mat3::Identity() *
        gyro_var *
        dt;

    Q.block<3, 3>(6, 6) =
        rotation *
        (
            Mat3::Identity() *
            accel_var
        ) *
        rotation.transpose() *
        dt;

    Q.block<3, 3>(9, 9) =
        Mat3::Identity() *
        gyro_bias_var *
        dt;

    Q.block<3, 3>(12, 12) =
        Mat3::Identity() *
        accel_bias_var *
        dt;

    if(imu_model_.discretization != ImuDiscretization::legacy) {
        const DiscreteImuNoise discrete=discretizeImuNoise(F,Q/dt,dt,imu_model_.discretization);
        covariance_=(discrete.transition*covariance_*discrete.transition.transpose()+
                     discrete.covariance).eval();
        covariance_=(0.5*(covariance_+covariance_.transpose())).eval();
        return;
    }

    const Mat15 Phi=Mat15::Identity()+F*dt;
    covariance_ =
        Phi *
        covariance_ *
        Phi.transpose() +
        Q;

    covariance_ =
        0.5 *
        (
            covariance_ +
            covariance_.transpose()
        );
}

void ErrorStateFilter::correctPose(
    const Pose& measured_pose,
    const Mat6& measurement_covariance
) {
    /*
     * Pose innovation.
     *
     * Rotation error uses right perturbation:
     *
     * R_measured ≈
     * R_nominal Exp(dtheta)
     */
    Eigen::Matrix<double, 6, 1>
        innovation;

    innovation.head<3>() =
        logSO3(
            state_.pose.rotation.transpose() *
            measured_pose.rotation
        );

    innovation.tail<3>() =
        measured_pose.translation -
        state_.pose.translation;

    Mat6x15 H =
        Mat6x15::Zero();

    H.block<3, 3>(0, 0) =
        Mat3::Identity();

    H.block<3, 3>(3, 3) =
        Mat3::Identity();

    const Mat6 S =
        H *
        covariance_ *
        H.transpose() +
        measurement_covariance;

    const Mat15x6 K =
        covariance_ *
        H.transpose() *
        S.ldlt().solve(
            Mat6::Identity()
        );

    const Vec15 delta =
        K *
        innovation;

    /*
     * Inject error-state correction into nominal
     * state.
     */
    state_.pose.rotation =
        state_.pose.rotation *
        expSO3(
            delta.segment<3>(0)
        );

    state_.pose.translation +=
        delta.segment<3>(3);

    state_.velocity +=
        delta.segment<3>(6);

    state_.gyro_bias +=
        delta.segment<3>(9);

    state_.accel_bias +=
        delta.segment<3>(12);

    /*
     * Joseph covariance update.
     */
    const Mat15 I =
        Mat15::Identity();

    const Mat15 KH =
        K * H;

    covariance_ =
        (I - KH) *
        covariance_ *
        (I - KH).transpose() +
        K *
        measurement_covariance *
        K.transpose();

    covariance_ =
        0.5 *
        (
            covariance_ +
            covariance_.transpose()
        );
}


void ErrorStateFilter::correctLinearizedLeastSquares(
    const Mat15& normal_matrix,
    const Vec15& gradient
) {
    /*
     * Prior:
     *
     *   dx ~ N(0, P)
     *
     * LiDAR linearized least-squares term:
     *
     *   1/2 dx^T A dx + g^T dx
     *
     * Posterior information:
     *
     *   Lambda = P^-1 + A
     */

    const Mat15 identity =
        Mat15::Identity();

    const Mat15 prior_information =
        covariance_.ldlt().solve(
            identity
        );

    const Mat15 posterior_information =
        prior_information +
        normal_matrix;

    Mat15 posterior_covariance =
        posterior_information.ldlt().solve(
            identity
        );

    posterior_covariance =
        0.5 *
        (
            posterior_covariance +
            posterior_covariance.transpose()
        );

    const Vec15 delta =
        -posterior_covariance *
        gradient;

    /*
     * Inject right-error state into nominal state.
     *
     * Error state:
     *
     * [dtheta, dp, dv, dbg, dba]
     */

    state_.pose.rotation =
        state_.pose.rotation *
        expSO3(
            delta.segment<3>(0)
        );

    state_.pose.translation +=
        delta.segment<3>(3);

    state_.velocity +=
        delta.segment<3>(6);

    state_.gyro_bias +=
        delta.segment<3>(9);

    state_.accel_bias +=
        delta.segment<3>(12);

    covariance_ =
        posterior_covariance;
}

bool ErrorStateFilter::validPrediction() const {
    CheckedFactor prior;
    return validState(state_) &&
           prior.compute(covariance_,CorrectionStatus::invalid_prior)==CorrectionStatus::accepted;
}

CorrectionStatus ErrorStateFilter::correctChecked(const Mat15& normal_matrix, const Vec15& gradient,
                                                   bool reset_covariance) {
    if (!validState(state_)) return CorrectionStatus::invalid_prediction;
    if (!gradient.allFinite() || !validNormalMatrix(normal_matrix))
        return CorrectionStatus::invalid_measurement;
    CheckedFactor prior;
    auto status=prior.compute(covariance_,CorrectionStatus::invalid_prior);
    if (status!=CorrectionStatus::accepted) return status;
    Mat15 information;
    if (!prior.inverse(information)) return CorrectionStatus::inaccurate_solve;
    Mat15 posterior;
    Vec15 delta;
    CheckedFactor factor;
    status=factor.compute(information+normal_matrix,CorrectionStatus::invalid_posterior);
    if (status!=CorrectionStatus::accepted) return status;
    if (!factor.step(-gradient,delta) || !factor.inverse(posterior))
        return CorrectionStatus::inaccurate_solve;
    if (reset_covariance) posterior=resetCovariance(posterior,delta.head<3>());
    CheckedFactor posterior_check;
    status=posterior_check.compute(posterior,CorrectionStatus::invalid_posterior);
    if (status!=CorrectionStatus::accepted) return status;
    const auto candidate=injected(state_,delta);
    if (!validState(candidate)) return CorrectionStatus::invalid_candidate;
    state_=candidate;
    covariance_=posterior;
    return CorrectionStatus::accepted;
}

CorrectionStatus ErrorStateFilter::correctIterated(
    const std::function<IteratedModel(const Pose&)>& build, IteratedOptions options,
    std::size_t minimum_pairs, IteratedReport& report
) {
    report = {};
    if (!validState(state_)) return CorrectionStatus::invalid_prediction;
    if (options.max_iterations == 0 || options.max_iterations > 20)
        return CorrectionStatus::invalid_measurement;
    CheckedFactor prior;
    auto status = prior.compute(covariance_, CorrectionStatus::invalid_prior);
    if (status != CorrectionStatus::accepted) return status;
    Mat15 information;
    if (!prior.inverse(information)) return CorrectionStatus::inaccurate_solve;

    auto model = build(state_.pose);
    if (model.indices.size() < minimum_pairs) return CorrectionStatus::insufficient_correspondences;
    const auto valid = [](const IteratedSystem& m) {
        return std::isfinite(m.cost) && m.cost >= 0. && m.gradient.allFinite()
            && validNormalMatrix(m.information);
    };
    const auto total = [&](const IteratedSystem& m, const Vec15& x) {
        return m.cost + .5 * x.dot(information * x);
    };
    auto candidate = state_;
    auto current = model.evaluate(candidate.pose);
    if (!valid(current)) return CorrectionStatus::invalid_measurement;
    report.cost_initial = current.cost;
    Vec15 x = Vec15::Zero();
    Mat15 chart = Mat15::Identity();
    CheckedFactor solver;
    for (unsigned iteration = 0; iteration < options.max_iterations; ++iteration) {
        chart.topLeftCorner<3, 3>() = rightErrorResetJacobian(x.head<3>());
        const Mat15 h = information + chart.transpose() * current.information * chart;
        status = solver.compute(h, CorrectionStatus::invalid_posterior);
        if (status != CorrectionStatus::accepted) return status;
        Vec15 step;
        if (!solver.step(-(information*x + chart.transpose()*current.gradient), step))
            return CorrectionStatus::inaccurate_solve;

        const double before = total(current, x);
        if (step.norm() < 1e-8) break;
        bool accepted = false;
        for (double scale = 1.; scale >= 1./128.; scale *= .5) {
            const Vec15 trial = x + scale*step;
            if (trial.head<3>().norm() >= 3.141592653589793) continue;
            const auto state = injected(state_, trial);
            if (!validState(state)) continue;
            auto next = model.evaluate(state.pose);
            if (valid(next) && total(next, trial) <= before) {
                x = trial;
                candidate = state;
                current = std::move(next);
                ++report.steps;
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            if (report.steps == 0) return CorrectionStatus::invalid_candidate;
            break;
        }
        if (before - total(current, x) <= 1e-10 * std::max(1., before)) break;
        if (options.rematch && iteration+1 < options.max_iterations) {
            auto refreshed = build(candidate.pose);
            std::size_t overlap = 0;
            auto a = model.indices.begin(), b = refreshed.indices.begin();
            while (a != model.indices.end() && b != refreshed.indices.end()) {
                if (*a == *b) { ++overlap; ++a; ++b; }
                else if (*a < *b) ++a;
                else ++b;
            }
            if (refreshed.indices.size() >= minimum_pairs && overlap >= .90*model.indices.size()) {
                auto next = refreshed.evaluate(candidate.pose);
                if (valid(next) && next.cost <= current.cost) {
                    model = std::move(refreshed);
                    current = std::move(next);
                    ++report.rematches;
                    continue;
                }
            }
            ++report.rejected_rematches;
        }
    }
    chart.topLeftCorner<3, 3>() = rightErrorResetJacobian(x.head<3>());
    status = solver.compute(information + chart.transpose()*current.information*chart,
                            CorrectionStatus::invalid_posterior);
    if (status != CorrectionStatus::accepted) return status;
    Mat15 posterior;
    if (!solver.inverse(posterior)) return CorrectionStatus::inaccurate_solve;
    posterior = resetCovariance(posterior, x.head<3>());
    CheckedFactor final_check;
    status = final_check.compute(posterior, CorrectionStatus::invalid_posterior);
    if (status != CorrectionStatus::accepted) return status;
    report.cost_final = total(current, x);
    report.correspondences = model.indices.size();
    report.final_system = current;
    if (model.record) model.record(state_.pose);
    state_ = candidate;
    covariance_ = posterior;
    return CorrectionStatus::accepted;
}

CorrectionStatus ErrorStateFilter::correctResetOnly(const Mat15& normal_matrix,
                                                     const Vec15& gradient) {
    // Изолированная абляция B2: тот же MAP solve, что в V1.
    const Mat15 identity=Mat15::Identity();
    const Mat15 prior_information=covariance_.ldlt().solve(identity);
    const Mat15 information=prior_information+normal_matrix;
    const Mat15 raw=information.ldlt().solve(identity);
    const Mat15 posterior=0.5*(raw+raw.transpose());
    const Vec15 delta=-posterior*gradient;
    if (!delta.allFinite()) return CorrectionStatus::invalid_candidate;
    const auto candidate=injected(state_,delta);
    const Mat15 transformed=resetCovariance(posterior,delta.head<3>());
    if (!validState(candidate)) return CorrectionStatus::invalid_candidate;
    CheckedFactor check;
    const auto status=check.compute(transformed,CorrectionStatus::invalid_posterior);
    if (status!=CorrectionStatus::accepted) return status;
    state_=candidate;
    covariance_=transformed;
    return CorrectionStatus::accepted;
}

const ImuState&
ErrorStateFilter::state() const noexcept {
    return state_;
}

const Mat15&
ErrorStateFilter::covariance() const noexcept {
    return covariance_;
}

}  // namespace our_lio
