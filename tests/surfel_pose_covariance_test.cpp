#include "our_lio/common/types.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace our_lio;
using Mat3x6 = Eigen::Matrix<double, 3, 6>;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
Mat3 skew(const Vec3& v) {
    Mat3 a;
    a << 0., -v.z(), v.y(), v.z(), 0., -v.x(), -v.y(), v.x(), 0.;
    return a;
}
Mat3 expRotation(const Vec3& v) {
    const double a = v.norm();
    if (a == 0.) return Mat3::Identity();
    return Eigen::AngleAxisd(a, v/a).toRotationMatrix();
}
Vec6 transformSurfel(const Pose& pose, const Vec3& center, const Vec3& normal,
                     const Vec6& error) {
    const Mat3 rotation = pose.rotation * expRotation(error.head<3>());
    Vec6 result;
    result.head<3>() = rotation*center + pose.translation + error.tail<3>();
    result.tail<3>() = rotation*normal;
    return result;
}
Mat6 surfelJacobian(const Pose& pose, const Vec3& center, const Vec3& normal) {
    Mat6 j = Mat6::Zero();
    j.topLeftCorner<3,3>() = -pose.rotation*skew(center);
    j.topRightCorner<3,3>().setIdentity();
    j.bottomLeftCorner<3,3>() = -pose.rotation*skew(normal);
    return j;
}
void checkPsd(const Mat6& p) {
    require(p.allFinite() && p.isApprox(p.transpose(), 1e-12), "Covariance symmetry");
    Eigen::SelfAdjointEigenSolver<Mat6> eig(p);
    require(eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() >= -1e-12,
            "Covariance PSD");
}
Mat6 sampleCovariance(const Vec6& sum, const Mat6& second, int count) {
    const Vec6 mean = sum/double(count);
    return (second-double(count)*mean*mean.transpose())/double(count-1);
}
double scaledError(const Mat6& predicted, const Mat6& empirical) {
    Vec6 scale = predicted.diagonal().cwiseSqrt().cwiseInverse();
    return (scale.asDiagonal()*(predicted-empirical)*scale.asDiagonal()).norm();
}
void fixture(int id, std::mt19937_64& rng) {
    Pose pose;
    pose.rotation = expRotation(Vec3(.18, -.35, .61));
    pose.translation = Vec3(4., -3., 1.);
    const Vec3 center = id == 0 ? Vec3(4., -1.3, .7) : Vec3(15., 3., -2.);
    const Vec3 normal = Vec3(.22, -.34, .91).normalized();
    Mat6 root = Mat6::Zero();
    root.diagonal() << .003, .005, .004, .02, .03, .04;
    root(3,0) = .012;
    root(4,1) = -.009;
    root(5,2) = .015;
    const Mat6 p = root*root.transpose();
    const Mat6 j = surfelJacobian(pose, center, normal);
    Mat6 numerical;
    constexpr double h = 1e-6;
    for (int k=0; k<6; ++k) {
        const Vec6 e = Vec6::Unit(k)*h;
        numerical.col(k) = (transformSurfel(pose,center,normal,e)-
                            transformSurfel(pose,center,normal,-e))/(2*h);
    }
    const double fd = (j-numerical).cwiseAbs().maxCoeff();
    require(fd < 2e-8, "Surfel Jacobian finite differences");

    const Mat6 predicted = j*p*j.transpose();
    checkPsd(predicted);
    const Vec3 n = pose.rotation*normal;
    require((predicted.bottomRightCorner<3,3>()*n).norm() < 1e-12,
            "Normal covariance must lie in tangent plane");
    require(predicted.topRightCorner<3,3>().norm() > 1e-8,
            "Center-normal covariance missing");
    Mat6 block_only = p;
    block_only.topRightCorner<3,3>().setZero();
    block_only.bottomLeftCorner<3,3>().setZero();
    const double cross_effect = (predicted-j*block_only*j.transpose()).norm();
    require(cross_effect > 1e-6, "Pose cross-block effect missing");

    const Mat3 q = expRotation(Vec3(-.2,.3,.4));
    Pose reframed;
    reframed.rotation = q*pose.rotation;
    reframed.translation = q*pose.translation+Vec3(10.,-5.,7.);
    Mat6 state_frame = Mat6::Identity(), surfel_frame = Mat6::Zero();
    state_frame.bottomRightCorner<3,3>() = q;
    surfel_frame.topLeftCorner<3,3>() = q;
    surfel_frame.bottomRightCorner<3,3>() = q;
    const Mat6 j2 = surfelJacobian(reframed,center,normal);
    const Mat6 transformed = j2*state_frame*p*state_frame.transpose()*j2.transpose();
    require(transformed.isApprox(surfel_frame*predicted*surfel_frame.transpose(), 1e-12),
            "World frame covariance transport");

    constexpr int count=40000;
    std::normal_distribution<double> gaussian;
    Vec6 sum=Vec6::Zero();
    Mat6 second=Mat6::Zero();
    const Vec6 nominal=transformSurfel(pose,center,normal,Vec6::Zero());
    for (int i=0;i<count;++i) {
        Vec6 z;
        for (int k=0;k<6;++k) z(k)=gaussian(rng);
        const Vec6 error=transformSurfel(pose,center,normal,root*z)-nominal;
        sum+=error;
        second.noalias()+=error*error.transpose();
    }
    const Mat6 empirical=sampleCovariance(sum,second,count);
    checkPsd(empirical);
    const double discrepancy=scaledError(predicted,empirical);
    require(discrepancy < .13, "Monte Carlo normalized covariance discrepancy");
    std::cout << "surfel," << id << ',' << count << ',' << fd << ','
              << discrepancy << ',' << std::sqrt(predicted(2,2)) << ','
              << std::sqrt(empirical(2,2)) << ',' << cross_effect << '\n';
}
void sharedFrameNoise(std::mt19937_64& rng) {
    // All points share the same translation error; their independent noise averages out.
    constexpr double shared=.01, sensor=.0004;
    constexpr int trials=40000;
    std::normal_distribution<double> gaussian;
    for (int points : {1,16,256}) {
        const double predicted=shared+sensor/points;
        const double wrong=(shared+sensor)/points;
        double sum=0., second=0.;
        for(int i=0;i<trials;++i) {
            // Exact Gaussian distribution of the mean of independent point noises.
            const double e=std::sqrt(shared)*gaussian(rng)+
                           std::sqrt(sensor/points)*gaussian(rng);
            sum+=e;
            second+=e*e;
        }
        const double empirical=(second-sum*sum/trials)/(trials-1);
        require(std::abs(empirical/predicted-1.)<.04, "Shared-frame noise MC");
        require(predicted>=shared, "Shared pose noise must not average away");
        std::cout<<"shared,"<<points<<','<<trials<<','<<std::sqrt(predicted)<<','
                 <<std::sqrt(empirical)<<','<<std::sqrt(wrong)<<'\n';
    }
}
}
int main(int argc,char** argv) try {
    require(argc<=2, "Usage: surfel_pose_covariance_test [seed]");
    const unsigned long long seed=argc==2?std::stoull(argv[1]):61701;
    std::mt19937_64 rng(seed);
    std::cout<<std::setprecision(12);
    std::cout<<"seed,"<<seed<<'\n';
    std::cout<<"surfel,fixture,trials,fd_max,normalized_cov_error,z_sigma_pred,z_sigma_mc,pose_cross_effect\n";
    fixture(0,rng);
    fixture(1,rng);
    std::cout<<"shared,points,trials,sigma_pred,sigma_mc,sigma_wrong\n";
    sharedFrameNoise(rng);
    std::cout<<"PASS D2 Jacobians, PSD, frame transport and Monte Carlo\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
