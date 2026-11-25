#include "our_lio/estimation/error_state_filter.hpp"
#include <cmath>
#include <stdexcept>

namespace our_lio {
namespace {
Mat3 cross(const Vec3& a) {
    Mat3 s;
    s<<0,-a.z(),a.y(),a.z(),0,-a.x(),-a.y(),a.x(),0;
    return s;
}

// Нормированный ряд с делением шага и возведением в квадрат; только эталон.
Eigen::MatrixXd expReference(Eigen::MatrixXd a) {
    const double norm=a.cwiseAbs().colwise().sum().maxCoeff();
    if (!std::isfinite(norm) || norm>1e12) throw std::runtime_error("Invalid Van Loan model");
    const int power=norm>0.5?static_cast<int>(std::ceil(std::log2(norm/0.5))):0;
    a/=std::ldexp(1.,power);
    Eigen::MatrixXd term=Eigen::MatrixXd::Identity(a.rows(),a.cols());
    Eigen::MatrixXd result=term;
    for(int k=1;k<=32;++k) {
        term=((term*a)/k).eval();
        result+=term;
        if(term.norm()<1e-16*result.norm()) break;
    }
    for(int k=0;k<power;++k) result=(result*result).eval();
    if(!result.allFinite()) throw std::runtime_error("Van Loan exponential overflow");
    return result;
}
}  // namespace

Mat15 imuErrorDynamics(const Vec3& omega,const Vec3& acceleration,const Mat3& rotation) {
    Mat15 F=Mat15::Zero();
    F.block<3,3>(0,0)=-cross(omega);
    F.block<3,3>(0,9)=-Mat3::Identity();
    F.block<3,3>(3,6)=Mat3::Identity();
    F.block<3,3>(6,0)=-rotation*cross(acceleration);
    F.block<3,3>(6,12)=-rotation;
    return F;
}

DiscreteImuNoise discretizeImuNoise(const Mat15& F,const Mat15& Qc,double dt,ImuDiscretization mode) {
    if(!std::isfinite(dt) || dt<0 || !F.allFinite() || !Qc.allFinite())
        throw std::invalid_argument("Invalid covariance discretization input");
    const Mat15 I=Mat15::Identity();
    const Mat15 M=F*dt;
    if(mode==ImuDiscretization::legacy) return {I+M,Qc*dt};
    if(mode==ImuDiscretization::van_loan) {
        Eigen::MatrixXd block=Eigen::MatrixXd::Zero(30,30);
        block.block<15,15>(0,0)=M;
        block.block<15,15>(0,15)=Qc*dt;
        block.block<15,15>(15,15)=-M.transpose();
        const auto exponential=expReference(std::move(block));
        const Mat15 phi=exponential.block<15,15>(0,0);
        const Mat15 covariance=exponential.block<15,15>(0,15)*phi.transpose();
        return {phi,0.5*(covariance+covariance.transpose())};
    }
    // Simpson на PSD интегранде, exp аппроксимируем вторым порядком.
    const Mat15 square=M*M;
    const Mat15 phi=I+M+0.5*square;
    const Mat15 half=I+0.5*M+0.125*square;
    const Mat15 covariance=(dt/6)*(Qc+4*half*Qc*half.transpose()+phi*Qc*phi.transpose());
    return {phi,0.5*(covariance+covariance.transpose())};
}
}  // namespace our_lio
