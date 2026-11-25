#include "our_lio/estimation/error_state_filter.hpp"
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <stdexcept>

using namespace our_lio;
void verify(bool ok,const char* reason) { if(!ok) throw std::runtime_error(reason); }

int main() try {
    ImuState state;
    state.gravity.setZero();
    ImuSample a,b;
    a.angular_velocity_rps=b.angular_velocity_rps=Vec3(0,0,2);
    a.acceleration_mps2=b.acceleration_mps2=Vec3(3,0,0);
    b.timestamp_ns=100000000;
    const double t=0.1,w=2;
    const Vec3 truth(3*std::sin(w*t)/w,3*(1-std::cos(w*t))/w,0);
    const auto old=ImuPropagator::propagate(state,a,b,false);
    const auto midpoint=ImuPropagator::propagate(state,a,b,true);
    const double old_error=(old.velocity-truth).norm(), midpoint_error=(midpoint.velocity-truth).norm();
    verify(midpoint_error<old_error/20,"midpoint accuracy for rotating acceleration");

    const Vec3 omega(.6,-.2,2.1),acc(1.2,.4,9);
    const Mat3 R=Eigen::AngleAxisd(.6,Vec3(1,-2,3).normalized()).toRotationMatrix();
    const Mat15 F=imuErrorDynamics(omega,acc,R);
    Mat15 J=Mat15::Zero();
    const auto cross=[](const Vec3& x) {
        Mat3 s;
        s<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;
        return s;
    };
    const auto dynamics=[&](const Vec15& e) {
        const Vec3 theta=e.head<3>();
        const auto d=Eigen::AngleAxisd(theta.norm(),
            theta.norm()?theta.normalized():Vec3(Vec3::UnitX())).toRotationMatrix();
        Mat3 right=d*cross(omega-e.segment<3>(9))-cross(omega)*d;
        Vec15 y=Vec15::Zero();
        y.head<3>()=Vec3((right(2,1)-right(1,2))*.5,(right(0,2)-right(2,0))*.5,
                        (right(1,0)-right(0,1))*.5);
        y.segment<3>(3)=e.segment<3>(6);
        y.segment<3>(6)=R*(d*(acc-e.tail<3>())-acc);
        return y;
    };
    for(int i=0;i<15;++i) {
        const Vec15 e=Vec15::Unit(i)*1e-6;
        J.col(i)=(dynamics(e)-dynamics(-e))/(2e-6);
    }
    const auto fd_error=(F-J).norm();
    verify(fd_error<1e-8,"continuous right-error F finite differences");

    Mat15 Q=Mat15::Zero();
    Q(6,6)=2;
    const auto scalar=discretizeImuNoise(imuErrorDynamics(Vec3::Zero(),Vec3::Zero(),
                                                         Mat3::Identity()),Q,t,ImuDiscretization::van_loan);
    verify(std::abs(scalar.covariance(3,3)-2*t*t*t/3)<1e-15 &&
           std::abs(scalar.covariance(3,6)-t*t)<1e-15 &&
           std::abs(scalar.covariance(6,6)-2*t)<1e-15,"Van Loan p/v covariance");
    Q.diagonal().setConstant(0.001);
    const auto ref=discretizeImuNoise(F,Q,0.005,ImuDiscretization::van_loan);
    const auto fast=discretizeImuNoise(F,Q,0.005,ImuDiscretization::simpson);
    const auto legacy=discretizeImuNoise(F,Q,0.005,ImuDiscretization::legacy);
    const double fast_error=(fast.covariance-ref.covariance).norm();
    const double legacy_error=(legacy.covariance-ref.covariance).norm();
    verify(fast_error<legacy_error/20,"Simpson noise approximation");
    verify(Eigen::SelfAdjointEigenSolver<Mat15>(fast.covariance).eigenvalues().minCoeff()>=0,"Simpson PSD");
    std::cout<<"PASS midpoint velocity "<<old_error<<" -> "<<midpoint_error
             <<"; F FD norm "<<fd_error<<"; Q approx "<<legacy_error<<" -> "<<fast_error<<'\n';
    return 0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
