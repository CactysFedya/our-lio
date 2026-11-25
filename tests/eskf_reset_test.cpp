#include "our_lio/estimation/error_state_filter.hpp"
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace our_lio;
void require(bool b,const char* msg) { if(!b) throw std::runtime_error(msg); }
Mat3 expRotation(const Vec3& a) {
    const double n=a.norm();
    if(n==0) return Mat3::Identity();
    return Eigen::AngleAxisd(n,a/n).toRotationMatrix();
}
Vec3 logRotation(const Mat3& r) {
    const Eigen::AngleAxisd a(r);
    return a.angle()*a.axis();
}
int main() try {
    std::mt19937_64 rng(41);
    std::normal_distribution<double> n;
    double max_error=0;
    for (double scale : {0.,1e-10,1e-4,0.03,0.5,1.,2.,3.,5.}) {
        for(int k=0;k<12;++k) {
            Vec3 d(n(rng),n(rng),n(rng));
            d=d.normalized()*scale;
            Mat3 numeric;
            constexpr double h=1e-6;
            for(int i=0;i<3;++i) {
                Vec3 e=Vec3::Unit(i)*h;
                numeric.col(i)=(logRotation(expRotation(d).transpose()*expRotation(d+e))-
                    logRotation(expRotation(d).transpose()*expRotation(d-e)))/(2*h);
            }
            max_error=std::max(max_error,(numeric-rightErrorResetJacobian(d)).norm());
        }
    }
    require(max_error<1e-8,"reset finite differences");
    Mat15 P=Mat15::Identity()*0.01;
    P(0,6)=P(6,0)=0.002;
    P(1,9)=P(9,1)=-0.003;
    const Mat15 A=Mat15::Identity()*2;
    Vec15 gradient=Vec15::Zero();
    gradient.head<3>() << -15., 10., -35.;
    ErrorStateFilter full({},P), reset({},P), legacy({},P);
    legacy.correctLinearizedLeastSquares(A,gradient);
    require(reset.correctResetOnly(A,gradient)==CorrectionStatus::accepted,"B2 only failed");
    require(full.correctChecked(A,gradient,true)==CorrectionStatus::accepted,"B1+B2 failed");
    const Vec3 d=logRotation(legacy.state().pose.rotation);
    Mat15 G=Mat15::Identity();
    G.block<3,3>(0,0)=rightErrorResetJacobian(d);
    require((reset.covariance()-G*legacy.covariance()*G.transpose()).norm()<1e-13,"cross covariance transport");
    require((full.covariance()-reset.covariance()).norm()<1e-13,"ablation covariance");
    require((reset.state().pose.rotation-legacy.state().pose.rotation).norm()<1e-14,"reset changed update");
    require((reset.covariance()-reset.covariance().transpose()).norm()<1e-15 &&
            Eigen::SelfAdjointEigenSolver<Mat15>(reset.covariance()).eigenvalues().minCoeff()>0,"SPD");

    // Монте-Карло переноса локального Gaussian около конечной инъекции.
    Vec3 injection(0.65,-0.4,0.9);
    const Mat3 rotated=expRotation(injection).transpose();
    const Mat3 root=Vec3(0.0005,0.001,0.002).asDiagonal();
    const Mat3 J=rightErrorResetJacobian(injection);
    const Mat3 expected=J*root*root.transpose()*J.transpose();
    const Mat3 precision=expected.inverse();
    double nees=0;
    constexpr int count=16000;
    for(int k=0;k<count;++k) {
        const Vec3 noise=root*Vec3(n(rng),n(rng),n(rng));
        const Vec3 error=logRotation(rotated*expRotation(injection+noise));
        nees+=error.dot(precision*error);
    }
    nees/=count;
    require(nees>2.94 && nees<3.06,"reset Monte Carlo NEES outside fixed bounds");
    std::cout<<"PASS reset max FD norm="<<max_error<<" mean NEES="<<nees<<" n="<<count<<'\n';
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
