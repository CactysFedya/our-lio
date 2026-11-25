#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace our_lio;
void check(bool b,const char* why) { if (!b) throw std::runtime_error(why); }

int main() try {
    ImuState state;
    state.timestamp_ns=1;
    Mat15 prior=Mat15::Identity()*2;
    Mat15 info=Mat15::Zero();
    info(3,3)=4.5;
    Vec15 g=Vec15::Zero();
    g(3)=-3;
    ErrorStateFilter f(state,prior);
    check(f.correctChecked(info,g)==CorrectionStatus::accepted,"known scalar MAP rejected");
    check(std::abs(f.state().pose.translation.x()-0.6)<1e-14,"MAP delta");
    check(std::abs(f.covariance()(3,3)-0.2)<1e-14,"MAP covariance");
    check(f.covariance()(4,4)==2,"unobserved marginal");
    const auto saved=f.covariance();
    g(3)=std::numeric_limits<double>::quiet_NaN();
    check(f.correctChecked(info,g)==CorrectionStatus::invalid_measurement,"NaN gradient");
    check(f.covariance()==saved && f.state().timestamp_ns==1,"transactional rejection");
    g.setZero();
    info(3,3)=-0.01;
    check(f.correctChecked(info,g)==CorrectionStatus::invalid_measurement,"negative information");
    info.setZero();
    info(6,7)=1;
    check(f.correctChecked(info,g)==CorrectionStatus::invalid_measurement,"asymmetric information");
    info.setZero();
    prior(0,0)=-1;
    ErrorStateFilter indefinite(state,prior);
    check(indefinite.correctChecked(info,g)==CorrectionStatus::invalid_prior,"indefinite covariance");
    prior.setIdentity();
    prior(0,1)=prior(1,0)=1-1e-14;
    ErrorStateFilter ill(state,prior);
    check(ill.correctChecked(info,g)==CorrectionStatus::ill_conditioned,"conditioning threshold");
    TightlyCoupledLioOptions options;
    options.checked_correction=true;
    options.min_correspondences=2;
    TightlyCoupledLioOdometry odometry(options);
    const PointCloud cloud{{Vec3(1,0,0),1}};
    odometry.initialize(cloud,state);
    ImuSample a,b;
    a.timestamp_ns=1;
    b.timestamp_ns=10000001;
    a.acceleration_mps2=b.acceleration_mps2=Vec3(0,0,9.80665);
    const auto r=odometry.process({{Vec3(1,0,0),b.timestamp_ns}},{a,b},b.timestamp_ns);
    check(!r.success && r.prediction_committed &&
          r.correction_status==CorrectionStatus::insufficient_correspondences,
          "valid prediction not retained on correction rejection");
    check(odometry.state().timestamp_ns==b.timestamp_ns && odometry.map().voxelCount()==1,
          "state clock or map changed incorrectly");
    const auto invalid=odometry.process({{Vec3(1,0,0),b.timestamp_ns}},{a,b},b.timestamp_ns);
    check(invalid.correction_status==CorrectionStatus::invalid_prediction &&
          !invalid.prediction_committed && odometry.state().timestamp_ns==b.timestamp_ns,
          "bad window mutated predicted state");
    std::cout<<"PASS checked MAP, transactional failure and propagation-only fallback\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
