#include "our_lio/common/types.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace our_lio;
using V9 = Eigen::Matrix<double,9,1>;
using M9 = Eigen::Matrix<double,9,9>;
using H9 = Eigen::Matrix<double,1,9>;
using C36 = Eigen::Matrix<double,3,6>;
using A6 = Eigen::Matrix<double,6,6>;
using H3 = Eigen::RowVector3d;
using H6 = Eigen::Matrix<double,1,6>;

namespace {
constexpr int steps=12;
constexpr int trials=20000;
constexpr double noise=.0004;
enum class Policy {joint, schmidt, independent};
const std::array<Policy,3> policies={Policy::joint,Policy::schmidt,Policy::independent};
const char* name(Policy p) {
    switch(p) {
        case Policy::joint: return "joint";
        case Policy::schmidt: return "schmidt";
        default: return "independent";
    }
}
void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
void psd(const M9& p) {
    require(p.allFinite() && p.isApprox(p.transpose(),1e-10),"Covariance symmetry");
    Eigen::SelfAdjointEigenSolver<M9> es(p);
    require(es.info()==Eigen::Success && es.eigenvalues().minCoeff()>-1e-11,"Covariance PSD");
}
M9 symmetric(const M9& p) { return .5*(p+p.transpose()); }
M9 joseph(const M9& p,const H9& h,const V9& k) {
    const M9 a=M9::Identity()-k*h;
    return symmetric(a*p*a.transpose()+noise*k*k.transpose());
}
M9 predict(const M9& p,const Mat3& f,const Mat3& q) {
    M9 out=p;
    out.topLeftCorner<3,3>()=f*p.topLeftCorner<3,3>()*f.transpose()+q;
    out.topRightCorner<3,6>()=f*p.topRightCorner<3,6>();
    out.bottomLeftCorner<6,3>()=out.topRightCorner<3,6>().transpose();
    return out;
}
struct Update {M9 p; V9 k; double s;};
Update blockSchmidt(const M9& p,const H9& h) {
    const Mat3 x=p.topLeftCorner<3,3>();
    const C36 c=p.topRightCorner<3,6>();
    const A6 a=p.bottomRightCorner<6,6>();
    const H3 hx=h.head<3>();
    const H6 ha=h.tail<6>();
    const Vec3 u=x*hx.transpose()+c*ha.transpose();
    const H6 v=hx*c+ha*a;
    const double s=(hx*u)(0)+(v*ha.transpose())(0)+noise;
    require(s>0. && std::isfinite(s),"Innovation variance");
    const Vec3 k=u/s;
    M9 out=p;
    out.topLeftCorner<3,3>()=x-k*u.transpose();
    out.topRightCorner<3,6>()=c-k*v;
    out.bottomLeftCorner<6,3>()=out.topRightCorner<3,6>().transpose();
    V9 gain=V9::Zero();
    gain.head<3>()=k;
    return {symmetric(out),gain,s};
}
Update correction(const M9& p,const H9& h,Policy policy) {
    if(policy==Policy::schmidt) {
        auto b=blockSchmidt(p,h);
        require(b.p.isApprox(joseph(p,h,b.k),1e-10),"Block/dense Schmidt mismatch");
        require(b.p.bottomRightCorner<6,6>().isApprox(p.bottomRightCorner<6,6>(),1e-12),
                "Frozen anchor covariance changed");
        return b;
    }
    const double s=(h*p*h.transpose())(0,0)+noise;
    require(s>0. && std::isfinite(s),"Innovation variance");
    V9 k=p*h.transpose()/s;
    if(policy==Policy::independent) k.tail<6>().setZero();
    M9 out=joseph(p,h,k);
    if(policy==Policy::independent) {
        out.topRightCorner<3,6>().setZero();
        out.bottomLeftCorner<6,3>().setZero();
    }
    return {out,k,s};
}
H9 measurement(int i) {
    const std::array<Vec3,6> normals={Vec3::UnitX(),Vec3::UnitY(),Vec3::UnitZ(),
        Vec3(1.,2.,3.).normalized(),Vec3(-2.,1.,.4).normalized(),Vec3(.2,-1.,2.).normalized()};
    H9 h=H9::Zero();
    h.head<3>()=normals[i%6].transpose();
    h.segment<3>(3+3*(i%2))=-h.head<3>();
    return h;
}
struct Record { H9 h; V9 k; M9 declared; M9 actual; double s; double true_s; };
std::vector<Record> schedule(const M9& prior,const Mat3& q,Policy policy) {
    M9 a=prior, d=prior;
    if(policy==Policy::independent) {
        d.topRightCorner<3,6>().setZero();
        d.bottomLeftCorner<6,3>().setZero();
    }
    std::vector<Record> records;
    for(int i=0;i<steps;++i) {
        a=predict(a,Mat3::Identity(),q);
        d=predict(d,Mat3::Identity(),q);
        const H9 h=measurement(i);
        const double true_s=(h*a*h.transpose())(0,0)+noise;
        auto u=correction(d,h,policy);
        a=joseph(a,h,u.k);
        d=u.p;
        psd(a);psd(d);
        if(policy!=Policy::independent) {
            require(a.isApprox(d,1e-10),"Exact covariance transport mismatch");
            require(std::abs(true_s-u.s)<1e-12,"Exact innovation mismatch");
        }
        records.push_back({h,u.k,d,a,u.s,true_s});
    }
    return records;
}
void gaugeControl() {
    Eigen::Matrix<double,9,3> g;
    g << Mat3::Identity(),Mat3::Identity(),Mat3::Identity();
    const M9 p=.01*g*g.transpose();
    for(Policy policy:{Policy::joint,Policy::schmidt}) {
        for(const auto& r:schedule(p,Mat3::Zero(),policy)) {
            require(r.k.norm()<1e-12,"Gauge gain must be zero");
            require(r.declared.isApprox(p,1e-12),"Gauge covariance lost");
        }
    }
    const auto bad=schedule(p,Mat3::Zero(),Policy::independent).back();
    const Mat3 d=bad.declared.topLeftCorner<3,3>();
    const double nees=d.ldlt().solve(bad.actual.topLeftCorner<3,3>()).trace();
    require(nees>6.,"Missing shared translation counterexample");
    std::cout<<"gauge,independent,expected_pose_nees,"<<nees<<'\n';
}
void predictionControl(const M9& p) {
    Mat3 f;
    f << 1.,.1,0.,0.,.9,.05,0.,0.,1.02;
    const Mat3 q=.0001*Mat3::Identity();
    M9 ff=M9::Identity(), qq=M9::Zero();
    ff.topLeftCorner<3,3>()=f;
    qq.topLeftCorner<3,3>()=q;
    require(predict(p,f,q).isApprox(ff*p*ff.transpose()+qq,1e-12),
            "Cross-covariance prediction");
}
struct Totals {double nis=0.,nees=0.; Mat3 pose=Mat3::Zero();};
void experiment(unsigned long long seed) {
    // All three positions share a random translation; each also has independent error.
    M9 root=M9::Zero();
    // Independent standard normals; the common latent translation is represented
    // by the first three columns, with extra independent anchor deviations.
    root.topLeftCorner<3,3>()=.10*Mat3::Identity();
    root.block<3,3>(3,0)=.10*Mat3::Identity();
    root.block<3,3>(6,0)=.10*Mat3::Identity();
    root.block<3,3>(3,3)=.03*Mat3::Identity();
    root.block<3,3>(6,6)=.05*Mat3::Identity();
    const M9 prior=root*root.transpose();
    const Mat3 q=.0001*Mat3::Identity();
    predictionControl(prior);
    std::array<std::vector<Record>,3> schedules;
    std::array<Mat3,3> precisions;
    std::array<Totals,3> totals;
    for(int k=0;k<3;++k) {
        schedules[k]=schedule(prior,q,policies[k]);
        const Mat3 p=schedules[k].back().declared.topLeftCorner<3,3>();
        Eigen::LDLT<Mat3> ldlt(p);
        require(ldlt.info()==Eigen::Success && ldlt.isPositive(),"Pose covariance");
        precisions[k]=ldlt.solve(Mat3::Identity());
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    for(int trial=0;trial<trials;++trial) {
        V9 z;
        for(int i=0;i<9;++i) z(i)=normal(rng);
        const V9 initial=root*z;
        std::array<V9,3> errors={initial,initial,initial};
        for(int i=0;i<steps;++i) {
            Vec3 w;
            for(int j=0;j<3;++j) w(j)=.01*normal(rng);
            const double v=std::sqrt(noise)*normal(rng);
            for(int k=0;k<3;++k) {
                auto& e=errors[k];
                const auto& r=schedules[k][i];
                e.head<3>()+=w;
                const double residual=(r.h*e)(0)+v;
                e-=r.k*residual;
                if(i==steps-1) totals[k].nis+=residual*residual/r.s;
            }
        }
        for(int k=0;k<3;++k) {
            const Vec3 e=errors[k].head<3>();
            totals[k].nees+=e.dot(precisions[k]*e);
            totals[k].pose.noalias()+=e*e.transpose();
        }
    }
    for(int k=0;k<3;++k) {
        const auto& r=schedules[k].back();
        const Mat3 d=r.declared.topLeftCorner<3,3>(), a=r.actual.topLeftCorner<3,3>();
        const double enees=(precisions[k]*a).trace(), enis=r.true_s/r.s;
        const double mnees=totals[k].nees/trials, mnis=totals[k].nis/trials;
        require(std::abs(mnees/enees-1.)<.06 && std::abs(mnis/enis-1.)<.06,
                "Monte Carlo consistency");
        require((totals[k].pose/trials-a).norm()/a.norm()<.06,"Monte Carlo pose second moment");
        if(k<2) require(std::abs(enees-3.)<1e-10 && std::abs(enis-1.)<1e-10,
                        "Exact NIS/NEES");
        std::cout<<name(policies[k])<<','<<trials<<','<<enees<<','<<mnees<<','
                 <<enis<<','<<mnis<<','<<std::sqrt(d.trace()/3.)<<','
                 <<std::sqrt(a.trace()/3.)<<','<<r.declared.topRightCorner<3,6>().norm()<<'\n';
    }
}
}
int main(int argc,char** argv) try {
    require(argc<=2,"Usage: anchor_cross_covariance_test [seed]");
    const auto seed=argc==2?std::stoull(argv[1]):61901ULL;
    std::cout<<std::setprecision(12)<<"seed,"<<seed<<'\n';
    gaugeControl();
    std::cout<<"policy,trials,expected_nees,mc_nees,expected_nis,mc_nis,declared_sigma_m,true_sigma_m,cross_norm\n";
    experiment(seed);
    std::cout<<"PASS D3 block Schmidt, dense reference, gauge, prediction, PSD and Monte Carlo\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
