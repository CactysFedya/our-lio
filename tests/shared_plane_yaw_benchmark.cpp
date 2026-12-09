#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
constexpr int poses=24, states=poses-1;
constexpr double pi=3.14159265358979323846;
constexpr double deg=pi/180.0;
constexpr double odom_sigma=0.35*deg;
constexpr int trials=4000;
struct Track { int start, end; double alpha; };
const std::vector<Track> tracks{{0,12,0.31},{8,20,1.12},{16,24,-0.46}};
struct Model { Mat A, C; };
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct Estimator {
    Mat K,P,information;
    Vec estimate(const Vec& z) const { return K*z; }
};
Estimator estimator(const Mat& A,const Mat& C) {
    const Eigen::LDLT<Mat> noise(C);
    check(noise.info()==Eigen::Success && noise.isPositive(),"invalid noise");
    const Mat AtW=noise.solve(A).transpose();
    const Mat H=AtW*A;
    const Eigen::LDLT<Mat> info(H);
    check(info.info()==Eigen::Success && info.isPositive(),"unanchored or invalid information");
    const Mat P=info.solve(Mat::Identity(H.rows(),H.cols()));
    check(P.allFinite() && (H*P-Mat::Identity(H.rows(),H.cols())).norm()<1e-8,"inverse check");
    return {P*AtW,P,H};
}
int measurement_count() {
    int m=states;
    for(const auto& t:tracks) m+=t.end-t.start;
    return m;
}
// Measurement z_i = alpha_track - yaw_i + epsilon_i.
// One gauge is removed by fixing the first yaw to zero.
Mat design(bool anchored) {
    const int n=anchored?states:poses;
    Mat A=Mat::Zero(measurement_count(),n+static_cast<int>(tracks.size()));
    const auto put=[&](int row,int pose,double v) {
        if(!anchored || pose>0) A(row,pose-(anchored?1:0))=v;
    };
    for(int i=1;i<poses;++i) {
        put(i-1,i,1); put(i-1,i-1,-1);
    }
    int row=states;
    for(int k=0;k<static_cast<int>(tracks.size());++k)
        for(int i=tracks[k].start;i<tracks[k].end;++i,++row) {
            put(row,i,-1); A(row,n+k)=1;
        }
    return A;
}
// Eliminate each common plane with an orthogonal projector.
// Equivalent to Schur elimination with a flat landmark prior.
Estimator marginalized(const Mat& A,double sigma) {
    const Mat X=A.leftCols(states);
    Mat W=Mat::Zero(A.rows(),A.rows());
    W.topLeftCorner(states,states)=Mat::Identity(states,states)/(odom_sigma*odom_sigma);
    int row=states;
    for(const auto& track:tracks) {
        const int n=track.end-track.start;
        W.block(row,row,n,n)=(Mat::Identity(n,n)-Mat::Constant(n,n,1.0/n))/(sigma*sigma);
        row+=n;
    }
    const Mat H=X.transpose()*W*X;
    const Eigen::LDLT<Mat> factor(H);
    check(factor.info()==Eigen::Success && factor.isPositive(),"marginal information");
    const Mat P=factor.solve(Mat::Identity(states,states));
    return {P*X.transpose()*W,P,H};
}
// Star differences share the first measurement's error. Preserve the full
// correlation in one method, discard off-diagonals in the negative control.
Mat star_transform() {
    Mat D=Mat::Zero(measurement_count()-tracks.size(),measurement_count());
    D.topLeftCorner(states,states).setIdentity();
    int source=states,target=states;
    for(const auto& track:tracks) {
        const int n=track.end-track.start;
        for(int i=1;i<n;++i,++target) {
            D(target,source+i)=1; D(target,source)=-1;
        }
        source+=n;
    }
    return D;
}
struct Statistics {
    double squared=0, endpoint_squared=0, nees=0, claimed=0, coverage=0;
    void add(const Vec& e,const Mat& P,const Mat& H) {
        squared+=e.squaredNorm()/states;
        endpoint_squared+=e(states-1)*e(states-1);
        nees+=e.dot(H*e)/states;
        claimed+=P.trace()/states;
        coverage+=std::abs(e(states-1))<=1.959963984540054*std::sqrt(P(states-1,states-1));
    }
    void report(const char* scenario,const char* method,const Mat& P) const {
        std::cout<<scenario<<','<<method<<','<<std::sqrt(squared/trials)/deg<<','
            <<std::sqrt(endpoint_squared/trials)/deg<<','<<std::sqrt(claimed/trials)/deg<<','
            <<std::sqrt(P(states-1,states-1))/deg<<','<<nees/trials<<','<<coverage/trials<<'\n';
    }
};
int main() try {
    const Mat gauge=design(false);
    check((gauge*Vec::Ones(gauge.cols())).norm()<1e-12,"common yaw gauge");
    const Eigen::SelfAdjointEigenSolver<Mat> eig(gauge.transpose()*gauge);
    check(eig.info()==Eigen::Success && (eig.eigenvalues().array().abs()<1e-9).count()==1,
          "expected one gauge before anchoring");
    const Mat A=design(true),D=star_transform(),X=A.leftCols(states);
    check((D*A.rightCols(tracks.size())).norm()<1e-12,"star landmark elimination");
    Vec truth(A.cols());
    for(int i=1;i<poses;++i)
        truth(i-1)=(0.6*i+13.0*std::sin(0.17*i))*deg;
    for(int k=0;k<static_cast<int>(tracks.size());++k) truth(states+k)=tracks[k].alpha;
    const Vec x=truth.head(states), exact=A*truth;
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,method,yaw_rmse_deg,endpoint_rmse_deg,claimed_yaw_sigma_deg,claimed_endpoint_sigma_deg,normalized_nees,endpoint_95_coverage\n";
    for(double sigma:{0.25*deg,1.0*deg}) {
        Mat C=Mat::Identity(A.rows(),A.rows())*(sigma*sigma);
        C.topLeftCorner(states,states)=Mat::Identity(states,states)*(odom_sigma*odom_sigma);
        const auto joint=estimator(A,C);
        const auto schur=marginalized(A,sigma);
        const Mat S=D*C*D.transpose(), B=D*X;
        const auto correlated=estimator(B,S);
        const Mat Sdiag=S.diagonal().asDiagonal();
        const auto independent=estimator(B,Sdiag);
        const auto odom=estimator(X.topRows(states),C.topLeftCorner(states,states));
        const Mat Pjoint=joint.P.topLeftCorner(states,states);
        const Mat Kjoint=joint.K.topRows(states);
        check((Pjoint-schur.P).norm()<1e-10,"joint Schur covariance parity");
        check((Kjoint-schur.K).norm()<1e-9,"joint Schur estimate parity");
        check((correlated.P-schur.P).norm()<1e-10 &&
              (correlated.K*D-schur.K).norm()<1e-9,"correlated star parity");
        check((joint.estimate(exact)-truth).norm()<1e-9 &&
              (independent.estimate(D*exact)-x).norm()<1e-9,"noiseless estimate");
        // Discarding the off-diagonal terms is a deliberately misspecified
        // baseline, not a second correctly calibrated estimator.
        const Mat actual_ind=independent.K*S*independent.K.transpose();
        const Mat actual_schur=schur.K*C*schur.K.transpose();
        check((actual_schur-schur.P).norm()<1e-10,"analytic covariance calibration");
        const double expected_ind_nees=(independent.information*actual_ind).trace()/states;
        const char* scenario=sigma<0.5*deg?"plane_025deg":"plane_100deg";
        std::cout<<"analytic,"<<scenario<<",independent_normalized_nees,"<<expected_ind_nees<<'\n';
        std::mt19937 rng(sigma<0.5*deg?2741u:2742u);
        std::normal_distribution<double> normal(0,1);
        const Vec stddev=C.diagonal().cwiseSqrt();
        Statistics so,sj,ss,sc,si;
        for(int k=0;k<trials;++k) {
            Vec z=exact;
            for(int i=0;i<z.size();++i) z(i)+=stddev(i)*normal(rng);
            const Vec ej=joint.estimate(z).head(states)-x;
            const Vec es=schur.estimate(z)-x;
            const Vec ec=correlated.estimate(D*z)-x;
            check((ej-es).norm()<1e-9 && (ec-es).norm()<1e-9,"sample parity");
            so.add(odom.estimate(z.head(states))-x,odom.P,odom.information);
            sj.add(ej,Pjoint,schur.information);
            ss.add(es,schur.P,schur.information);
            sc.add(ec,correlated.P,correlated.information);
            si.add(independent.estimate(D*z)-x,independent.P,independent.information);
        }
        check(std::abs(ss.nees/trials-1)<0.05,"Monte Carlo normalized NEES");
        check(std::abs(ss.coverage/trials-0.95)<0.03,"Monte Carlo endpoint coverage");
        check(std::abs(si.nees/trials-expected_ind_nees)<0.15*expected_ind_nees,"independent analytic MC parity");
        so.report(scenario,"odometry_only",odom.P);
        sj.report(scenario,"joint_planes",Pjoint);
        ss.report(scenario,"schur_planes",schur.P);
        sc.report(scenario,"correlated_differences",correlated.P);
        si.report(scenario,"independent_differences",independent.P);
    }
    std::cout<<"PASS: gauge, joint/Schur/correlated parity, noiseless controls and "
             <<2*trials<<" Monte Carlo realizations\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1;
}
