#include <algorithm>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
using M32=Eigen::Matrix<double,3,2>;
using Mat=Eigen::MatrixXd;
using Vec=Eigen::VectorXd;
constexpr double deg=3.14159265358979323846/180.0;
constexpr int N=12, L=4, NX=6*(N-1), NL=3*L, TRIALS=2000;
struct Pose { M3 R=M3::Identity(); V3 t=V3::Zero(); };
struct Plane { V3 n; double d; };
struct Observation { int i,k; M32 U; };
struct Scene {
    std::vector<Pose> poses;
    std::vector<Plane> planes;
    std::vector<Observation> obs;
};
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
M3 skew(const V3& x) {
    M3 m; m<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;return m;
}
M3 exp(const V3& w) {
    const double a=w.norm();
    if(a<1e-15) return M3::Identity();
    return Eigen::AngleAxisd(a,w/a).toRotationMatrix();
}
V3 log(const M3& R) {
    const Eigen::AngleAxisd a(R);return a.angle()*a.axis();
}
M32 tangent(const V3& n) {
    M32 U; U.col(0)=n.unitOrthogonal(); U.col(1)=n.cross(U.col(0));return U;
}
Scene make_scene() {
    Scene s;
    for(int i=0;i<N;++i) {
        const double a=i;
        s.poses.push_back({exp(V3(0.03*std::sin(a*0.4),-0.02*a,0.06*a)),
            V3(0.45*a,0.4*std::sin(a*0.3),0.15*std::sin(a*0.5))});
    }
    s.planes={{V3(0.10,-0.05,1).normalized(),-1.0},
              {V3(0.20,1,0.15).normalized(),3.0},
              {V3(1,-0.6,0.12).normalized(),4.0},
              {V3(-0.45,0.85,0.22).normalized(),5.0}};
    for(int k=0;k<L;++k) {
        const int start=k==0?0:2*(k-1);
        const int end=k==0?8:std::min(N,start+8);
        for(int i=start;i<end;++i)
            s.obs.push_back({i,k,tangent(s.poses[i].R.transpose()*s.planes[k].n)});
    }
    return s;
}
int rows(const Scene& s) { return 6*(N-1)+3*static_cast<int>(s.obs.size()); }
// Relative pose and oriented plane measurement differences from the nominal scene.
// Plane normal signs are assumed associated and resolved before this model.
Vec measurement(const Scene& ref,const Scene& s) {
    Vec z(rows(ref)); int row=0;
    for(int i=0;i<N-1;++i) {
        const auto& a=s.poses[i]; const auto& b=s.poses[i+1];
        const auto& ar=ref.poses[i]; const auto& br=ref.poses[i+1];
        z.segment<3>(row)=log((ar.R.transpose()*br.R).transpose()*a.R.transpose()*b.R);
        z.segment<3>(row+3)=a.R.transpose()*(b.t-a.t)-ar.R.transpose()*(br.t-ar.t);
        row+=6;
    }
    for(const auto& o:ref.obs) {
        const auto& p=s.poses[o.i];const auto& l=s.planes[o.k];
        const auto& pr=ref.poses[o.i];const auto& lr=ref.planes[o.k];
        z.segment<2>(row)=o.U.transpose()*(p.R.transpose()*l.n-pr.R.transpose()*lr.n);
        z(row+2)=l.d-l.n.dot(p.t)-lr.d+lr.n.dot(pr.t);
        row+=3;
    }
    return z;
}
Scene perturb(const Scene& ref,const Vec& x) {
    Scene s=ref;
    for(int i=0;i<N;++i) {
        s.poses[i].R=exp(x.segment<3>(6*i))*ref.poses[i].R;
        s.poses[i].t+=x.segment<3>(6*i+3);
    }
    for(int k=0;k<L;++k) {
        s.planes[k].n=(ref.planes[k].n+tangent(ref.planes[k].n)*x.segment<2>(6*N+3*k)).normalized();
        s.planes[k].d+=x(6*N+3*k+2);
    }
    return s;
}
Mat design(const Scene& s) {
    Mat A=Mat::Zero(rows(s),6*N+NL);int row=0;
    for(int i=0;i<N-1;++i) {
        const auto& a=s.poses[i];const auto& b=s.poses[i+1];
        A.block<3,3>(row,6*i)=-b.R.transpose();
        A.block<3,3>(row,6*(i+1))=b.R.transpose();
        A.block<3,3>(row+3,6*i)=a.R.transpose()*skew(b.t-a.t);
        A.block<3,3>(row+3,6*i+3)=-a.R.transpose();
        A.block<3,3>(row+3,6*(i+1)+3)=a.R.transpose();
        row+=6;
    }
    for(const auto& o:s.obs) {
        const auto& p=s.poses[o.i];const auto& l=s.planes[o.k];
        const M32 U=tangent(l.n);
        A.block<2,3>(row,6*o.i)=o.U.transpose()*p.R.transpose()*skew(l.n);
        A.block<2,2>(row,6*N+3*o.k)=o.U.transpose()*p.R.transpose()*U;
        A.block<1,3>(row+2,6*o.i+3)=-l.n.transpose();
        A.block<1,2>(row+2,6*N+3*o.k)=-p.t.transpose()*U;
        A(row+2,6*N+3*o.k+2)=1;
        row+=3;
    }
    return A;
}
Mat gauge(const Scene& s) {
    Mat G=Mat::Zero(6*N+NL,6);
    for(int i=0;i<N;++i) {
        G.block<3,3>(6*i,0).setIdentity();
        G.block<3,3>(6*i+3,0)=-skew(s.poses[i].t);
        G.block<3,3>(6*i+3,3).setIdentity();
    }
    for(int k=0;k<L;++k) {
        const auto& p=s.planes[k];
        G.block<2,3>(6*N+3*k,0)=-tangent(p.n).transpose()*skew(p.n);
        G.block<1,3>(6*N+3*k+2,3)=p.n.transpose();
    }
    return G;
}
Mat inverse_spd(const Mat& H) {
    const Eigen::LDLT<Mat> ldlt(H);
    check(ldlt.info()==Eigen::Success && ldlt.isPositive(),"information not positive");
    Mat P=ldlt.solve(Mat::Identity(H.rows(),H.cols()));
    check(P.allFinite() && (H*P-Mat::Identity(H.rows(),H.cols())).norm()<1e-7,"inverse failure");
    return P;
}
struct Estimate { Mat K,P,H; };
Estimate estimate(const Mat& A,const Vec& sig) {
    const Mat AtW=A.transpose()*sig.cwiseInverse().cwiseAbs2().asDiagonal();
    const Mat H=AtW*A;const Mat P=inverse_spd(H);
    return {P*AtW,P,H};
}
Estimate schur(const Mat& A,const Vec& sig) {
    const Mat AtW=A.transpose()*sig.cwiseInverse().cwiseAbs2().asDiagonal();
    const Mat H=AtW*A;
    const Mat Hxl=H.topRightCorner(NX,NL);
    const Mat invL=inverse_spd(H.bottomRightCorner(NL,NL));
    const Mat S=H.topLeftCorner(NX,NX)-Hxl*invL*Hxl.transpose();
    const Mat P=inverse_spd(S);
    const Mat K=P*(AtW.topRows(NX)-Hxl*invL*AtW.bottomRows(NL));
    return {K,P,S};
}
struct Stats {
    double rot=0,pos=0,yaw=0,endrot=0,endpos=0,nees=0;
    void add(const Vec& e,const Mat& H) {
        for(int i=0;i<N-1;++i) {
            rot+=e.segment<3>(6*i).squaredNorm()/(N-1);
            pos+=e.segment<3>(6*i+3).squaredNorm()/(N-1);
            yaw+=e(6*i+2)*e(6*i+2)/(N-1);
        }
        endrot+=e.segment<3>(NX-6).squaredNorm();
        endpos+=e.tail<3>().squaredNorm();
        nees+=e.dot(H*e)/NX;
    }
    void report(const char* scenario,const char* method) const {
        std::cout<<scenario<<','<<method<<','<<std::sqrt(rot/TRIALS)/deg<<','
          <<std::sqrt(yaw/TRIALS)/deg<<','<<std::sqrt(pos/TRIALS)<<','
          <<std::sqrt(endrot/TRIALS)/deg<<','<<std::sqrt(endpos/TRIALS)<<','
          <<nees/TRIALS<<'\n';
    }
};
int main() try {
    const Scene s=make_scene();
    const Mat A0=design(s),G=gauge(s);
    check((A0*G).norm()<1e-10,"SE3 gauge Jacobian");
    const Eigen::SelfAdjointEigenSolver<Mat> eig(A0.transpose()*A0);
    check(eig.info()==Eigen::Success &&
          (eig.eigenvalues().array().abs()<1e-9).count()==6,"six gauge modes");
    // All columns of the analytic Jacobian must match central differences.
    double max_jac=0;
    for(int i=0;i<A0.cols();++i) {
        Vec x=Vec::Zero(A0.cols());x(i)=1e-6;
        const Vec fd=(measurement(s,perturb(s,x))-measurement(s,perturb(s,-x)))/2e-6;
        max_jac=std::max(max_jac,(fd-A0.col(i)).cwiseAbs().maxCoeff());
    }
    check(max_jac<1e-7,"finite difference Jacobian");
    // Exact global rigid transform is an invariance of all observations.
    Scene moved=s;
    const M3 Q=exp(V3(0.23,-0.31,0.4));const V3 v(2,-1,0.7);
    for(auto& p:moved.poses) {p.R=Q*p.R;p.t=Q*p.t+v;}
    for(auto& p:moved.planes) {p.n=Q*p.n;p.d+=p.n.dot(v);}
    check(measurement(s,moved).norm()<1e-10,"global SE3 invariance");
    // Ground normal alone supplies no yaw or tangent translation constraint.
    const V3 ground=V3::UnitZ();
    check((skew(ground)*ground).norm()<1e-12 && std::abs(ground.dot(V3::UnitX()))<1e-12,
          "ground gauge control");
    const Mat A=A0.rightCols(NX+NL),X=A.leftCols(NX);
    Vec truth=Vec::Zero(NX+NL);
    for(int i=0;i<truth.size();++i) truth(i)=0.002*std::sin(0.3*i);
    const Vec exact=A*truth;
    std::cout<<std::setprecision(10);
    std::cout<<"controls,max_jacobian_error,"<<max_jac<<",global_gauge,6\n";
    std::cout<<"scenario,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_rotation_deg,endpoint_position_m,normalized_nees\n";
    for(int noisy=0;noisy<2;++noisy) {
        Vec sig(A.rows());
        for(int i=0;i<N-1;++i) {sig.segment<3>(6*i).setConstant(0.35*deg);
            sig.segment<3>(6*i+3).setConstant(0.04);}
        for(int i=6*(N-1);i<sig.size();i+=3) {
            sig.segment<2>(i).setConstant((noisy?1.0:0.25)*deg);
            sig(i+2)=noisy?0.04:0.01;
        }
        const auto joint=estimate(A,sig), marginal=schur(A,sig);
        const auto odom=estimate(X.topRows(NX),sig.head(NX));
        // Negative control: treating unknown plane increments as exactly known.
        const auto fixed=estimate(X,sig);
        const Mat Kjoint=joint.K.topRows(NX),Pjoint=joint.P.topLeftCorner(NX,NX);
        check((Kjoint-marginal.K).norm()<1e-8 &&
              (Pjoint-marginal.P).norm()<1e-9,"joint Schur equivalence");
        check((joint.K*exact-truth).norm()<1e-9,"noiseless linear recovery");
        check((marginal.K*sig.cwiseAbs2().asDiagonal()*marginal.K.transpose()-marginal.P).norm()<1e-9,
              "covariance parity");
        const Vec xt=truth.head(NX);
        // The fixed-map baseline is evaluated on zero landmark perturbations to
        // isolate falsely strong absolute information, not unknown map bias.
        const Vec nominal=X*xt;
        std::mt19937 rng(2761u+noisy);
        std::normal_distribution<double> gauss(0,1);
        Stats so,sj,ss,sf;
        for(int k=0;k<TRIALS;++k) {
            Vec z=nominal;
            for(int i=0;i<z.size();++i) z(i)+=sig(i)*gauss(rng);
            const Vec ej=Kjoint*z-xt, es=marginal.K*z-xt;
            check((ej-es).norm()<1e-8,"sample Schur equivalence");
            so.add(odom.K*z.head(NX)-xt,odom.H);
            sj.add(ej,marginal.H);ss.add(es,marginal.H);
            sf.add(fixed.K*z-xt,fixed.H);
        }
        check(std::abs(ss.nees/TRIALS-1)<0.05,"Monte Carlo calibration");
        const char* scenario=noisy?"plane_noisy":"plane_precise";
        so.report(scenario,"odometry_only");sj.report(scenario,"joint_planes");
        ss.report(scenario,"schur_planes");sf.report(scenario,"oracle_fixed_planes");
    }
    std::cout<<"PASS: SE3 Jacobians, six gauge modes, global invariance, Schur parity and "
             <<2*TRIALS<<" linear Monte Carlo realizations\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
