#pragma once
#include "structural_tracker_fixture.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Dense>

using namespace structural_research;
using Vec=Eigen::VectorXd;
using Mat=Eigen::MatrixXd;
using V6=Eigen::Matrix<double,6,1>;
using M32=Eigen::Matrix<double,3,2>;
constexpr double rotation_sigma=0.35*deg;
constexpr double translation_sigma=0.025;
constexpr double normal_sigma=0.30*deg;
constexpr double offset_sigma=0.025;
constexpr double huber=3.0;
constexpr int frames=18;
struct Landmark { V3 n; double d; };
struct Observation { int i,k; V3 n; double d; bool use_offset=true; };
struct State { std::vector<Pose> poses; std::vector<Landmark> landmarks; };
struct Problem { State initial; std::vector<Pose> odom; std::vector<Observation> observations; };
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
    M32 U;U.col(0)=n.unitOrthogonal();U.col(1)=n.cross(U.col(0));return U;
}
Pose relative(const Pose& a,const Pose& b) {
    return {a.R.transpose()*b.R,a.R.transpose()*(b.t-a.t)};
}
Pose compose(const Pose& a,const Pose& b) {
    return {a.R*b.R,a.t+a.R*b.t};
}
Pose perturb(Pose p,const V6& v) {
    p.R=exp(v.head<3>())*p.R;p.t+=v.tail<3>();return p;
}
V6 odom_residual(const Pose& a,const Pose& b,const Pose& z) {
    const auto p=relative(a,b);
    V6 r;
    r.head<3>()=log(z.R.transpose()*p.R)/rotation_sigma;
    r.tail<3>()=(p.t-z.t)/translation_sigma;
    return r;
}
using V4=Eigen::Vector4d;
V4 plane_residual(const Pose& p,const Landmark& l,const Observation& o) {
    V4 r;
    r.head<3>()=(p.R.transpose()*l.n-o.n)/normal_sigma;
    r(3)=o.use_offset?(l.d-l.n.dot(p.t)-o.d)/offset_sigma:0.0;
    return r;
}
struct PlaneJac {
    Eigen::Matrix<double,4,6> pose=Eigen::Matrix<double,4,6>::Zero();
    Eigen::Matrix<double,4,3> landmark=Eigen::Matrix<double,4,3>::Zero();
};
PlaneJac plane_jac(const Pose& p,const Landmark& l) {
    PlaneJac J;const M32 U=tangent(l.n);
    J.pose.block<3,3>(0,0)=p.R.transpose()*skew(l.n)/normal_sigma;
    J.pose.block<1,3>(3,3)=-l.n.transpose()/offset_sigma;
    J.landmark.block<3,2>(0,0)=p.R.transpose()*U/normal_sigma;
    J.landmark.block<1,2>(3,0)=-p.t.transpose()*U/offset_sigma;
    J.landmark(3,2)=1/offset_sigma;
    return J;
}
Landmark perturb(Landmark l,const V3& v) {
    l.n=(l.n+tangent(l.n)*v.head<2>()).normalized();l.d+=v(2);return l;
}
int pose_cols(const State& s) {return 6*(static_cast<int>(s.poses.size())-1);}
State update(State s,const Vec& dx) {
    for(std::size_t i=1;i<s.poses.size();++i)
        s.poses[i]=perturb(s.poses[i],V6(dx.segment<6>(6*(i-1))));
    const int base=pose_cols(s);
    for(std::size_t k=0;k<s.landmarks.size();++k)
        s.landmarks[k]=perturb(s.landmarks[k],V3(dx.segment<3>(base+3*k)));
    return s;
}
double rho(double n,bool robust) {
    return !robust || n<=huber?0.5*n*n:huber*(n-0.5*huber);
}
struct Linearization { Mat J;Vec r;double cost=0;int downweighted=0; };
Linearization linearize(const Problem& p,const State& s,bool robust,bool jac) {
    const int nx=pose_cols(s);
    const int m=6*p.odom.size()+4*p.observations.size();
    Linearization l{Mat::Zero(jac?m:0,jac?nx+3*s.landmarks.size():0),Vec::Zero(m)};
    int row=0;
    for(std::size_t i=0;i<p.odom.size();++i,row+=6) {
        const auto& a=s.poses[i];const auto& b=s.poses[i+1];const auto& z=p.odom[i];
        const V6 r=odom_residual(a,b,z);l.r.segment<6>(row)=r;l.cost+=0.5*r.squaredNorm();
        if(!jac) continue;
        for(int k=0;k<6;++k) {
            V6 d=V6::Zero();d(k)=1e-6;
            if(i>0) l.J.block<6,1>(row,6*(i-1)+k)=
                (odom_residual(perturb(a,d),b,z)-odom_residual(perturb(a,V6(-d)),b,z))/2e-6;
            l.J.block<6,1>(row,6*i+k)=
                (odom_residual(a,perturb(b,d),z)-odom_residual(a,perturb(b,V6(-d)),z))/2e-6;
        }
    }
    for(const auto& o:p.observations) {
        const auto& pose=s.poses[o.i];const auto& landmark=s.landmarks[o.k];
        const V4 r=plane_residual(pose,landmark,o);
        const double n=r.norm();
        const double w=robust && n>huber?std::sqrt(huber/n):1.0;
        l.cost+=rho(n,robust);l.r.segment<4>(row)=w*r;
        if(w<1.0) ++l.downweighted;
        if(jac) {
            auto J=plane_jac(pose,landmark);
            if(!o.use_offset) {J.pose.row(3).setZero();J.landmark.row(3).setZero();}
            if(o.i>0) l.J.block<4,6>(row,6*(o.i-1))=w*J.pose;
            l.J.block<4,3>(row,nx+3*o.k)=w*J.landmark;
        }
        row+=4;
    }
    return l;
}
struct Result { State state;double initial_cost,final_cost;int iterations,downweighted;std::string status; };
Result optimize(const Problem& p,bool robust) {
    State s=p.initial;
    const double initial=linearize(p,s,robust,false).cost;
    double lambda=1e-4;int it=0;std::string status="iteration_limit";
    for(;it<15;++it) {
        const auto l=linearize(p,s,robust,true);
        const Mat H=l.J.transpose()*l.J;const Vec g=l.J.transpose()*l.r;
        check(H.allFinite() && g.allFinite(),"nonfinite system");
        if(g.lpNorm<Eigen::Infinity>()<1e-8) {status="stationary";break;}
        bool accepted=false,small=false;
        for(int retry=0;retry<8;++retry) {
            Mat damped=H;damped.diagonal().array()+=lambda*H.diagonal().array().max(1.0);
            const Eigen::LDLT<Mat> factor(damped);
            if(factor.info()!=Eigen::Success || !factor.isPositive()) {lambda*=10;continue;}
            const Vec dx=factor.solve(-g);
            if(!dx.allFinite()) {lambda*=10;continue;}
            const State candidate=update(s,dx);
            const double cost=linearize(p,candidate,robust,false).cost;
            if(std::isfinite(cost) && cost<=l.cost) {
                s=candidate;lambda=std::max(1e-10,lambda*0.3);accepted=true;
                small=dx.norm()<1e-7 || l.cost-cost<1e-10*std::max(1.0,l.cost);break;
            }
            lambda*=10;
        }
        if(!accepted) {status="no_accepted_step";break;}
        if(small) {++it;status="small_step";break;}
    }
    const auto final=linearize(p,s,robust,false);
    check(std::isfinite(final.cost) && final.cost<=initial+1e-8,"cost increase");
    return {s,initial,final.cost,it,final.downweighted,status};
}
// Only tracked observation IDs and the supplied baseline enter this function.
struct TrackObservation { int frame,id;Plane plane; };
Problem make_problem(const std::vector<Pose>& odom,const std::vector<Pose>& baseline,
                     const std::vector<TrackObservation>& tracked) {
    Problem p;p.odom=odom;p.initial.poses=baseline;
    std::map<int,int> count,index;
    for(const auto& o:tracked) ++count[o.id];
    for(const auto& o:tracked) {
        if(count[o.id]<2) continue;
        const auto& pose=baseline.at(o.frame);
        const Plane world=transform(o.plane,pose);
        if(!index.count(o.id)) {
            index[o.id]=static_cast<int>(p.initial.landmarks.size());
            p.initial.landmarks.push_back({world.n,world.n.dot(world.center)});
        }
        const int k=index.at(o.id);
        const double sign=world.n.dot(p.initial.landmarks[k].n)>=0?1.0:-1.0;
        const V3 n=sign*o.plane.n;
        p.observations.push_back({o.frame,k,n,n.dot(o.plane.center)});
    }
    return p;
}
struct Errors { double rotation,yaw,position,endpoint; };
Errors errors(const std::vector<Pose>& poses,const std::vector<Pose>& truth) {
    double r=0,y=0,t=0;
    for(std::size_t i=1;i<poses.size();++i) {
        const V3 e=log(poses[i].R*truth[i].R.transpose())/deg;
        r+=e.squaredNorm();y+=e.z()*e.z();t+=(poses[i].t-truth[i].t).squaredNorm();
    }
    const double n=poses.size()-1;
    return {std::sqrt(r/n),std::sqrt(y/n),std::sqrt(t/n),(poses.back().t-truth.back().t).norm()};
}
