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
struct Observation { int i,k; V3 n; double d; };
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
    r(3)=(l.d-l.n.dot(p.t)-o.d)/offset_sigma;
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
            const auto J=plane_jac(pose,landmark);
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
int main() try {
    // Analytic plane derivatives at a nonzero residual.
    const Pose p{exp(V3(0.13,-0.08,0.2)),V3(1,2,0.3)};
    const Landmark l{V3(0.2,0.8,0.3).normalized(),2.0};
    const Observation o{0,0,V3(0.1,0.9,0.3).normalized(),1.1};
    const auto J=plane_jac(p,l);
    for(int k=0;k<6;++k) {
        V6 d=V6::Zero();d(k)=1e-6;
        const V4 fd=(plane_residual(perturb(p,d),l,o)-plane_residual(perturb(p,V6(-d)),l,o))/2e-6;
        check((fd-J.pose.col(k)).norm()<1e-6,"plane pose Jacobian");
    }
    for(int k=0;k<3;++k) {
        V3 d=V3::Zero();d(k)=1e-6;
        const V4 fd=(plane_residual(p,perturb(l,d),o)-plane_residual(p,perturb(l,V3(-d)),o))/2e-6;
        check((fd-J.landmark.col(k)).norm()<1e-6,"plane landmark Jacobian");
    }
    // Exact two-pose problem, first pose fixed; zero cost at true state.
    Problem exact;exact.initial.poses={Pose{},p};
    exact.odom={p};
    exact.initial.landmarks={l};
    exact.observations={{0,0,l.n,l.d},{1,0,p.R.transpose()*l.n,l.d-l.n.dot(p.t)}};
    check(linearize(exact,exact.initial,false,false).cost<1e-20,"exact cost");
    exact.initial.poses[1]=perturb(p,(V6()<<0.02,-0.01,0.01,0.02,-0.03,0.01).finished());
    exact.initial.landmarks[0]=perturb(l,V3(0.02,-0.01,0.03));
    const auto recovered=optimize(exact,false);
    check(recovered.final_cost<1e-12 && (recovered.state.poses[1].t-p.t).norm()<1e-6 &&
        log(recovered.state.poses[1].R*p.R.transpose()).norm()<1e-6,"exact nonlinear recovery");
    check(recovered.state.poses[0].t.norm()==0 && recovered.state.poses[0].R.isIdentity(),"anchor changed");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,landmarks,factors,false_links,unknown_links,initial_cost,final_cost,iterations,downweighted,status\n";
    int cases=0;
    for(int scenario=0;scenario<4;++scenario) for(std::uint32_t seed:{2771u,2772u}) {
        std::vector<Frame> data;
        for(int i=0;i<frames;++i) data.push_back(make_frame(i,std::min(scenario,2),seed,scenario==3?0.06:0.45));
        std::vector<Pose> truth,baseline{Pose{}},odom;
        for(const auto& f:data) truth.push_back(relative(data.front().truth,f.truth));
        std::mt19937 rng(seed+991);
        std::normal_distribution<double> gauss(0,1);
        for(int i=1;i<frames;++i) {
            Pose z=relative(truth[i-1],truth[i]);
            const V3 w=rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0,0,0.25*deg);
            z.R=z.R*exp(w);
            z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0.008,0,0);
            odom.push_back(z);baseline.push_back(compose(baseline.back(),z));
        }
        Tracker tracker;std::vector<TrackObservation> tracked;
        std::map<int,int> last_label;int bad=0,unknown=0;
        for(int i=0;i<frames;++i) {
            const auto planes=extract(data[i].xyz,seed+i);
            const auto links=tracker.update(i,planes,baseline[i]);
            for(std::size_t j=0;j<planes.size();++j) {
                if(links[j].id<0) continue;
                tracked.push_back({i,links[j].id,planes[j]});
                // Ground truth used only for diagnostics, never for optimization.
                const int label=dominant(planes[j],data[i]);
                if(links[j].previous_frame>=0) {
                    const int prior=last_label.at(links[j].id);
                    if(label<0 || prior<0) ++unknown;else if(label!=prior) ++bad;
                }
                last_label[links[j].id]=label;
            }
        }
        const Problem problem=make_problem(odom,baseline,tracked);
        check(!problem.observations.empty(),"missing tracked factors");
        const auto report=[&](const char* method,const Result& result) {
            const auto e=errors(result.state.poses,truth);
            check(std::isfinite(e.rotation)&&std::isfinite(e.position),"invalid metrics");
            std::cout<<scenario<<','<<seed<<','<<method<<','<<e.rotation<<','<<e.yaw<<','
                <<e.position<<','<<e.endpoint<<','<<problem.initial.landmarks.size()<<','
                <<problem.observations.size()<<','<<bad<<','<<unknown<<','<<result.initial_cost<<','
                <<result.final_cost<<','<<result.iterations<<','<<result.downweighted<<','<<result.status<<'\n';
            ++cases;
        };
        report("odometry_only",{problem.initial,0,0,0,0,"baseline"});
        report("joint_l2",optimize(problem,false));
        report("joint_huber",optimize(problem,true));
    }
    check(cases==24,"case count");
    std::cout<<"PASS: plane Jacobians, exact nonlinear recovery, anchor and monotonic cost; "
        <<cases<<" recorded trajectory results\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
