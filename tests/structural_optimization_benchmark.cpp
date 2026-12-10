#include "structural_optimization_research.hpp"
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
