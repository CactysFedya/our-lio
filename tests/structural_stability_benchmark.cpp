#include "structural_stability_research.hpp"
int main() try {
    const std::vector<Pose> poses(10);
    std::vector<Observation> stationary,sliding,turning;
    for(int i=0;i<10;++i) {
        stationary.push_back({i,0,V3::UnitY(),3.0});
        sliding.push_back({i,0,V3::UnitY(),3.0+0.07*i});
        turning.push_back({i,0,exp(V3(0,0,1.0*deg*i))*V3::UnitY(),3.0});
    }
    check(assess(stationary,poses).mode==Mode::full,"static control");
    check(assess(sliding,poses).mode==Mode::normal_only,"normal translation control");
    check(assess(turning,poses).mode==Mode::reject,"rotation control");
    auto flipped=sliding;
    for(std::size_t i=0;i<flipped.size();i+=2) {flipped[i].n=-flipped[i].n;flipped[i].d=-flipped[i].d;}
    check(assess(flipped,poses).mode==Mode::normal_only,"sign control");
    const Observation disabled{0,0,V3::UnitY(),50,false};
    check(plane_residual(Pose{},Landmark{V3::UnitY(),-10},disabled).norm()==0,"normal-only residual");
    Problem exact;exact.initial.poses={Pose{},Pose{}};exact.odom={Pose{}};
    exact.initial.landmarks={{V3::UnitY(),2}};
    exact.observations={{0,0,V3::UnitY(),10},{1,0,V3::UnitY(),-10}};
    const auto masked=select(exact,{Mode::normal_only});
    const auto lin=linearize(masked,masked.initial,false,true);
    check(lin.r.norm()==0 && lin.J.col(lin.J.cols()-1).norm()==0,"normal-only Jacobian");
    check(select(exact,{Mode::reject}).observations.empty(),"reject factors");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,full_tracks,normal_tracks,rejected_tracks,failed_reference,static_downgraded,dynamic_full,dynamic_normal,dynamic_rejected,factors,iterations,status\n";
    int cases=0;
    // Static, slow normal motion, tangential motion, rotating plane,
    // combined motion, and stronger systematic odometry drift without dynamics.
    for(int scene=0;scene<6;++scene) for(std::uint32_t seed:{2781u,2782u}) {
        const bool dynamic=scene>=1&&scene<=4;
        const double normal_step=scene==1||scene==4?0.06:0.0;
        const double tangent_step=scene==2?0.07:0.0;
        const double turn=scene==3||scene==4?1.0:0.0;
        std::vector<Frame> data;
        for(int i=0;i<frames;++i) data.push_back(make_frame(i,dynamic?2:1,seed,normal_step,tangent_step,turn));
        std::vector<Pose> truth,baseline{Pose{}},odom;
        for(const auto& f:data) truth.push_back(relative(data.front().truth,f.truth));
        std::mt19937 rng(seed+991);std::normal_distribution<double> gauss(0,1);
        for(int i=1;i<frames;++i) {
            Pose z=relative(truth[i-1],truth[i]);
            z.R=z.R*exp(rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+
                V3(0,0,(scene==5?0.6:0.25)*deg));
            z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(scene==5?0.02:0.008,0,0);
            odom.push_back(z);baseline.push_back(compose(baseline.back(),z));
        }
        Tracker tracker;std::vector<TrackObservation> tracked;
        std::map<int,std::set<int>> diagnostic_labels;
        for(int i=0;i<frames;++i) {
            const auto planes=extract(data[i].xyz,seed+i);
            const auto links=tracker.update(i,planes,baseline[i]);
            for(std::size_t j=0;j<planes.size();++j) if(links[j].id>=0) {
                tracked.push_back({i,links[j].id,planes[j]});
                diagnostic_labels[links[j].id].insert(dominant(planes[j],data[i]));
            }
        }
        const Problem p=make_problem(odom,baseline,tracked);
        check(!p.observations.empty(),"no factors");
        const auto n=p.initial.landmarks.size();
        const auto gate=cross_validate(p);
        // Recreate make_problem's insertion order for post-estimation diagnostics only.
        std::map<int,int> count;std::vector<int> ids;std::set<int> seen;
        for(const auto& o:tracked) ++count[o.id];
        for(const auto& o:tracked) if(count[o.id]>=2&&seen.insert(o.id).second) ids.push_back(o.id);
        check(ids.size()==n,"diagnostic IDs");
        const auto report=[&](const char* method,const std::vector<Mode>& modes,const Result& r,int refs) {
            const auto e=errors(r.state.poses,truth);
            int full=0,normal=0,rejected=0,static_down=0,df=0,dn=0,dr=0;
            for(std::size_t k=0;k<n;++k) {
                const auto& labels=diagnostic_labels.at(ids[k]);
                const bool dyn=std::any_of(labels.begin(),labels.end(),[](int x){return x>=100;});
                const bool stat=labels.size()==1&&*labels.begin()>0&&*labels.begin()<100;
                if(modes[k]==Mode::full) {++full;if(dyn)++df;}
                else if(modes[k]==Mode::normal_only) {++normal;if(dyn)++dn;if(stat)++static_down;}
                else {++rejected;if(dyn)++dr;if(stat)++static_down;}
            }
            check(std::isfinite(e.position)&&std::isfinite(e.rotation),"invalid metric");
            std::cout<<scene<<','<<seed<<','<<method<<','<<e.rotation<<','<<e.yaw<<','<<e.position<<','
                <<e.endpoint<<','<<full<<','<<normal<<','<<rejected<<','<<refs<<','<<static_down<<','
                <<df<<','<<dn<<','<<dr<<','<<select(p,modes).observations.size()<<','<<r.iterations<<','<<r.status<<'\n';
            ++cases;
        };
        const std::vector<Mode> all(n,Mode::full), normals(n,Mode::normal_only), none(n,Mode::reject);
        report("odometry_only",none,{p.initial,0,0,0,0,"baseline"},0);
        report("joint_l2",all,optimize(p,false),0);
        report("joint_huber",all,optimize(p,true),0);
        report("normal_only",normals,optimize(select(p,normals),true),0);
        report("track_gate",gate.modes,optimize(select(p,gate.modes),true),gate.failed_reference);
        for(std::size_t k=0;k<n;++k) {
            const auto& a=gate.assessments[k];
            const auto& labels=diagnostic_labels.at(ids[k]);
            const bool dyn=std::any_of(labels.begin(),labels.end(),[](int x){return x>=100;});
            std::cout<<"gate,"<<scene<<','<<seed<<','<<ids[k]<<','<<mode_name(a.mode)<<','
                <<a.normal_ratio<<','<<a.offset_ratio<<','<<a.short_track<<','<<dyn<<'\n';
        }
    }
    check(cases==60,"case count");
    std::cout<<"PASS: track mode controls, normal-only Jacobian and "<<cases<<" recorded trajectory results\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
