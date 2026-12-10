#include "structural_consensus_research.hpp"
int main() try {
    const std::vector<Pose> poses(10);
    Groups g(3);
    const V3 normals[3]={V3::UnitX(),V3::UnitY(),V3::UnitZ()};
    for(int k=0;k<3;++k)for(int i=0;i<10;++i)g[k].push_back({i,k,normals[k],3.0});
    const auto full=support(g,{Mode::full,Mode::full,Mode::full},poses);
    check(full.rotation_edges==9&&full.translation_edges==9&&adequate(full),"full support");
    check(!adequate(support(g,{Mode::full,Mode::reject,Mode::reject},poses)),"single plane support");
    check(!adequate(support(g,{Mode::normal_only,Mode::normal_only,Mode::normal_only},poses)),
        "normal-only support");
    const double exact_score=score_track(g[0],poses);
    check(exact_score<1e-12,"stationary score");
    auto shifted=g[0];
    for(std::size_t i=0;i<shifted.size();++i)shifted[i].d+=0.1*i;
    check(score_track(shifted,poses)>0.9,"moving score");
    auto flipped=g[0];
    for(std::size_t i=0;i<flipped.size();i+=2){flipped[i].n=-flipped[i].n;flipped[i].d=-flipped[i].d;}
    check(score_track(flipped,poses)<1e-12,"sign invariant score");
    Problem empty;empty.initial.poses={Pose{},Pose{}};empty.odom={Pose{}};
    check(consensus(empty).fallback,"empty fallback");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,full_tracks,normal_tracks,rejected_tracks,static_downgraded,dynamic_full,dynamic_normal,dynamic_rejected,rotation_edges,translation_edges,total_edges,hypotheses,provisional,inadequate,chosen_heldout,fallback,iterations,status\n";
    int cases=0;
    for(int scene=0;scene<7;++scene)for(std::uint32_t seed:{2791u,2792u}) {
        const bool dynamic=scene>=1&&scene<=4;
        const double normal_step=scene==1||scene==4?0.05:0.0;
        const double tangent_step=scene==2?0.09:0.0;
        const double turn=scene==3||scene==4?0.8:0.0;
        std::vector<Frame> data;
        for(int i=0;i<frames;++i)
            data.push_back(make_frame(i,dynamic?2:1,seed,normal_step,tangent_step,turn,scene==6));
        std::vector<Pose> truth,baseline{Pose{}},odom;
        for(const auto& f:data)truth.push_back(relative(data.front().truth,f.truth));
        std::mt19937 rng(seed+991);std::normal_distribution<double> gauss(0,1);
        for(int i=1;i<frames;++i) {
            Pose z=relative(truth[i-1],truth[i]);
            z.R=z.R*exp(rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+
                V3(0,0,(scene==5?0.5:0.25)*deg));
            z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+
                V3(scene==5?0.018:0.008,0,0);
            odom.push_back(z);baseline.push_back(compose(baseline.back(),z));
        }
        Tracker tracker;std::vector<TrackObservation> tracked;
        std::map<int,std::set<int>> diagnostic_labels;
        for(int i=0;i<frames;++i) {
            const auto planes=extract(data[i].xyz,seed+i);
            const auto links=tracker.update(i,planes,baseline[i]);
            for(std::size_t j=0;j<planes.size();++j)if(links[j].id>=0) {
                tracked.push_back({i,links[j].id,planes[j]});
                diagnostic_labels[links[j].id].insert(dominant(planes[j],data[i]));
            }
        }
        const Problem p=make_problem(odom,baseline,tracked);
        check(!p.observations.empty(),"missing factors");
        const auto n=p.initial.landmarks.size();const auto grouped=group(p);
        const auto gate=cross_validate(p);const auto chosen=consensus(p);
        if(scene==6)check(chosen.fallback,"single-plane sequence fallback");
        std::map<int,int> count;std::vector<int> ids;std::set<int> seen;
        for(const auto& o:tracked)++count[o.id];
        for(const auto& o:tracked)if(count[o.id]>=2&&seen.insert(o.id).second)ids.push_back(o.id);
        check(ids.size()==n,"diagnostic IDs");
        const auto report=[&](const char* method,const std::vector<Mode>& modes,const Result& r,
                             int tried,int provisional,int inadequate_count,int held,bool fallback) {
            const auto e=errors(r.state.poses,truth);
            int full_count=0,normal=0,rejected=0,static_down=0,df=0,dn=0,dr=0;
            for(std::size_t k=0;k<n;++k) {
                const auto& labels=diagnostic_labels.at(ids[k]);
                const bool dyn=std::any_of(labels.begin(),labels.end(),[](int x){return x>=100;});
                const bool stat=labels.size()==1&&*labels.begin()>0&&*labels.begin()<100;
                if(modes[k]==Mode::full){++full_count;if(dyn)++df;}
                else if(modes[k]==Mode::normal_only){++normal;if(dyn)++dn;if(stat)++static_down;}
                else {++rejected;if(dyn)++dr;if(stat)++static_down;}
            }
            const auto s=support(grouped,modes,r.state.poses);
            check(std::isfinite(e.position)&&std::isfinite(e.rotation),"invalid metrics");
            std::cout<<scene<<','<<seed<<','<<method<<','<<e.rotation<<','<<e.yaw<<','<<e.position<<','
                <<e.endpoint<<','<<full_count<<','<<normal<<','<<rejected<<','<<static_down<<','
                <<df<<','<<dn<<','<<dr<<','<<s.rotation_edges<<','<<s.translation_edges<<','
                <<s.total_edges<<','<<tried<<','<<provisional<<','<<inadequate_count<<','<<held<<','
                <<fallback<<','<<r.iterations<<','<<r.status<<'\n';
            ++cases;
        };
        const std::vector<Mode> all(n,Mode::full),normal(n,Mode::normal_only),none(n,Mode::reject);
        report("odometry_only",none,{p.initial,0,0,0,0,"baseline"},0,0,0,-2,false);
        report("joint_huber",all,optimize(p,true),0,0,0,-2,false);
        report("normal_only",normal,optimize(select(p,normal),true),0,0,0,-2,false);
        report("track_gate",gate.modes,optimize(select(p,gate.modes),true),0,0,0,-2,false);
        report("consensus",chosen.modes,chosen.result,chosen.tried,chosen.provisional,
            chosen.inadequate,chosen.hypothesis,chosen.fallback);
    }
    check(cases==70,"case count");
    std::cout<<"PASS: consensus score, geometry support, fallback controls; "<<cases<<" recorded results\n";
    return 0;
} catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
