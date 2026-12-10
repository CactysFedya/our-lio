#include "fixed_lag_tracker_research.hpp"
int main() try {
    Node n;n.l={V3(0.1,0.7,0.3).normalized(),2.0};
    const Vec dv=Vec::Constant(2,0.03);
    check((chart(n,retract(n,normal_base,dv),normal_base)-dv).norm()<1e-10,"normal chart");
    check(retract(n,normal_base,dv).l.d==n.l.d,"normal offset fixed");
    Problem control;control.initial.poses={Pose{},Pose{}};
    control.initial.landmarks={{V3::UnitX(),2},{V3::UnitY(),3}};
    control.observations={{0,0,V3::UnitX(),2},{1,0,V3::UnitX(),2},
        {0,1,V3::UnitY(),3},{1,1,V3::UnitY(),3}};
    Nodes nodes{{0,Node{}},{1,Node{}}};
    const auto a=prepare(control,{Mode::normal_only,Mode::reject},nodes,0);
    check(a.nodes.size()==1&&a.factors.size()==2&&a.rejected==1,"pre-admission rejection");
    for(const auto& f:a.factors)check(f.b>=normal_base&&!f.o.use_offset,"normal-only admission");
    Stream empty;empty.append(0,Pose{});empty.finish({});
    for(int i=1;i<12;++i){Pose z;z.t.x()=0.1;empty.append(i,z);empty.finish({});}
    check(empty.committed_planes==0&&empty.inserted==11&&
          std::abs(empty.x.at(11).p.t.x()-1.1)<1e-10,"odometry-only control");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,full_tracks,normal_tracks,rejected_tracks,static_downgraded,dynamic_full,dynamic_normal,dynamic_rejected,fallback_blocks,rolled_back,limits,inserted,absorbed,committed_plane_factors,peak_state,peak_transient,peak_pending,max_step_ms\n";
    int cases=0;
    for(int scene=0;scene<5;++scene)for(unsigned seed:{2821u,2822u}) {
        for(int method=0;method<3;++method) {
            Stream stream;Pending pending;Stats stats;
            std::mt19937 rng(seed+991);std::normal_distribution<double> gauss(0,1);
            std::vector<Pose> emitted,truth;
            Pose anchor,previous;
            for(int i=0;i<sequence_frames;++i) {
                const auto begin=std::chrono::steady_clock::now();
                const bool dynamic=scene>=1&&scene<=3;
                const auto frame=make_frame(i,dynamic?2:1,seed,
                    scene==1||scene==3?0.06:0.0,0.0,scene==2||scene==3?1.0:0.0,scene==4);
                if(i==0){anchor=frame.truth;previous=frame.truth;}
                truth.push_back(relative(anchor,frame.truth));
                Pose z;
                if(i>0) {
                    z=relative(previous,frame.truth);
                    z.R=z.R*exp(rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0,0,0.25*deg));
                    z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0.008,0,0);
                }
                previous=frame.truth;
                stream.append(i,z);
                const int local=i%block_size;
                if(method!=0)pending.append(local,z,frame,seed+i);
                Admission admitted;
                std::vector<Mode> modes;
                if(method!=0&&local==block_size-1) {
                    const Problem p=make_problem(pending.odom,pending.poses,pending.tracked);
                    modes.assign(p.initial.landmarks.size(),Mode::full);
                    if(method==2) {
                        if(p.initial.landmarks.size()<2) {
                            std::fill(modes.begin(),modes.end(),Mode::reject);++stats.fallback;
                        }else{
                            const auto c=consensus(p);modes=c.modes;
                            stats.fallback+=c.fallback;stats.hypotheses+=c.tried;
                        }
                    }
                    admitted=prepare(p,modes,stream.x,i-local);
                }
                const bool committed=stream.finish(admitted);
                if(method!=0&&local==block_size-1) {
                    if(!committed)std::fill(modes.begin(),modes.end(),Mode::reject);
                    diagnose(stats,pending,modes);
                    stats.pending_peak=std::max(stats.pending_peak,pending.peak);
                    pending=Pending{};
                }
                emitted.push_back(stream.x.at(i).p);
                stats.max_ms=std::max(stats.max_ms,std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-begin).count());
            }
            const auto e=errors(emitted,truth);
            check(stream.inserted==sequence_frames-1+stream.committed_planes,"committed factor count");
            check(stream.peak<=36&&stream.transient<=42+3*30,"transient state budget");
            if(method==0)check(stream.committed_planes==0,"baseline contaminated");
            if(method==2&&scene==4)check(stream.committed_planes==0&&stats.fallback==3,"ground fallback");
            check(std::isfinite(e.position)&&std::isfinite(e.rotation),"invalid trajectory metrics");
            const char* name=method==0?"odometry_only":method==1?"block_full":"block_consensus";
            std::cout<<scene<<','<<seed<<','<<name<<','<<e.rotation<<','<<e.yaw<<','<<e.position<<','
                <<e.endpoint<<','<<stats.full<<','<<stats.normal<<','<<stats.rejected<<','<<stats.static_down<<','
                <<stats.dynamic_full<<','<<stats.dynamic_normal<<','<<stats.dynamic_reject<<','<<stats.fallback<<','
                <<stream.rolled_back<<','<<stream.limits<<','<<stream.inserted<<','<<stream.absorbed<<','
                <<stream.committed_planes<<','<<stream.peak<<','<<stream.transient<<','<<stats.pending_peak<<','
                <<stats.max_ms<<'\n';
            ++cases;
        }
    }
    check(cases==30,"case count");
    std::cout<<"PASS: delayed admission, normal-only chart, rejection before prior, causal bounded state; "
        <<cases<<" trajectory results\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
