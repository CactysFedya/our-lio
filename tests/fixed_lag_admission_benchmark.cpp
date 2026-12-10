#include "fixed_lag_rolling_research.hpp"
int main()try{
    // Four observations form one disjoint segment; a later observation
    // of the same ID starts a new segment. Short gaps expire at five frames.
    SegmentBuffer buffer;
    for(int i=0;i<4;++i){
        buffer.add({{i,1,Plane{}},1});
        const auto ready=buffer.ready(i);
        if(i<3)check(ready.empty(),"premature segment");
        else check(ready.size()==1&&ready[0].size()==4,"four observation segment");
    }
    buffer.add({{4,1,Plane{}},1});
    for(int i=4;i<9;++i)check(buffer.ready(i).empty(),"premature expiry");
    const auto expired=buffer.ready(9);
    check(expired.size()==1&&expired[0].size()==1&&buffer.received==5&&
        buffer.decided==5&&buffer.size()==0,"disjoint segment expiry");
    SegmentBuffer six(6);
    for(int i=0;i<6;++i){six.add({{i,1,Plane{}},1});const auto r=six.ready(i);
        check(i==5?r.size()==1&&r.front().size()==6:r.empty(),"six observation control");}
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,full,normal,reject,static_down,dynamic_full,dynamic_normal,dynamic_reject,mixed_full,mixed_other,fallback,rollback,limits,received,decided,remaining,committed_plane_factors,peak_state,peak_transient,peak_pending,peak_history,max_step_ms,heldout_checks,reference_fail,partial_reference\n";
    int cases=0;
    for(int scene=0;scene<6;++scene)for(unsigned seed:{2841u,2842u}){
        for(int method=0;method<7;++method){
            Stream stream;Pending block;Rolling rolling(method==3||method>=5?6:4,method>=4,method==6);RollingStats result;
            int heldout=0,reference_fail=0,partial=0;
            auto& stats=result.stats;
            std::mt19937 rng(seed+991);std::normal_distribution<double> gauss(0,1);
            std::vector<Pose> emitted,truth;Pose anchor,previous;
            for(int i=0;i<run_frames;++i){
                const auto begin=std::chrono::steady_clock::now();
                const bool dynamic=(scene>=1&&scene<=3)||scene==5;
                const bool late=scene==5;
                const auto frame=make_frame(i,dynamic?2:1,seed,
                    scene==1||scene==3||late?0.06:0.0,0.0,
                    scene==2||scene==3||late?1.0:0.0,scene==4,
                    late?11:3,late?22:12);
                if(i==0){anchor=frame.truth;previous=frame.truth;}
                truth.push_back(relative(anchor,frame.truth));Pose z;
                if(i>0){
                    z=relative(previous,frame.truth);
                    z.R=z.R*exp(rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0,0,0.25*deg));
                    z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0.008,0,0);
                }
                previous=frame.truth;stream.append(i,z);
                const int local=i%block_size;
                Admission admitted;std::vector<Mode> modes;Plan plan;
                if(method==1){
                    block.append(local,z,frame,seed+i);
                    if(local==block_size-1){
                        const auto p=make_problem(block.odom,block.poses,block.tracked);
                        const auto c=consensus(p);modes=c.modes;
                        stats.fallback+=c.fallback;stats.hypotheses+=c.tried;
                        admitted=prepare(p,modes,stream.x,i-local);
                    }
                }else if(method>=2){
                    rolling.append(i,z,frame,seed+i);plan=rolling.plan(stream.x);
                    admitted=std::move(plan.admission);
                    stats.fallback+=plan.fallback;stats.hypotheses+=plan.hypotheses;
                    heldout+=plan.heldout;reference_fail+=plan.reference_fail;partial+=plan.partial;
                }
                const bool committed=stream.finish(admitted);
                if(method==1&&local==block_size-1){
                    if(!committed)std::fill(modes.begin(),modes.end(),Mode::reject);
                    diagnose(stats,block,modes);
                    stats.pending_peak=std::max(stats.pending_peak,block.peak);block=Pending{};
                }
                if(method>=2)for(const auto& d:plan.decisions)result.record(d,committed);
                emitted.push_back(stream.x.at(i).p);
                stats.max_ms=std::max(stats.max_ms,std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-begin).count());
            }
            const auto e=errors(emitted,truth);
            check(stream.inserted==run_frames-1+stream.committed_planes,"factor accounting");
            if(method>=2){
                check(result.observations_decided==rolling.decided()&&
                    rolling.received()==rolling.decided()+rolling.pending(),"observation accounting");
                check(result.observations_committed==stream.committed_planes,"factor reuse");
            }
            if(method==0||(scene==4&&method!=6))check(stream.committed_planes==0,"odometry fallback");
            check(std::isfinite(e.position)&&std::isfinite(e.rotation),"invalid metric");
            const char* names[]={"odometry_only","block_consensus","rolling4","rolling6","heldout4","heldout6","heldout6_partial"};
            const char* name=names[method];
            std::cout<<scene<<','<<seed<<','<<name<<','<<e.rotation<<','<<e.yaw<<','<<e.position<<','
                <<e.endpoint<<','<<stats.full<<','<<stats.normal<<','<<stats.rejected<<','<<stats.static_down<<','
                <<stats.dynamic_full<<','<<stats.dynamic_normal<<','<<stats.dynamic_reject<<','
                <<result.mixed_full<<','<<result.mixed_other<<','<<stats.fallback<<','<<stream.rolled_back<<','
                <<stream.limits<<','<<rolling.received()<<','<<rolling.decided()<<','<<rolling.pending()<<','
                <<stream.committed_planes<<','<<stream.peak<<','<<stream.transient<<','
                <<std::max(stats.pending_peak,rolling.pending_peak())<<','<<rolling.history_peak<<','
                <<stats.max_ms<<','<<heldout<<','<<reference_fail<<','<<partial<<'\n';
            ++cases;
        }
    }
    check(cases==84,"case count");
    std::cout<<"PASS: segment length controls, unique decisions, held-out admission ablation; "
        <<cases<<" trajectory results\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
