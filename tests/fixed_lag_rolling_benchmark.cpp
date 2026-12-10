#include "fixed_lag_tracker_research.hpp"

constexpr int run_frames=24, min_segment=4;
struct Sample {TrackObservation observation;int label=-1;};
using Segment=std::vector<Sample>;
struct Decision {Segment samples;Mode mode=Mode::reject;};
struct Plan {Admission admission;std::vector<Decision> decisions;bool fallback=false;int hypotheses=0;};
class SegmentBuffer {
    std::map<int,Segment> pending;
public:
    int received=0,decided=0,peak=0;
    int size()const {
        int n=0;for(const auto& [id,s]:pending)n+=s.size();return n;
    }
    void add(const Sample& s) {
        auto& seg=pending[s.observation.id];
        check(seg.empty()||seg.back().observation.frame<s.observation.frame,"duplicate segment observation");
        seg.push_back(s);++received;
        peak=std::max(peak,size());
        check(size()<=5*block_size,"pending budget");
    }
    std::vector<Segment> ready(int frame) {
        std::vector<Segment> out;
        for(auto it=pending.begin();it!=pending.end();) {
            const auto& s=it->second;
            check(!s.empty()&&s.back().observation.frame<=frame,"future pending");
            const int age=frame-s.front().observation.frame;
            check(age<block_size,"expired pending");
            if(s.size()>=min_segment||age==block_size-1) {
                decided+=s.size();out.push_back(std::move(it->second));it=pending.erase(it);
            } else ++it;
        }
        check(received==decided+size(),"segment accounting");
        return out;
    }
};
class Rolling {
    Tracker tracker;
    Pose raw;
    int last=-1;
    std::vector<TrackObservation> history;
    std::vector<std::pair<int,Pose>> edges;
    SegmentBuffer buffer;
public:
    int history_peak=0;
    int received()const{return buffer.received;}
    int decided()const{return buffer.decided;}
    int pending()const{return buffer.size();}
    int pending_peak()const{return buffer.peak;}
    void append(int i,const Pose& z,const Frame& data,unsigned seed) {
        check(i==last+1,"rolling order");last=i;
        const int start=std::max(0,i-block_size+1);
        history.erase(std::remove_if(history.begin(),history.end(),[&](const auto& o){
            return o.frame<start;
        }),history.end());
        edges.erase(std::remove_if(edges.begin(),edges.end(),[&](const auto& e){
            return e.first<=start;
        }),edges.end());
        if(i>0){raw=compose(raw,z);edges.emplace_back(i,z);}
        const auto planes=extract(data.xyz,seed);
        const auto links=tracker.update(i,planes,raw);
        for(std::size_t j=0;j<planes.size();++j)if(links[j].id>=0){
            TrackObservation o{i,links[j].id,planes[j]};
            // Support indices belong to this frame, not to the subsequent history.
            const int label=dominant(o.plane,data);
            o.plane.support.clear();
            history.push_back(o);buffer.add({o,label});
        }
        history_peak=std::max(history_peak,static_cast<int>(history.size()));
        check(history.size()<=5*block_size&&edges.size()<block_size,"history budget");
    }
    Plan plan(const Nodes& x) {
        Plan out;auto ready=buffer.ready(last);
        if(ready.empty())return out;
        const int start=std::max(0,last-block_size+1);
        const bool enough=std::any_of(ready.begin(),ready.end(),[](const auto& s){
            return s.size()>=min_segment;
        });
        std::map<int,Mode> modes;
        std::vector<Pose> reference;
        if(enough){
            std::vector<Pose> poses{Pose{}},odom;
            for(const auto& [i,z]:edges){
                check(i==start+static_cast<int>(poses.size()),"edge history order");
                odom.push_back(z);poses.push_back(compose(poses.back(),z));
            }
            check(poses.size()==static_cast<std::size_t>(last-start+1),"window poses");
            auto local=history;
            for(auto& o:local)o.frame-=start;
            const auto p=make_problem(odom,poses,local);
            const auto c=consensus(p);
            out.fallback=c.fallback;out.hypotheses=c.tried;
            if(!c.fallback){
                std::map<int,int> count;std::set<int> seen;std::size_t k=0;
                for(const auto& o:local)++count[o.id];
                for(const auto& o:local)if(count[o.id]>=2&&seen.insert(o.id).second)
                    modes[o.id]=c.modes.at(k++);
                check(k==c.modes.size(),"consensus ID mapping");
                reference=c.result.state.poses;
            }
        }
        int index=0;
        for(auto& s:ready){
            const int id=s.front().observation.id;
            Mode mode=Mode::reject;
            if(s.size()>=min_segment&&modes.count(id)){
                // Additional check uses the exact segment that could be committed.
                // History may be reused for scoring only, never for a second factor.
                std::vector<Observation> obs;
                for(const auto& v:s){
                    const auto& o=v.observation;
                    obs.push_back({o.frame-start,0,o.plane.n,o.plane.n.dot(o.plane.center)});
                }
                const auto a=assess(obs,reference);
                mode=static_cast<Mode>(std::max(static_cast<int>(modes.at(id)),
                                               static_cast<int>(a.mode)));
            }
            if(mode==Mode::reject)++out.admission.rejected;
            else{
                check(last<100&&index<100,"research key domain");
                const int key=(mode==Mode::full?plane_base:normal_base)+100*last+index++;
                const auto& first=s.front().observation;
                const auto& fp=x.at(first.frame).p;
                const V3 world=fp.R*first.plane.n;
                Node node;node.l={world,world.dot(fp.t)+first.plane.n.dot(first.plane.center)};
                check(out.admission.nodes.emplace(key,node).second,"segment key collision");
                for(const auto& v:s){
                    const auto& o=v.observation;
                    check(o.frame>=start&&o.frame<=last&&x.count(o.frame),"expired segment");
                    const double sign=(x.at(o.frame).p.R*o.plane.n).dot(world)>=0?1.0:-1.0;
                    const V3 n=sign*o.plane.n;
                    out.admission.factors.push_back({o.frame,key,true,{},
                        Observation{o.frame,key,n,n.dot(o.plane.center),mode==Mode::full}});
                }
                if(mode==Mode::full)++out.admission.full;else ++out.admission.normal;
            }
            out.decisions.push_back({std::move(s),mode});
        }
        return out;
    }
};
struct RollingStats {
    Stats stats;
    int mixed_full=0,mixed_other=0,observations_decided=0,observations_committed=0;
    // Test-only ledger, not part of the bounded online state.
    std::set<std::pair<int,int>> decisions;
    void record(const Decision& d,bool committed){
        Mode mode=committed?d.mode:Mode::reject;
        std::set<int> labels;
        for(const auto& s:d.samples){
            const auto& o=s.observation;
            check(decisions.emplace(o.frame,o.id).second,"observation decided twice");
            labels.insert(s.label);++observations_decided;
            if(mode!=Mode::reject)++observations_committed;
        }
        const bool dyn=std::any_of(labels.begin(),labels.end(),[](int v){return v>=100;});
        const bool stat=labels.size()==1&&*labels.begin()>0&&*labels.begin()<100;
        if(dyn&&labels.count(99)){if(mode==Mode::full)++mixed_full;else ++mixed_other;}
        switch(mode){
            case Mode::full:++stats.full;if(dyn)++stats.dynamic_full;break;
            case Mode::normal_only:++stats.normal;if(dyn)++stats.dynamic_normal;if(stat)++stats.static_down;break;
            case Mode::reject:++stats.rejected;if(dyn)++stats.dynamic_reject;if(stat)++stats.static_down;break;
        }
    }
};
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
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,method,rotation_rmse_deg,yaw_component_rmse_deg,position_rmse_m,endpoint_m,full,normal,reject,static_down,dynamic_full,dynamic_normal,dynamic_reject,mixed_full,mixed_other,fallback,rollback,limits,received,decided,remaining,committed_plane_factors,peak_state,peak_transient,peak_pending,peak_history,max_step_ms\n";
    int cases=0;
    for(int scene=0;scene<6;++scene)for(unsigned seed:{2831u,2832u}){
        for(int method=0;method<3;++method){
            Stream stream;Pending block;Rolling rolling;RollingStats result;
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
                }else if(method==2){
                    rolling.append(i,z,frame,seed+i);plan=rolling.plan(stream.x);
                    admitted=std::move(plan.admission);
                    stats.fallback+=plan.fallback;stats.hypotheses+=plan.hypotheses;
                }
                const bool committed=stream.finish(admitted);
                if(method==1&&local==block_size-1){
                    if(!committed)std::fill(modes.begin(),modes.end(),Mode::reject);
                    diagnose(stats,block,modes);
                    stats.pending_peak=std::max(stats.pending_peak,block.peak);block=Pending{};
                }
                if(method==2)for(const auto& d:plan.decisions)result.record(d,committed);
                emitted.push_back(stream.x.at(i).p);
                stats.max_ms=std::max(stats.max_ms,std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-begin).count());
            }
            const auto e=errors(emitted,truth);
            check(stream.inserted==run_frames-1+stream.committed_planes,"factor accounting");
            if(method==2){
                check(result.observations_decided==rolling.decided()&&
                    rolling.received()==rolling.decided()+rolling.pending(),"observation accounting");
                check(result.observations_committed==stream.committed_planes,"factor reuse");
            }
            if(method==0||scene==4)check(stream.committed_planes==0,"odometry fallback");
            check(std::isfinite(e.position)&&std::isfinite(e.rotation),"invalid metric");
            const char* name=method==0?"odometry_only":method==1?"block_consensus":"rolling_consensus";
            std::cout<<scene<<','<<seed<<','<<name<<','<<e.rotation<<','<<e.yaw<<','<<e.position<<','
                <<e.endpoint<<','<<stats.full<<','<<stats.normal<<','<<stats.rejected<<','<<stats.static_down<<','
                <<stats.dynamic_full<<','<<stats.dynamic_normal<<','<<stats.dynamic_reject<<','
                <<result.mixed_full<<','<<result.mixed_other<<','<<stats.fallback<<','<<stream.rolled_back<<','
                <<stream.limits<<','<<rolling.received()<<','<<rolling.decided()<<','<<rolling.pending()<<','
                <<stream.committed_planes<<','<<stream.peak<<','<<stream.transient<<','
                <<std::max(stats.pending_peak,rolling.pending_peak())<<','<<rolling.history_peak<<','
                <<stats.max_ms<<'\n';
            ++cases;
        }
    }
    check(cases==36,"case count");
    std::cout<<"PASS: disjoint segment deadline, unique decisions, causal bounded rolling admission; "
        <<cases<<" trajectory results\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
