#pragma once
#include "fixed_lag_tracker_research.hpp"

constexpr int run_frames=24, min_segment=4;
struct Sample {TrackObservation observation;int label=-1;};
using Segment=std::vector<Sample>;
struct Decision {Segment samples;Mode mode=Mode::reject;};
struct Plan {Admission admission;std::vector<Decision> decisions;bool fallback=false;int hypotheses=0,heldout=0,reference_fail=0,partial=0;};
class SegmentBuffer {
    std::map<int,Segment> pending;
    int target;
public:
    explicit SegmentBuffer(int count=min_segment):target(count){check(count>=4&&count<=block_size,"segment target");}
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
            if(s.size()>=static_cast<std::size_t>(target)||age==block_size-1) {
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
    int target;
    bool heldout_gate,partial_gate;
public:
    explicit Rolling(int count=min_segment,bool heldout=false,bool partial=false):
        buffer(count),target(count),heldout_gate(heldout),partial_gate(partial){}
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
        const bool enough=std::any_of(ready.begin(),ready.end(),[&](const auto& s){
            return s.size()>=static_cast<std::size_t>(target);
        });
        std::map<int,Mode> modes;
        std::vector<Pose> reference;
        std::vector<Pose> poses{Pose{}},odom;
        std::vector<TrackObservation> local;
        if(enough){
            for(const auto& [i,z]:edges){
                check(i==start+static_cast<int>(poses.size()),"edge history order");
                odom.push_back(z);poses.push_back(compose(poses.back(),z));
            }
            check(poses.size()==static_cast<std::size_t>(last-start+1),"window poses");
            local=history;
            for(auto& o:local)o.frame-=start;
            const auto p=make_problem(odom,poses,local);
            if(!heldout_gate){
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
        }
        int index=0;
        for(auto& s:ready){
            const int id=s.front().observation.id;
            Mode mode=Mode::reject;
            if(s.size()>=static_cast<std::size_t>(target)&&heldout_gate){
                // The tested track is absent from both hypothesis selection and fitting.
                auto others=local;
                others.erase(std::remove_if(others.begin(),others.end(),[&](const auto& o){return o.id==id;}),others.end());
                const auto p=make_problem(odom,poses,others);
                ++out.heldout;
                const auto c=consensus(p);
                out.hypotheses+=c.tried;
                std::vector<Pose> independent;
                if(!c.fallback)independent=c.result.state.poses;
                else {
                    ++out.reference_fail;
                    // Separate ablation: allow only a single normal family, using
                    // odometry as reference. This is not a structural validation.
                    M3 diversity=M3::Zero();
                    for(const auto& o:local){const V3 n=poses.at(o.frame).R*o.plane.n;
                        diversity+=M3::Identity()-n*n.transpose();}
                    if(partial_gate&&!local.empty()&&rank3(diversity)==2){
                        independent=poses;++out.partial;
                    }
                }
                if(!independent.empty()){
                    std::vector<Observation> obs;
                    for(const auto& v:s){const auto& o=v.observation;
                        obs.push_back({o.frame-start,0,o.plane.n,o.plane.n.dot(o.plane.center)});}
                    const auto a=assess(obs,independent);
                    // R3e uses 3 sigma for normals, 6 sigma for offsets.
                    // Tighten only offset to 3 sigma, fixed before new runs.
                    mode=a.normal_ratio>1?Mode::reject:a.offset_ratio>0.5?Mode::normal_only:Mode::full;
                }
            }else if(s.size()>=static_cast<std::size_t>(target)&&modes.count(id)){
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
