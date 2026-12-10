#include "fixed_lag_nonlinear_research.hpp"
#include "structural_consensus_research.hpp"
#include <chrono>

constexpr int block_size=6, sequence_frames=18;
struct Admission {
    Nodes nodes;
    std::vector<Factor> factors;
    int full=0,normal=0,rejected=0;
};
Admission prepare(const Problem& p,const std::vector<Mode>& modes,const Nodes& x,int start) {
    check(modes.size()==p.initial.landmarks.size(),"admission modes");
    Admission a;
    std::map<int,int> keys;
    for(std::size_t k=0;k<modes.size();++k) {
        if(modes[k]==Mode::reject){++a.rejected;continue;}
        check(k<100,"block track budget");
        const int key=(modes[k]==Mode::full?plane_base:normal_base)+100*(start/block_size)+static_cast<int>(k);
        keys[static_cast<int>(k)]=key;
        if(modes[k]==Mode::full)++a.full;else ++a.normal;
    }
    for(auto o:p.observations) {
        if(!keys.count(o.k))continue;
        const int key=keys.at(o.k),frame=start+o.i;
        check(o.i>=0&&o.i<block_size&&x.count(frame),"expired or future observation");
        if(!a.nodes.count(key)) {
            const auto& pose=x.at(frame).p;
            const V3 n=pose.R*o.n;
            Node node;node.l={n,o.d+n.dot(pose.t)};
            a.nodes.emplace(key,node);
        }
        o.use_offset=modes[o.k]==Mode::full;
        a.factors.push_back({frame,key,true,{},o});
    }
    check(a.nodes.size()==static_cast<std::size_t>(a.full+a.normal),"missing landmark observations");
    return a;
}
struct Stream {
    Nodes x;Prior prior;std::vector<Factor> active;
    int last=-1,inserted=0,absorbed=0,peak=0,transient=0,peak_active_factors=0;
    int committed_planes=0,rolled_back=0,limits=0;
    void append(int i,const Pose& z) {
        check(i==last+1,"nonmonotone frames");
        Node n;
        if(i>0) {
            n.p=compose(x.at(i-1).p,z);
            active.push_back({i-1,i,false,z,{}});++inserted;
        }
        x.emplace(i,n);last=i;
    }
    bool finish(const Admission& a) {
        const auto old_x=x;
        const auto old_size=active.size();
        for(const auto& [key,v]:a.nodes)
            check(x.emplace(key,v).second,"duplicate plane key");
        std::set<std::pair<int,int>> unique;
        for(const auto& f:a.factors) {
            check(f.plane&&f.a<=last&&f.a>last-block_size&&x.count(f.a)&&a.nodes.count(f.b),
                  "invalid admission factor");
            check(unique.emplace(f.a,f.b).second,"duplicate observation");
            active.push_back(f);
        }
        transient=std::max(transient,dimension(x));
        const auto r=fit(x,active,prior);
        bool commit=r.status!="no_step"&&r.status!="iteration_limit";
        if(!commit&&!a.factors.empty()) {
            x=old_x;active.resize(old_size);++rolled_back;
            const auto fallback=fit(x,active,prior);
            check(fallback.status!="no_step","odometry fallback failed");
            limits+=fallback.status=="iteration_limit";
        } else {
            check(r.status!="no_step","odometry solve failed");
            limits+=r.status=="iteration_limit";
            inserted+=a.factors.size();committed_planes+=a.factors.size();
        }
        std::set<int> drop;
        if(last>=block_size)drop.insert(last-block_size);
        if(commit)for(const auto& [key,v]:a.nodes)drop.insert(key);
        if(!drop.empty()) {
            std::vector<Factor> consumed,remain;
            for(const auto& f:active)
                (drop.count(f.a)||drop.count(f.b)?consumed:remain).push_back(f);
            prior=eliminate(x,assemble(x,consumed,prior,true),drop);
            absorbed+=consumed.size();active=std::move(remain);
            for(int key:drop)check(x.erase(key)==1,"missing removed node");
        }
        check(inserted==absorbed+static_cast<int>(active.size()),"factor accounting");
        check(dimension(x)<=6*block_size,"retained state budget");
        check(active.size()<block_size,"retained factor budget");
        for(const auto& [k,v]:x)check(k<plane_base,"landmark not finalized");
        for(const auto& f:active)check(!f.plane,"unfinalized plane");
        peak=std::max(peak,dimension(x));
        peak_active_factors=std::max(peak_active_factors,static_cast<int>(active.size()));
        return commit;
    }
};
struct Pending {
    Tracker tracker;
    std::vector<Pose> poses{Pose{}},odom;
    std::vector<TrackObservation> tracked;
    std::map<int,std::set<int>> diagnostic_labels;
    int peak=0;
    void append(int local,const Pose& z,const Frame& data,unsigned seed) {
        check(local>=0&&local<block_size,"pending block range");
        if(local>0){odom.push_back(z);poses.push_back(compose(poses.back(),z));}
        check(poses.size()==static_cast<std::size_t>(local+1),"pending order");
        const auto planes=extract(data.xyz,seed);
        const auto ids=tracker.update(local,planes,poses.back());
        for(std::size_t j=0;j<planes.size();++j)if(ids[j].id>=0) {
            tracked.push_back({local,ids[j].id,planes[j]});
            // Only for post-decision diagnostics.
            diagnostic_labels[ids[j].id].insert(dominant(planes[j],data));
        }
        check(tracked.size()<=5*block_size,"pending observation budget");
        peak=std::max(peak,static_cast<int>(tracked.size()));
    }
};
struct Stats {
    int full=0,normal=0,rejected=0,static_down=0,dynamic_full=0,dynamic_normal=0,dynamic_reject=0;
    int fallback=0,hypotheses=0,pending_peak=0;
    double max_ms=0;
};
void diagnose(Stats& s,const Pending& b,const std::vector<Mode>& modes) {
    std::map<int,int> counts;std::set<int> seen;std::vector<int> ids;
    for(const auto& o:b.tracked)++counts[o.id];
    for(const auto& o:b.tracked)if(counts[o.id]>=2&&seen.insert(o.id).second)ids.push_back(o.id);
    check(ids.size()==modes.size(),"diagnostic mapping");
    for(std::size_t k=0;k<ids.size();++k) {
        const auto& labels=b.diagnostic_labels.at(ids[k]);
        const bool dynamic=std::any_of(labels.begin(),labels.end(),[](int v){return v>=100;});
        const bool stat=labels.size()==1&&*labels.begin()>0&&*labels.begin()<100;
        switch(modes[k]){
            case Mode::full:++s.full;if(dynamic)++s.dynamic_full;break;
            case Mode::normal_only:++s.normal;if(dynamic)++s.dynamic_normal;if(stat)++s.static_down;break;
            case Mode::reject:++s.rejected;if(dynamic)++s.dynamic_reject;if(stat)++s.static_down;break;
        }
    }
}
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
