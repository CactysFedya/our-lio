#pragma once
#include "structural_optimization_research.hpp"

enum class Mode { full, normal_only, reject };
const char* mode_name(Mode m) {
    return m==Mode::full?"full":m==Mode::normal_only?"normal_only":"reject";
}
// Remove a landmark and all its observations, remapping the remaining IDs.
Problem select(const Problem& p,const std::vector<Mode>& modes) {
    check(modes.size()==p.initial.landmarks.size(),"mode count");
    Problem q;q.odom=p.odom;q.initial.poses=p.initial.poses;
    std::vector<int> index(modes.size(),-1);
    for(std::size_t k=0;k<modes.size();++k) if(modes[k]!=Mode::reject) {
        index[k]=static_cast<int>(q.initial.landmarks.size());
        q.initial.landmarks.push_back(p.initial.landmarks[k]);
    }
    for(auto o:p.observations) {
        if(index[o.k]<0) continue;
        o.use_offset=o.use_offset && modes[o.k]==Mode::full;
        o.k=index[o.k];q.observations.push_back(o);
    }
    return q;
}
struct Assessment { Mode mode=Mode::full;double normal_ratio=0,offset_ratio=0;bool short_track=false; };
Assessment assess(const std::vector<Observation>& observations,const std::vector<Pose>& poses) {
    if(observations.size()<4) return {Mode::full,0,0,true};
    // Endpoint means (two observations per end); thresholds deliberately use
    // conservative single-observation noise rather than divide by sqrt(2).
    const auto sample=[&](std::size_t j) {
        const auto& o=observations[j];const auto& p=poses.at(o.i);
        return std::pair<V3,double>{p.R*o.n,o.d+(p.R*o.n).dot(p.t)};
    };
    const auto first=sample(0);
    V3 n0=V3::Zero(),n1=V3::Zero();double d0=0,d1=0,arm=0;
    for(std::size_t j:{std::size_t(0),std::size_t(1),observations.size()-2,observations.size()-1}) {
        auto [n,d]=sample(j);
        if(n.dot(first.first)<0) {n=-n;d=-d;}
        if(j<2) {n0+=n;d0+=d;}else {n1+=n;d1+=d;}
        arm=std::max(arm,poses.at(observations[j].i).t.norm());
    }
    if(n0.norm()<1e-8||n1.norm()<1e-8) return {Mode::reject,1e6,1e6,false};
    const int span=observations.back().i-observations.front().i;
    const double sr=std::sqrt(2*normal_sigma*normal_sigma+span*rotation_sigma*rotation_sigma);
    const double st=std::sqrt(2*offset_sigma*offset_sigma+span*translation_sigma*translation_sigma+
        arm*arm*sr*sr);
    const double nr=angle(n0.normalized(),n1.normalized())/(3*sr);
    const double dr=std::abs(d1-d0)/(6*st);
    return {nr>1?Mode::reject:dr>1?Mode::normal_only:Mode::full,nr,dr,false};
}
struct Gate { std::vector<Mode> modes;std::vector<Assessment> assessments;int failed_reference=0; };
Gate cross_validate(const Problem& p) {
    Gate gate;
    const auto n=p.initial.landmarks.size();
    gate.modes.assign(n,Mode::full);
    for(std::size_t k=0;k<n;++k) {
        std::vector<Observation> obs;
        for(const auto& o:p.observations) if(o.k==static_cast<int>(k)) obs.push_back(o);
        Assessment a;
        if(obs.size()<4) a.short_track=true;
        else {
            auto mask=std::vector<Mode>(n,Mode::full);mask[k]=Mode::reject;
            const auto reference=optimize(select(p,mask),true);
            if(reference.status=="no_accepted_step"||reference.status=="iteration_limit") {
                ++gate.failed_reference;
                a.mode=Mode::reject;
            } else a=assess(obs,reference.state.poses);
        }
        gate.modes[k]=a.mode;gate.assessments.push_back(a);
    }
    return gate;
}
