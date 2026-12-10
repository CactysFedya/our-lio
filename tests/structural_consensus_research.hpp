#pragma once
#include "structural_stability_research.hpp"

using Groups=std::vector<std::vector<Observation>>;
Groups group(const Problem& p) {
    Groups g(p.initial.landmarks.size());
    for(const auto& o:p.observations) g.at(o.k).push_back(o);
    return g;
}
int rank3(const M3& M) {
    const Eigen::SelfAdjointEigenSolver<M3> es(M);
    check(es.info()==Eigen::Success,"rank eigensolver");
    const double limit=std::max(1e-10,1e-3*es.eigenvalues().maxCoeff());
    return static_cast<int>((es.eigenvalues().array()>limit).count());
}
struct Support { int rotation_edges=0,translation_edges=0,total_edges=0; };
Support support(const Groups& g,const std::vector<Mode>& modes,const std::vector<Pose>& poses) {
    Support s;s.total_edges=static_cast<int>(poses.size())-1;
    for(int i=0;i<s.total_edges;++i) {
        M3 R=M3::Zero(),T=M3::Zero();
        for(std::size_t k=0;k<g.size();++k) {
            if(modes[k]==Mode::reject) continue;
            const Observation* a=nullptr;bool next=false;
            for(const auto& o:g[k]) {if(o.i==i)a=&o;if(o.i==i+1)next=true;}
            if(!a||!next)continue;
            const V3 n=poses[i].R*a->n;
            R+=M3::Identity()-n*n.transpose();
            if(modes[k]==Mode::full)T.noalias()+=n*n.transpose();
        }
        if(rank3(R)==3)++s.rotation_edges;
        if(rank3(T)>=2)++s.translation_edges;
    }
    return s;
}
bool adequate(const Support& s) {
    return s.total_edges>0 && 2*s.rotation_edges>=s.total_edges &&
        2*s.translation_edges>=s.total_edges;
}
// Dispersion of transformed measurements about a single plane. Fit only
// the nuisance plane here; do not refit poses while scoring each track.
double score_track(const std::vector<Observation>& g,const std::vector<Pose>& poses) {
    if(g.size()<4)return 2.0;
    std::vector<V3> normals;std::vector<double> offsets;
    V3 mean=V3::Zero();
    for(const auto& o:g) {
        const auto& p=poses.at(o.i);V3 n=p.R*o.n;
        double d=o.d+n.dot(p.t);
        if(!normals.empty() && n.dot(normals.front())<0){n=-n;d=-d;}
        normals.push_back(n);offsets.push_back(d);mean+=n;
    }
    if(mean.norm()<1e-8)return 2.0;
    mean.normalize();const double d=median(offsets);
    double nr=0,dr=0;
    for(std::size_t j=0;j<g.size();++j) {
        nr+=std::pow(angle(mean,normals[j])/(2*normal_sigma),2);
        dr+=std::pow((offsets[j]-d)/(2*offset_sigma),2);
    }
    return std::min(1.0,nr/g.size())+std::min(1.0,dr/g.size());
}
double score(const Problem& p,const Groups& g,const std::vector<Pose>& poses) {
    double sum=0;
    for(const auto& track:g)sum+=score_track(track,poses);
    double odometry=0;
    for(std::size_t i=0;i<p.odom.size();++i)
        odometry+=odom_residual(poses[i],poses[i+1],p.odom[i]).squaredNorm();
    return sum+0.1*odometry/std::max<std::size_t>(1,6*p.odom.size());
}
bool usable(const Result& r) {
    return r.status!="no_accepted_step" && std::isfinite(r.final_cost) &&
        r.final_cost<=r.initial_cost+1e-8;
}
struct Consensus {
    std::vector<Mode> modes;
    Result result;
    Support geometry;
    double score=0;
    int hypothesis=-2, tried=0, provisional=0, inadequate=0;
    bool fallback=true;
};
Consensus consensus(const Problem& p) {
    const auto g=group(p);
    const int n=static_cast<int>(g.size());
    Consensus best;
    best.modes.assign(n,Mode::reject);
    best.result={p.initial,0,0,0,0,"consensus_fallback"};
    best.geometry=support(g,best.modes,p.initial.poses);
    best.score=std::numeric_limits<double>::infinity();
    // Bounded research policy: all tracks or one held-out track.
    // The candidate count is bounded explicitly; no unbounded subset search.
    if(n>24 || n<2)return best;
    for(int held=-1;held<n;++held) {
        ++best.tried;
        std::vector<Mode> mask(n,Mode::full);
        if(held>=0)mask[held]=Mode::reject;
        const auto reference=optimize(select(p,mask),true);
        if(!usable(reference))continue;
        if(reference.status=="iteration_limit")++best.provisional;
        std::vector<Mode> modes;
        for(const auto& t:g) {
            const auto a=assess(t,reference.state.poses);
            modes.push_back(a.short_track?Mode::reject:a.mode);
        }
        const Support geom=support(g,modes,reference.state.poses);
        if(!adequate(geom)){++best.inadequate;continue;}
        // Score every original track, even the held-out and rejected ones.
        // Clipping limits one inconsistent track's leverage.
        const double value=score(p,g,reference.state.poses);
        if(!std::isfinite(value)||value>=best.score)continue;
        best.score=value;best.modes=modes;best.geometry=geom;best.hypothesis=held;
    }
    if(best.hypothesis==-2)return best;
    const auto final=optimize(select(p,best.modes),true);
    if(!usable(final)) {
        best.modes.assign(n,Mode::reject);
        best.geometry=support(g,best.modes,p.initial.poses);
        return best;
    }
    best.geometry=support(g,best.modes,final.state.poses);
    if(!adequate(best.geometry)) {
        best.modes.assign(n,Mode::reject);
        best.geometry=support(g,best.modes,p.initial.poses);
        return best;
    }
    best.result=final;best.fallback=false;return best;
}
