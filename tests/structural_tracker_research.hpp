#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace structural_research {
using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
constexpr double pi=3.14159265358979323846;
constexpr double deg=pi/180.0;
constexpr double inlier_distance=0.045;
constexpr int min_support=45;
constexpr int max_tracks=10;
constexpr int max_gap=2;
constexpr int max_age=10;
inline void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct Pose { M3 R=M3::Identity(); V3 t=V3::Zero(); };
struct Plane {
    V3 n=V3::UnitZ(), center=V3::Zero();
    M3 normal_cov=M3::Zero();
    double radius=0, rms=0, offset_variance=0;
    std::vector<std::size_t> support;
};
inline Plane fit_plane(const std::vector<V3>& xyz,const std::vector<std::size_t>& ids) {
    check(ids.size()>=3,"PCA support");
    Plane p; p.support=ids;
    for(auto i:ids) p.center+=xyz.at(i);
    p.center/=ids.size();
    M3 c=M3::Zero();
    for(auto i:ids) {
        const V3 d=xyz[i]-p.center;
        c.noalias()+=d*d.transpose();
    }
    c/=ids.size();
    const Eigen::SelfAdjointEigenSolver<M3> eig(c);
    check(eig.info()==Eigen::Success,"plane PCA");
    const V3 l=eig.eigenvalues().cwiseMax(0);
    p.n=eig.eigenvectors().col(0);
    p.rms=std::sqrt(l(0));
    p.offset_variance=l(0)/ids.size();
    for(int k=1;k<3;++k) {
        const double gap=std::max(l(k)-l(0),1e-12);
        const double var=std::min(1.0,l(0)*l(k)/(ids.size()*gap*gap));
        const V3 u=eig.eigenvectors().col(k);
        p.normal_cov.noalias()+=var*u*u.transpose();
    }
    for(auto i:ids) {
        const V3 d=xyz[i]-p.center;
        p.radius=std::max(p.radius,(d-p.n*p.n.dot(d)).norm());
    }
    // A compact point or nearly collinear support is not a plane.
    if(l(1)<0.01 || l(0)>0.03*l(1)) p.radius=0;
    return p;
}
inline std::vector<std::size_t> inliers(const std::vector<V3>& xyz,
        const std::vector<std::size_t>& remaining,const V3& n,const V3& c) {
    std::vector<std::size_t> ids;
    for(auto i:remaining) if(std::abs(n.dot(xyz[i]-c))<inlier_distance) ids.push_back(i);
    return ids;
}
inline std::vector<Plane> extract(const std::vector<V3>& xyz,std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::size_t> remaining;
    for(std::size_t i=0;i<xyz.size();++i) if(xyz[i].allFinite()) remaining.push_back(i);
    std::vector<Plane> out;
    while(remaining.size()>=min_support && out.size()<5) {
        std::uniform_int_distribution<std::size_t> pick(0,remaining.size()-1);
        std::vector<std::size_t> best;
        for(int k=0;k<128;++k) {
            const auto a=remaining[pick(rng)],b=remaining[pick(rng)],c=remaining[pick(rng)];
            const V3 cross=(xyz[b]-xyz[a]).cross(xyz[c]-xyz[a]);
            if(cross.norm()<1e-5) continue;
            const auto ids=inliers(xyz,remaining,cross.normalized(),xyz[a]);
            if(ids.size()>best.size()) best=ids;
        }
        if(best.size()<min_support) break;
        Plane p=fit_plane(xyz,best);
        auto ids=inliers(xyz,remaining,p.n,p.center);
        if(ids.size()<min_support) break;
        p=fit_plane(xyz,ids);
        if(p.radius<=0 || p.rms>inlier_distance) break;
        out.push_back(p);
        std::set<std::size_t> used(ids.begin(),ids.end());
        remaining.erase(std::remove_if(remaining.begin(),remaining.end(),
            [&](std::size_t i){return used.count(i)!=0;}),remaining.end());
    }
    return out;
}
inline Plane transform(const Plane& local,const Pose& pose) {
    Plane p=local;
    p.n=pose.R*local.n; p.center=pose.R*local.center+pose.t;
    p.normal_cov=pose.R*local.normal_cov*pose.R.transpose();
    return p;
}
inline double angle(const V3& a,const V3& b) {
    return std::acos(std::clamp(std::abs(a.dot(b)),0.0,1.0));
}
inline double association_cost(const Plane& a,const Plane& b) {
    const double theta=angle(a.n,b.n);
    const V3 d=b.center-a.center;
    const double offset=std::max(std::abs(a.n.dot(d)),std::abs(b.n.dot(d)));
    const double tangent=(d-a.n*a.n.dot(d)).norm();
    const double reach=std::min(2.5,a.radius+b.radius+0.25);
    if(theta>8*deg || offset>0.18 || tangent>reach || reach<=0)
        return std::numeric_limits<double>::infinity();
    return theta/(8*deg)+offset/0.18+tangent/reach;
}
struct Track { int id, first, last; Plane latest; };
struct Association { int id; int previous_frame; };
class Tracker {
    int next_id=1, last_frame=-1;
    std::vector<Track> active;
public:
    std::vector<Association> update(int frame,const std::vector<Plane>& observations,
                                    const Pose& prior) {
        check(frame>last_frame,"nonmonotone frames"); last_frame=frame;
        active.erase(std::remove_if(active.begin(),active.end(),[&](const Track& t){
            return frame-t.last>max_gap || frame-t.first>=max_age;
        }),active.end());
        std::vector<Plane> world;
        for(const auto& p:observations) world.push_back(transform(p,prior));
        struct Candidate { double cost; std::size_t track, observation; };
        std::vector<Candidate> candidates;
        for(std::size_t i=0;i<active.size();++i) for(std::size_t j=0;j<world.size();++j) {
            const double cost=association_cost(active[i].latest,world[j]);
            if(std::isfinite(cost)) candidates.push_back({cost,i,j});
        }
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){
            if(a.cost!=b.cost) return a.cost<b.cost;
            if(a.track!=b.track) return a.track<b.track;
            return a.observation<b.observation;
        });
        std::vector<Association> result(world.size(),{-1,-1});
        std::vector<bool> matched(active.size(),false);
        for(const auto& c:candidates) {
            if(matched[c.track] || result[c.observation].id>=0) continue;
            auto& t=active[c.track];
            result[c.observation]={t.id,t.last};
            matched[c.track]=true;
            // Do not fuse correlated world observations or shrink uncertainty.
            t.latest=world[c.observation]; t.last=frame;
        }
        for(std::size_t j=0;j<world.size();++j) {
            if(result[j].id>=0 || active.size()>=max_tracks) continue;
            const int id=next_id++;
            active.push_back({id,frame,frame,world[j]});
            result[j]={id,-1};
        }
        check(active.size()<=max_tracks,"track budget");
        std::set<int> unique;
        for(const auto& r:result) if(r.id>=0) check(unique.insert(r.id).second,"duplicate assignment");
        return result;
    }
    std::size_t size() const { return active.size(); }
};


} // namespace structural_research
