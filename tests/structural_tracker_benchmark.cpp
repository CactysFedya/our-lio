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

using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
constexpr double pi=3.14159265358979323846;
constexpr double deg=pi/180.0;
constexpr double inlier_distance=0.045;
constexpr int min_support=45;
constexpr int max_tracks=10;
constexpr int max_gap=2;
constexpr int max_age=10;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct Pose { M3 R=M3::Identity(); V3 t=V3::Zero(); };
struct Plane {
    V3 n=V3::UnitZ(), center=V3::Zero();
    M3 normal_cov=M3::Zero();
    double radius=0, rms=0, offset_variance=0;
    std::vector<std::size_t> support;
};
Plane fit_plane(const std::vector<V3>& xyz,const std::vector<std::size_t>& ids) {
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
std::vector<std::size_t> inliers(const std::vector<V3>& xyz,
        const std::vector<std::size_t>& remaining,const V3& n,const V3& c) {
    std::vector<std::size_t> ids;
    for(auto i:remaining) if(std::abs(n.dot(xyz[i]-c))<inlier_distance) ids.push_back(i);
    return ids;
}
std::vector<Plane> extract(const std::vector<V3>& xyz,std::uint32_t seed) {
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
Plane transform(const Plane& local,const Pose& pose) {
    Plane p=local;
    p.n=pose.R*local.n; p.center=pose.R*local.center+pose.t;
    p.normal_cov=pose.R*local.normal_cov*pose.R.transpose();
    return p;
}
double angle(const V3& a,const V3& b) {
    return std::acos(std::clamp(std::abs(a.dot(b)),0.0,1.0));
}
double association_cost(const Plane& a,const Plane& b) {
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

struct Surface { int label; V3 c,u,v; double width,height; };
struct Frame {
    std::vector<V3> xyz;
    std::vector<int> labels;
    std::map<int,V3> normals;
    Pose truth,prior;
};
Frame make_frame(int frame,int scenario,std::uint32_t seed) {
    const V3 ex=V3::UnitX(),ey=V3::UnitY(),ez=V3::UnitZ();
    const double a=35*deg;
    const V3 u(std::cos(a),std::sin(a),0);
    std::vector<Surface> surfaces{{1,V3(0,0,0),ex,ey,4,4},
        {2,V3(0,3,1.6),ex,ez,3.8,2.4},
        {3,V3(0,4.2,1.6),ex,ez,3.8,2.4},
        {4,V3(4,-2,1.6),u,ez,3.2,2.4}};
    if(scenario==2) {
        if(frame>=5 && frame<=8)
            surfaces.erase(std::remove_if(surfaces.begin(),surfaces.end(),
                [](const auto& s){return s.label==2;}),surfaces.end());
        if(frame>=3 && frame<=12)
            surfaces.push_back({100+frame,V3(-4,-3+0.45*(frame-3),1.4),ex,ez,2.4,2.0});
    }
    Frame f;
    f.truth.R=Eigen::AngleAxisd((12+frame*1.1)*deg,ez).toRotationMatrix();
    f.truth.t=V3(-0.4+0.07*frame,-0.2+0.025*frame,1.2);
    f.prior.R=Eigen::AngleAxisd(0.35*deg*std::sin(0.8*frame),ez).toRotationMatrix()*f.truth.R;
    f.prior.t=f.truth.t+V3(0.025*std::sin(frame),0.025*std::cos(frame),0.015);
    std::mt19937 rng(seed+7919*frame+131*scenario);
    std::uniform_real_distribution<double> unif(-0.5,0.5),outlier(-6,6);
    std::normal_distribution<double> noise(0,scenario==0?0.008:0.015);
    for(const auto& s:surfaces) {
        const V3 n=s.u.cross(s.v).normalized();
        f.normals.emplace(s.label,f.truth.R.transpose()*n);
        for(int i=0;i<76;++i) {
            const double a0=unif(rng),b0=unif(rng);
            const V3 p=s.c+s.u*(a0*s.width+0.04*frame)+s.v*(b0*s.height);
            f.xyz.push_back(f.truth.R.transpose()*(p-f.truth.t)+V3(noise(rng),noise(rng),noise(rng)));
            f.labels.push_back(s.label);
        }
    }
    for(int i=0;i<24;++i) {
        f.xyz.push_back(V3(outlier(rng),outlier(rng),outlier(rng)));
        f.labels.push_back(-1);
    }
    std::vector<std::size_t> order(f.xyz.size());
    for(std::size_t i=0;i<order.size();++i) order[i]=i;
    std::shuffle(order.begin(),order.end(),rng);
    const auto xyz=f.xyz; const auto labels=f.labels;
    for(std::size_t i=0;i<order.size();++i) {
        f.xyz[i]=xyz[order[i]];f.labels[i]=labels[order[i]];
    }
    return f;
}
int dominant(const Plane& p,const Frame& f) {
    std::map<int,int> counts;
    for(auto i:p.support) ++counts[f.labels.at(i)];
    for(const auto& [label,n]:counts)
        if(label>=0 && 10*n>=8*static_cast<int>(p.support.size())) return label;
    return -1;
}
double median(std::vector<double> x) {
    if(x.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(x.begin(),x.end());return (x[(x.size()-1)/2]+x[x.size()/2])*0.5;
}
int main() try {
    Plane p; p.n=V3::UnitY(); p.radius=1.0;
    Plane flipped=p; flipped.n=-p.n;
    check(association_cost(p,flipped)<1e-9,"normal sign ambiguity");
    Plane parallel=p;parallel.center.y()=0.5;
    check(!std::isfinite(association_cost(p,parallel)),"parallel separation");
    Plane disjoint=p;disjoint.center.x()=5;
    check(!std::isfinite(association_cost(p,disjoint)),"disjoint support");
    Tracker t;
    const int id=t.update(0,{p},Pose{})[0].id;
    check(id>0 && t.update(1,{flipped},Pose{})[0].id==id,"same plane");
    const auto split=t.update(2,{p,p},Pose{});
    check(split[0].id!=split[1].id,"one-to-one");
    check(t.update(5,{p},Pose{})[0].id!=id,"gap expiration");
    Tracker lifetime;
    const int first=lifetime.update(0,{p},Pose{})[0].id;
    for(int i=1;i<max_age;++i)
        check(lifetime.update(i,{p},Pose{})[0].id==first,"premature expiration");
    check(lifetime.update(max_age,{p},Pose{})[0].id!=first,"age expiration");
    Tracker capacity;
    check(capacity.update(0,std::vector<Plane>(max_tracks+3,p),Pose{}).back().id==-1 &&
          capacity.size()==max_tracks,"bounded capacity");
    // Coordinate-only exact plane extraction and covariance control.
    std::vector<V3> flat;
    for(int i=0;i<12;++i) for(int j=0;j<10;++j) flat.emplace_back(i*0.2,j*0.2,0);
    const auto planes=extract(flat,42);
    check(planes.size()==1 && planes[0].support.size()==flat.size() &&
        angle(planes[0].n,V3::UnitZ())<1e-7 &&
        planes[0].normal_cov.norm()<1e-10,"exact plane extraction");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,frames,observations,pure_observations,known_links,correct_links,false_links,unknown_links,unassigned,adjacent_pairs,same_id_pairs,median_normal_deg,median_rms_m,max_active\n";
    int cases=0;
    for(int scenario=0;scenario<3;++scenario) for(std::uint32_t seed:{2751u,2752u}) {
        Tracker tracker;
        std::map<int,int> previous_label, previous_frame_labels;
        int obs=0,pure=0,correct=0,bad=0,unknown=0,unassigned=0,adjacent=0,continuous=0;
        std::size_t peak=0;
        std::vector<double> angles,rms;
        for(int frame=0;frame<18;++frame) {
            const auto f=make_frame(frame,scenario,seed);
            const auto extracted=extract(f.xyz,seed+frame);
            const auto links=tracker.update(frame,extracted,f.prior);
            peak=std::max(peak,tracker.size());
            std::map<int,int> current_labels;
            for(std::size_t i=0;i<extracted.size();++i) {
                const auto& p=extracted[i];const auto& link=links[i];
                check(p.n.allFinite() && p.center.allFinite() && p.normal_cov.allFinite(),"nonfinite plane");
                const Eigen::SelfAdjointEigenSolver<M3> eig(p.normal_cov);
                check(eig.info()==Eigen::Success && eig.eigenvalues().minCoeff()>-1e-10,"normal covariance PSD");
                ++obs; rms.push_back(p.rms);
                const int label=dominant(p,f);
                if(label>=0) {
                    ++pure; angles.push_back(angle(p.n,f.normals.at(label))/deg);
                    if(!current_labels.count(label)) current_labels[label]=link.id;
                    else current_labels[label]=-1;
                }
                if(link.id<0) {++unassigned;continue;}
                if(link.previous_frame>=0) {
                    check(previous_label.count(link.id)!=0,"missing evaluation record");
                    const int old=previous_label.at(link.id);
                    if(old<0 || label<0) ++unknown;
                    else if(old==label) ++correct;
                    else ++bad;
                }
                previous_label[link.id]=label;
            }
            for(const auto& [label,id0]:previous_frame_labels) {
                if(label>=100 || !current_labels.count(label) || id0<0 || current_labels[label]<0) continue;
                ++adjacent;if(id0==current_labels[label]) ++continuous;
            }
            previous_frame_labels=current_labels;
        }
        check(obs>0 && pure>0 && correct+bad>0,"empty synthetic experiment");
        std::cout<<scenario<<','<<seed<<",18,"<<obs<<','<<pure<<','<<correct+bad<<','
                 <<correct<<','<<bad<<','<<unknown<<','<<unassigned<<','<<adjacent<<','<<continuous<<','
                 <<median(angles)<<','<<median(rms)<<','<<peak<<'\n';
        ++cases;
    }
    check(cases==6,"case count");
    std::cout<<"PASS: extraction, sign, separation, one-to-one, expiry and capacity controls; "
             <<cases<<" tracking sequences\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;
}
