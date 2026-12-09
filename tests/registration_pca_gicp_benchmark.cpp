#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using V6 = Eigen::Matrix<double, 6, 1>;
using M6 = Eigen::Matrix<double, 6, 6>;
using J36 = Eigen::Matrix<double, 3, 6>;
constexpr double pi = 3.14159265358979323846;
constexpr double length_scale = 10.0;

struct Pose { M3 R = M3::Identity(); V3 t = V3::Zero(); };
struct Point { V3 p, n; M3 cov = M3::Identity(); double quality = 0.0; };
struct Surface { V3 c, u, v; double width, height; };
struct Scene { std::string name; std::vector<Surface> surfaces; };
struct Linearization {
    M6 H = M6::Zero();
    V6 g = V6::Zero();
    double cost = 0;
    int count = 0;
};

enum class Method { plane, point, gicp, guarded_plane };
constexpr double guard_relative_threshold = 1e-4;
const char* name(Method m) {
    if(m==Method::plane) return "point_to_plane_pca";
    if(m==Method::guarded_plane) return "point_to_plane_guarded";
    if(m==Method::point) return "point_to_point";
    return "gicp_pca";
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
M3 skew(const V3& x) {
    M3 m;
    m << 0,-x.z(),x.y(), x.z(),0,-x.x(), -x.y(),x.x(),0;
    return m;
}
M3 exp(const V3& x) {
    const double a = x.norm();
    if (a < 1e-15) return M3::Identity();
    return Eigen::AngleAxisd(a, x/a).toRotationMatrix();
}
V3 log(const M3& r) {
    const Eigen::AngleAxisd aa(r);
    return aa.angle()*aa.axis();
}
J36 jacobian(const V3& rotated) {
    J36 j;
    j.leftCols<3>() = -skew(rotated)/length_scale;
    j.rightCols<3>() = M3::Identity();
    return j;
}
Pose update(Pose p, const V6& d) {
    p.R = exp(d.head<3>()/length_scale)*p.R;
    p.t += d.tail<3>();
    return p;
}

constexpr int neighbors = 12;
constexpr double epsilon = 0.01;
constexpr double metric_scale = 0.04;

// Inputs here contain coordinates only. No generator surface labels or normals.
std::vector<Point> estimate_geometry(const std::vector<V3>& xyz) {
    require(xyz.size()>neighbors,"too few points for PCA");
    std::vector<Point> result;
    result.reserve(xyz.size());
    std::vector<std::pair<double,std::size_t>> distances;
    distances.reserve(xyz.size()-1);
    for(std::size_t i=0;i<xyz.size();++i) {
        distances.clear();
        for(std::size_t j=0;j<xyz.size();++j)
            if(i!=j) distances.emplace_back((xyz[i]-xyz[j]).squaredNorm(),j);
        std::partial_sort(distances.begin(),distances.begin()+neighbors,distances.end());
        V3 mean=V3::Zero();
        for(int k=0;k<neighbors;++k) mean+=xyz[distances[k].second];
        mean/=neighbors;
        M3 c=M3::Zero();
        for(int k=0;k<neighbors;++k) {
            const V3 d=xyz[distances[k].second]-mean;
            c.noalias()+=d*d.transpose();
        }
        c/=neighbors;
        const Eigen::SelfAdjointEigenSolver<M3> es(c);
        require(es.info()==Eigen::Success && es.eigenvalues().allFinite(),"PCA failed");
        const V3 lambda=es.eigenvalues();
        require(lambda(2)>1e-12 && lambda(0)>-1e-10,"invalid local covariance");
        const V3 n=es.eigenvectors().col(0);
        // GICP plane model: tangential variances are equal and normal variance
        // is smaller. This is a regularized metric, not calibrated sensor noise.
        const M3 cov=metric_scale*(M3::Identity()+(epsilon-1)*n*n.transpose());
        const double quality=(lambda(1)-lambda(0))/lambda(2);
        result.push_back({xyz[i],n,cov,quality});
    }
    return result;
}
struct Cloud {
    std::vector<V3> xyz;
    std::vector<V3> truth_normals; // Used solely by post-estimation diagnostics.
};
Cloud make_map(const Scene& scene,int density,std::uint32_t seed,bool jitter,double noise_std) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> shift(-0.4,0.4);
    std::normal_distribution<double> noise(0,noise_std>0?noise_std:1.0);
    Cloud cloud;
    for(const auto& s:scene.surfaces) {
        const V3 n=s.u.cross(s.v).normalized();
        for(int i=0;i<density;++i) for(int j=0;j<density;++j) {
            const double a=(i+0.5+(jitter?shift(rng):0.0))/density-0.5;
            const double b=(j+0.5+(jitter?shift(rng):0.0))/density-0.5;
            const V3 e=noise_std>0?V3(noise(rng),noise(rng),noise(rng)):V3::Zero().eval();
            cloud.xyz.push_back(s.c+s.u*(a*s.width)+s.v*(b*s.height)+e);
            cloud.truth_normals.push_back(n);
        }
    }
    return cloud;
}
Cloud make_scan(const Scene& scene,const Pose& truth,std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniform(-0.42,0.42);
    std::normal_distribution<double> noise(0,0.01);
    Cloud cloud;
    for(const auto& s:scene.surfaces) {
        const V3 n=s.u.cross(s.v).normalized();
        for(int i=0;i<96;++i) {
            const double a=uniform(rng),b=uniform(rng);
            const V3 q=s.c+s.u*(a*s.width)+s.v*(b*s.height);
            cloud.xyz.push_back(truth.R.transpose()*(q-truth.t)+V3(noise(rng),noise(rng),noise(rng)));
            cloud.truth_normals.push_back(truth.R.transpose()*n);
        }
    }
    return cloud;
}
double median(std::vector<double> v) {
    require(!v.empty(),"empty median");
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2]+v[v.size()/2])*0.5;
}
double normal_error(const std::vector<Point>& points,const Cloud& cloud) {
    require(points.size()==cloud.truth_normals.size(),"normal count mismatch");
    std::vector<double> errors;
    for(std::size_t i=0;i<points.size();++i)
        errors.push_back(std::acos(std::clamp(std::abs(points[i].n.dot(cloud.truth_normals[i])),0.0,1.0))*180/pi);
    return median(errors);
}
Linearization linearize(const std::vector<Point>& scan,const std::vector<Point>& map,
                        const Pose& pose,Method method,bool paired=false) {
    require(!paired || scan.size()==map.size(),"paired size mismatch");
    Linearization l;
    for(std::size_t i=0;i<scan.size();++i) {
        const auto& p=scan[i];
        const V3 rotated=pose.R*p.p;
        const V3 world=rotated+pose.t;
        const Point* q=nullptr;
        if(paired) q=&map[i];
        else {
            double best=1.5*1.5;
            for(const auto& candidate:map) {
                const double dist=(world-candidate.p).squaredNorm();
                if(dist<best) { best=dist;q=&candidate; }
            }
        }
        if(!q) continue;
        const V3 r=world-q->p;
        const J36 j=jacobian(rotated);
        M3 w=M3::Identity();
        if(method==Method::plane || method==Method::guarded_plane) w=q->n*q->n.transpose();
        if(method==Method::gicp) {
            const M3 cov=q->cov+pose.R*p.cov*pose.R.transpose();
            // The covariance and correspondences are frozen within one GN step.
            const Eigen::LDLT<M3> ldlt(cov);
            require(ldlt.info()==Eigen::Success && ldlt.isPositive(),"invalid GICP metric");
            w=ldlt.solve(M3::Identity());
        }
        l.H.noalias()+=j.transpose()*w*j;
        l.g.noalias()+=j.transpose()*w*r;
        l.cost+=r.dot(w*r);
        ++l.count;
    }
    return l;
}
struct Spectrum { M6 vectors; V6 values; int rank; };
Spectrum spectrum(const M6& h) {
    Eigen::SelfAdjointEigenSolver<M6> es((h+h.transpose())*0.5);
    require(es.info()==Eigen::Success,"eigensolver failed");
    const V6 values=es.eigenvalues();
    const double threshold=std::max(1e-12,values.maxCoeff()*1e-10);
    require(values.minCoeff()>=-threshold,"non-PSD information");
    return {es.eigenvectors(),values,static_cast<int>((values.array()>threshold).count())};
}
V6 solve(const M6& h,const V6& g,double relative_threshold=1e-10) {
    const auto s=spectrum(h);
    V6 inv=V6::Zero();
    const double threshold=std::max(1e-12,s.values.maxCoeff()*relative_threshold);
    for(int i=0;i<6;++i) if(s.values(i)>threshold) inv(i)=1/s.values(i);
    return -s.vectors*inv.asDiagonal()*s.vectors.transpose()*g;
}
// Information about world-Z rotation after eliminating all five other coordinates.
double yaw_information(const M6& h,int count) {
    M6 nuisance=h;
    nuisance.row(2).setZero(); nuisance.col(2).setZero();
    V6 coupling=h.col(2); coupling(2)=0;
    const double value=h(2,2)+coupling.dot(solve(nuisance,coupling));
    require(value>=-1e-8*std::max(1.0,h(2,2)),"negative Schur information");
    return std::max(0.0,value)*length_scale*length_scale/std::max(1,count);
}

struct Fit { Pose pose; int iterations; const char* status; };
Fit fit(const std::vector<Point>& scan,const std::vector<Point>& map,Pose p,Method method,bool paired=false) {
    int it=0;
    const char* status="iteration_limit";
    for(;it<12;++it) {
        const auto l=linearize(scan,map,p,method,paired);
        if(l.count<6) { status="lost_correspondences"; break; }
        const V6 delta=solve(l.H,l.g,method==Method::guarded_plane?guard_relative_threshold:1e-10);
        require(delta.allFinite(),"nonfinite update");
        p=update(p,delta);
        if(delta.norm()<1e-9) { ++it;status="small_step";break; }
    }
    if(linearize(scan,map,p,method,paired).count<6) status="lost_correspondences";
    return {p,it,status};
}
int main() try {
    const V3 ex=V3::UnitX(),ey=V3::UnitY(),ez=V3::UnitZ();
    const Surface ground{V3::Zero(),ex,ey,20,20};
    const Surface narrow{V3(0,5,2),ex,ez,0.5,3};
    const Surface wide{V3(0,5,2),ex,ez,20,3};
    const Surface oblique{V3(5,0,2),V3(0.5,std::sqrt(0.75),0),ez,12,3};
    const std::vector<Scene> scenes{
        {"ground",{ground}}, {"narrow_wall",{narrow}}, {"wide_wall",{wide}},
        {"oblique_corner",{ground,wide,oblique}}
    };
    const Pose truth{exp(V3(0.02,-0.01,0.12)),V3(0.3,-0.2,0.1)};
    const Pose initial{exp(V3(0.004,-0.003,5*pi/180))*truth.R,
                       truth.t+V3(0.3,-0.2,0.1)};
    // PCA control: exact plane and rigid transformation of the same neighborhood.
    const auto flat=make_map(scenes[0],12,1,false,0);
    const auto geom=estimate_geometry(flat.xyz);
    std::vector<V3> rotated;
    for(const auto& p:flat.xyz) rotated.push_back(truth.R.transpose()*(p-truth.t));
    const auto transformed=estimate_geometry(rotated);
    require(normal_error(geom,flat)<1e-5,"PCA exact plane normal");
    for(std::size_t i=0;i<geom.size();++i) {
        require((geom[i].cov-truth.R*transformed[i].cov*truth.R.transpose()).norm()<1e-9,
                "PCA covariance equivariance");
        const Eigen::SelfAdjointEigenSolver<M3> es(geom[i].cov);
        require(std::abs(es.eigenvalues()(0)-metric_scale*epsilon)<1e-10 &&
                std::abs(es.eigenvalues()(2)-metric_scale)<1e-10,"regularization spectrum");
    }
    const auto gl=linearize(geom,geom,Pose{},Method::plane,true);
    require(spectrum(gl.H).rank==3 && yaw_information(gl.H,gl.count)<1e-10,"ground gauge control");
    // All estimators must recover a small exact paired transform in a full-rank scene.
    const auto exact=make_map(scenes.back(),12,2,true,0);
    const auto target=estimate_geometry(exact.xyz);
    std::vector<V3> source;
    for(const auto& p:exact.xyz) source.push_back(truth.R.transpose()*(p-truth.t));
    const auto scan_exact=estimate_geometry(source);
    for(auto method:{Method::plane,Method::point,Method::gicp}) {
        const auto f=fit(scan_exact,target,initial,method,true).pose;
        require((f.t-truth.t).norm()<1e-7 &&
                log(f.R*truth.R.transpose()).norm()<1e-7,"paired positive control");
    }
    // A weak numerical direction must not generate a huge GN correction.
    M6 synthetic=M6::Identity();
    synthetic(2,2)=1e-6;
    V6 gradient=V6::Zero();
    gradient(2)=1e-3; gradient(3)=0.1;
    const auto raw_delta=solve(synthetic,gradient);
    const auto guarded_delta=solve(synthetic,gradient,guard_relative_threshold);
    require(std::abs(raw_delta(2)+1000)<1e-8 &&
            std::abs(guarded_delta(2))<1e-12 &&
            std::abs(guarded_delta(3)+0.1)<1e-12,"spectral guard control");
    // A failed association is a measurable outcome, never a successful fit.
    Pose far=initial; far.t+=V3(100,100,100);
    const auto lost=fit(scan_exact,target,far,Method::plane);
    require(std::string(lost.status)=="lost_correspondences" &&
            lost.iterations==0,"association loss control");
    const auto good=fit(scan_exact,target,initial,Method::guarded_plane,true);
    require((good.pose.t-truth.t).norm()<1e-7 &&
            log(good.pose.R*truth.R.transpose()).norm()<1e-7,"guarded positive control");
    std::cout<<std::setprecision(10);
    std::cout<<"scene,seed,density,layout,method,rank,initial_yaw_deg,final_yaw_deg,rotation_deg,position_m,matched,total,yaw_information,map_normal_deg,scan_normal_deg,iterations,layout_yaw_delta_deg,layout_position_delta_m,status,effective_rank\n";
    int cases=0, lost_cases=0;
    for(const auto& scene:scenes) for(std::uint32_t seed:{2711u,2712u}) {
        const auto raw=make_scan(scene,truth,seed);
        const auto scan=estimate_geometry(raw.xyz);
        const double sn=normal_error(scan,raw);
        for(int density:{12,20}) {
            // Identical scan/initial pose for both map discretizations.
            const auto grid=make_map(scene,density,seed+1000,false,0.005);
            const auto jitter=make_map(scene,density,seed+1000,true,0.005);
            const auto map0=estimate_geometry(grid.xyz);
            const auto map1=estimate_geometry(jitter.xyz);
            const double mn0=normal_error(map0,grid),mn1=normal_error(map1,jitter);
            for(auto method:{Method::plane,Method::point,Method::gicp,Method::guarded_plane}) {
                const auto f0=fit(scan,map0,initial,method);
                const auto f1=fit(scan,map1,initial,method);
                const double layout_yaw=std::abs(log(f1.pose.R*f0.pose.R.transpose()).z())*180/pi;
                const double layout_position=(f1.pose.t-f0.pose.t).norm();
                for(int layout=0;layout<2;++layout) {
                    const auto& f=layout==0?f0:f1;
                    const auto& map=layout==0?map0:map1;
                    const auto l=linearize(scan,map,f.pose,method);
                    const V3 e=log(f.pose.R*truth.R.transpose())*180/pi;
                    const double pos=(f.pose.t-truth.t).norm();
                    require(e.allFinite() && std::isfinite(pos),"nonfinite registration result");
                    const bool lost_fit=std::string(f.status)=="lost_correspondences";
                    require(lost_fit==(l.count<6),"association status inconsistent");
                    if(lost_fit) ++lost_cases;
                    const auto spec=spectrum(l.H);
                    const double cutoff=std::max(1e-12,spec.values.maxCoeff()*
                        (method==Method::guarded_plane?guard_relative_threshold:1e-10));
                    const auto effective_rank=(spec.values.array()>cutoff).count();
                    const double info=lost_fit?std::numeric_limits<double>::quiet_NaN():yaw_information(l.H,l.count);
                    std::cout<<scene.name<<','<<seed<<','<<density<<','<<(layout==0?"grid":"jitter")<<','
                             <<name(method)<<','<<spectrum(l.H).rank<<",5,"<<e.z()<<','<<e.norm()<<','
                             <<pos<<','<<l.count<<','<<scan.size()<<','<<info<<','
                             <<(layout==0?mn0:mn1)<<','<<sn<<','<<f.iterations<<','<<layout_yaw<<','<<layout_position<<','<<f.status<<','<<effective_rank<<'\n';
                    ++cases;
                }
            }
        }
    }
    require(cases==128,"case count mismatch");
    std::cout<<"PASS: PCA and guard controls; "<<cases<<" recorded registration cases; "
             <<lost_cases<<" lost correspondences (not successful registrations)\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
}
