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
struct Point { V3 p, n; M3 cov = M3::Identity(); double quality = 0.0; M3 normal_cov = M3::Zero(); };
struct Surface { V3 c, u, v; double width, height; };
struct Scene { std::string name; std::vector<Surface> surfaces; };
struct Linearization {
    M6 H = M6::Zero();
    V6 g = V6::Zero();
    double cost = 0;
    int count = 0;
};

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
        // First-order PCA eigenvector uncertainty under independent local samples.
        // Overlap and map pose correlations are deliberately not modeled here.
        M3 normal_cov=M3::Zero();
        for(int k=1;k<3;++k) {
            const double gap=std::max(lambda(k)-lambda(0),1e-12);
            const double variance=std::clamp(std::max(0.0,lambda(0))*lambda(k)/
                (neighbors*gap*gap),0.0,1.0);
            const V3 tangent=es.eigenvectors().col(k);
            normal_cov.noalias()+=variance*tangent*tangent.transpose();
        }
        result.push_back({xyz[i],n,cov,quality,normal_cov});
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


constexpr double fixed_threshold=1e-4;
constexpr double noise_ratio=9.0;
constexpr int budget=32;
enum class Method { raw, fixed, adaptive, uniform, informative };
const char* name(Method m) {
    switch(m) {
        case Method::raw:return "raw";
        case Method::fixed:return "fixed";
        case Method::adaptive:return "adaptive";
        case Method::uniform:return "adaptive_uniform32";
        case Method::informative:return "adaptive_information32";
    }
    throw std::runtime_error("unknown method");
}
struct Row { V6 j; M6 noise; double residual; };
std::vector<Row> associate(const std::vector<Point>& scan,const std::vector<Point>& map,
                           const Pose& pose,bool paired=false) {
    require(!paired || scan.size()==map.size(),"paired mismatch");
    std::vector<Row> rows;
    for(std::size_t i=0;i<scan.size();++i) {
        const V3 rotated=pose.R*scan[i].p, world=rotated+pose.t;
        const Point* q=nullptr;
        if(paired) q=&map[i];
        else {
            double best=1.5*1.5;
            for(const auto& candidate:map) {
                const double dist=(world-candidate.p).squaredNorm();
                if(dist<best) {best=dist;q=&candidate;}
            }
        }
        if(!q) continue;
        const auto j=jacobian(rotated);
        rows.push_back({j.transpose()*q->n,
            j.transpose()*q->normal_cov*j,q->n.dot(world-q->p)});
    }
    return rows;
}
struct Info { M6 H=M6::Zero(), B=M6::Zero(); V6 g=V6::Zero(); int count=0; };
Info accumulate(const std::vector<Row>& rows,Method method) {
    Info info;
    std::vector<std::size_t> chosen;
    const auto n=rows.size();
    if(method==Method::uniform && n>budget) {
        for(int i=0;i<budget;++i) chosen.push_back((2*i+1)*n/(2*budget));
    } else if(method==Method::informative && n>budget) {
        // Greedy D-optimal design on scaled nominal Jacobians.
        // A regularizer enables selection from rank-deficient candidate sets.
        M6 inverse=100.0*M6::Identity();
        std::vector<bool> used(n,false);
        for(int k=0;k<budget;++k) {
            double best=-1;
            std::size_t idx=n;
            for(std::size_t i=0;i<n;++i) if(!used[i]) {
                const double score=rows[i].j.dot(inverse*rows[i].j);
                if(score>best) {best=score;idx=i;}
            }
            require(idx<n && best>=0,"selection failed");
            chosen.push_back(idx);used[idx]=true;
            const V6 v=inverse*rows[idx].j;
            inverse.noalias()-=v*v.transpose()/(1+best);
        }
    } else {
        for(std::size_t i=0;i<n;++i) chosen.push_back(i);
    }
    for(auto i:chosen) {
        const auto& row=rows[i];
        info.H.noalias()+=row.j*row.j.transpose();
        info.B+=row.noise;
        info.g.noalias()+=row.j*row.residual;
        ++info.count;
    }
    return info;
}
struct Step { V6 delta=V6::Zero(); int rank=0; };
Step step(const Info& info,Method method) {
    const auto spec=spectrum(info.H);
    const double numerical=std::max(1e-12,spec.values.maxCoeff()*1e-10);
    Step out;
    for(int k=0;k<6;++k) {
        const double h=spec.values(k);
        const V6 u=spec.vectors.col(k);
        double cutoff=numerical;
        if(method==Method::fixed) cutoff=std::max(cutoff,fixed_threshold*spec.values.maxCoeff());
        else if(method!=Method::raw) cutoff=std::max(cutoff,noise_ratio*std::max(0.0,u.dot(info.B*u)));
        if(h<=cutoff) continue;
        out.delta.noalias()-=u*(u.dot(info.g)/h);
        ++out.rank;
    }
    return out;
}
struct Fit { Pose pose; int iterations; const char* status; int matched; int selected; int rank; };
Fit fit(const std::vector<Point>& scan,const std::vector<Point>& map,Pose p,Method method,bool paired=false) {
    int it=0;
    const char* status="iteration_limit";
    for(;it<12;++it) {
        const auto rows=associate(scan,map,p,paired);
        if(rows.size()<6) {status="lost_correspondences";break;}
        const auto info=accumulate(rows,method);
        const auto correction=step(info,method);
        require(correction.delta.allFinite(),"nonfinite step");
        if(correction.rank==0) {status="no_supported_direction";break;}
        p=update(p,correction.delta);
        if(correction.delta.norm()<1e-9) {++it;status="small_step";break;}
    }
    const auto rows=associate(scan,map,p,paired);
    const auto info=accumulate(rows,method);
    const int rank=step(info,method).rank;
    if(rows.size()<6) status="lost_correspondences";
    else if(rank==0) status="no_supported_direction";
    return {p,it,status,static_cast<int>(rows.size()),info.count,rank};
}
int main() try {
    const V3 ex=V3::UnitX(),ey=V3::UnitY(),ez=V3::UnitZ();
    const Surface ground{V3::Zero(),ex,ey,24,16};
    const Surface narrow{V3(8,5,2),ex,ez,0.8,3};
    const Surface wide{V3(0,6,2),ex,ez,14,4};
    const double angle=35*pi/180;
    const Surface oblique{V3(5,0,2),V3(std::cos(angle),std::sin(angle),0),ez,12,4};
    const std::vector<Scene> scenes{
        {"ground24",{ground}}, {"offset_wall",{narrow}}, {"facade14",{wide}},
        {"corner35",{ground,wide,oblique}}
    };
    const Pose truth{exp(V3(0.03,-0.02,0.17)),V3(0.4,-0.3,0.15)};
    const Pose initial{exp(V3(0.004,-0.003,4*pi/180))*truth.R,truth.t+V3(0.25,-0.18,0.09)};
    const std::vector<Method> methods{Method::raw,Method::fixed,Method::adaptive,Method::uniform,Method::informative};
    // Same weak nominal eigenvalue; two different uncertainty levels.
    Info synthetic;
    synthetic.H=M6::Identity();
    synthetic.H(2,2)=1e-5;
    synthetic.g(2)=1e-5;
    synthetic.g(3)=0.1;
    synthetic.B(2,2)=1e-5;
    const auto uncertain=step(synthetic,Method::adaptive);
    require(uncertain.rank==5 && std::abs(uncertain.delta(2))<1e-12 &&
            std::abs(uncertain.delta(3)+0.1)<1e-12,"uncertain mode control");
    synthetic.B(2,2)=1e-8;
    const auto reliable=step(synthetic,Method::adaptive);
    require(reliable.rank==6 && std::abs(reliable.delta(2)+1)<1e-9 &&
            step(synthetic,Method::fixed).rank==5,"reliable weak mode control");
    // Coordinate rotation of the scaled tangent basis must preserve the step.
    M6 basis=M6::Identity();
    basis.topLeftCorner<3,3>()=exp(V3(0.3,-0.2,0.4));
    basis.bottomRightCorner<3,3>()=basis.topLeftCorner<3,3>();
    Info changed;
    changed.H=basis*synthetic.H*basis.transpose();
    changed.B=basis*synthetic.B*basis.transpose();
    changed.g=basis*synthetic.g;
    require((step(changed,Method::adaptive).delta-basis*reliable.delta).norm()<1e-8,
            "basis equivariance control");
    const auto flat=make_map(scenes[0],14,1,false,0);
    const auto map_flat=estimate_geometry(flat.xyz);
    const auto rows=associate(map_flat,map_flat,Pose{},true);
    require(step(accumulate(rows,Method::adaptive),Method::adaptive).rank==3,"exact plane gauge");
    for(auto m:{Method::uniform,Method::informative}) {
        const auto a=accumulate(rows,m);
        require(a.count==budget,"selection budget");
        require(step(a,m).rank==3,"selection exact plane gauge");
    }
    // Exact paired positive control with no map noise.
    const auto exact=make_map(scenes.back(),14,2,true,0);
    const auto target=estimate_geometry(exact.xyz);
    std::vector<V3> source;
    for(const auto& p:exact.xyz) source.push_back(truth.R.transpose()*(p-truth.t));
    const auto scan_exact=estimate_geometry(source);
    // Exact residual geometry and full nominal information must permit recovery.
    const auto paired_fit=fit(scan_exact,target,initial,Method::raw,true);
    require((paired_fit.pose.t-truth.t).norm()<1e-7 &&
            log(paired_fit.pose.R*truth.R.transpose()).norm()<1e-7,"paired control");
    // All candidate methods must keep an exact initial pose on exact correspondences.
    for(auto m:methods) {
        const auto f=fit(scan_exact,target,truth,m,true);
        require((f.pose.t-truth.t).norm()<1e-7 &&
                log(f.pose.R*truth.R.transpose()).norm()<1e-7,"exact pose invariance");
        Pose far=truth;far.t+=V3(100,100,100);
        require(std::string(fit(scan_exact,target,far,m).status)=="lost_correspondences","lost control");
    }
    std::cout<<std::setprecision(10);
    std::cout<<"scene,seed,map_noise_m,method,yaw_deg,rotation_deg,position_m,matched,total,selected,effective_rank,iterations,status,normal_error_deg\n";
    int cases=0,lost=0;
    for(const auto& scene:scenes) for(std::uint32_t seed:{2731u,2732u,2733u}) {
        const auto raw=make_scan(scene,truth,seed);
        auto scan=estimate_geometry(raw.xyz);
        // Same randomized row order for all methods; uniform budget does not see surface IDs.
        std::mt19937 rng(seed+77);
        std::shuffle(scan.begin(),scan.end(),rng);
        for(double noise:{0.003,0.015}) {
            const auto grid=make_map(scene,14,seed+1000,true,noise);
            const auto map=estimate_geometry(grid.xyz);
            const double normal=normal_error(map,grid);
            for(auto method:methods) {
                const auto f=fit(scan,map,initial,method);
                const V3 e=log(f.pose.R*truth.R.transpose())*180/pi;
                const double p=(f.pose.t-truth.t).norm();
                require(e.allFinite() && std::isfinite(p),"nonfinite pose");
                require(f.selected<=f.matched &&
                    ((method!=Method::uniform && method!=Method::informative) ||
                     f.selected==std::min(budget,f.matched)),"invalid budget");
                if(std::string(f.status)=="lost_correspondences") ++lost;
                std::cout<<scene.name<<','<<seed<<','<<noise<<','<<name(method)<<','
                    <<e.z()<<','<<e.norm()<<','<<p<<','<<f.matched<<','<<scan.size()<<','
                    <<f.selected<<','<<f.rank<<','<<f.iterations<<','<<f.status<<','<<normal<<'\n';
                ++cases;
            }
        }
    }
    require(cases==120,"case count");
    std::cout<<"PASS: directional uncertainty and selection controls; "<<cases
        <<" recorded cases; "<<lost<<" lost correspondences\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
}
