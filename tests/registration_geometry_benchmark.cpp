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
struct Point { V3 p, n; };
struct Surface { V3 c, u, v; double width, height; };
struct Scene { std::string name; std::vector<Surface> surfaces; };
struct Linearization {
    M6 H = M6::Zero();
    V6 g = V6::Zero();
    double cost = 0;
    int count = 0;
};

enum class Method { plane, point, anisotropic };
const char* name(Method m) {
    if (m == Method::plane) return "point_to_plane";
    if (m == Method::point) return "point_to_point";
    return "analytic_covariance";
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
M3 covariance(const V3& n) {
    return 0.04*M3::Identity() + (0.0004-0.04)*n*n.transpose();
}
Point sample(const Surface& s, double a, double b) {
    return {s.c+s.u*(a*s.width)+s.v*(b*s.height),s.u.cross(s.v).normalized()};
}
std::vector<Point> make_map(const Scene& scene) {
    std::vector<Point> points;
    constexpr int n = 16;
    for (const auto& s:scene.surfaces)
        for (int i=0;i<n;++i)
            for (int j=0;j<n;++j)
                points.push_back(sample(s,(i+0.5)/n-0.5,(j+0.5)/n-0.5));
    return points;
}
std::vector<Point> make_scan(const Scene& scene,const Pose& truth,std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniform(-0.45,0.45);
    std::normal_distribution<double> noise(0,0.01);
    std::vector<Point> points;
    for (const auto& s:scene.surfaces)
        for(int i=0;i<80;++i) {
            const double a=uniform(rng), b=uniform(rng);
            const auto q=sample(s,a,b);
            const V3 e(noise(rng),noise(rng),noise(rng));
            points.push_back({truth.R.transpose()*(q.p-truth.t)+e,truth.R.transpose()*q.n});
        }
    return points;
}
Linearization linearize(const std::vector<Point>& scan,const std::vector<Point>& map,
                        const Pose& pose, Method method, bool paired=false) {
    require(!paired || scan.size()==map.size(),"paired size mismatch");
    Linearization l;
    for (std::size_t i=0;i<scan.size();++i) {
        const auto& p=scan[i];
        const V3 rotated=pose.R*p.p;
        const V3 world=rotated+pose.t;
        const Point* q=nullptr;
        if(paired) q=&map[i];
        else {
            double best=1.5*1.5;
            for(const auto& candidate:map) {
                const double dist=(world-candidate.p).squaredNorm();
                if(dist<best) { best=dist; q=&candidate; }
            }
        }
        if(!q) continue;
        const V3 r=world-q->p;
        const J36 j=jacobian(rotated);
        M3 w=M3::Identity();
        if(method==Method::plane) w=q->n*q->n.transpose();
        if(method==Method::anisotropic) {
            const V3 n=pose.R*p.n;
            const M3 cov=covariance(q->n)+covariance(n);
            w=cov.ldlt().solve(M3::Identity());
        }
        l.H.noalias() += j.transpose()*w*j;
        l.g.noalias() += j.transpose()*w*r;
        l.cost += r.dot(w*r);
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
V6 solve(const M6& h,const V6& g) {
    const auto s=spectrum(h);
    V6 inv=V6::Zero();
    const double threshold=std::max(1e-12,s.values.maxCoeff()*1e-10);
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
Pose fit(const std::vector<Point>& scan,const std::vector<Point>& map,Pose p,
         Method method,bool paired=false) {
    for(int i=0;i<12;++i) {
        const auto l=linearize(scan,map,p,method,paired);
        require(l.count>0,"no correspondences");
        const V6 delta=solve(l.H,l.g);
        require(delta.allFinite(),"nonfinite update");
        p=update(p,delta);
        if(delta.norm()<1e-9) break;
    }
    return p;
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
    const Pose identity;
    // Finite differences of the left/world rotation and additive translation convention.
    const V3 p(3,-2,4);
    const auto j=jacobian(p);
    for(int k=0;k<6;++k) {
        V6 d=V6::Zero(); d(k)=1e-6;
        const auto a=update(identity,d), b=update(identity,-d);
        const V3 numeric=(a.R*p+a.t-b.R*p-b.t)/(2e-6);
        require((numeric-j.col(k)).norm()<1e-8,"Jacobian mismatch");
    }
    double narrow_info=0, wide_info=0;
    const int expected_ranks[]{3,3,3,6};
    for(std::size_t i=0;i<scenes.size();++i) {
        const auto m=make_map(scenes[i]);
        const auto l=linearize(m,m,identity,Method::plane,true);
        require(spectrum(l.H).rank==expected_ranks[i],"incorrect geometry rank");
        const double info=yaw_information(l.H,l.count);
        if(i==0) require(info<1e-10,"ground yaw must be unobservable");
        if(i==1) narrow_info=info;
        if(i==2) wide_info=info;
        std::cout<<"geometry,"<<scenes[i].name<<','<<spectrum(l.H).rank<<','<<info<<'\n';
    }
    require(wide_info>1000*narrow_info && narrow_info>0,"width information scaling");
    Surface shifted=narrow; shifted.c.x()+=10;
    const auto mshift=make_map({"shifted",{shifted}});
    const auto shifted_l=linearize(mshift,mshift,identity,Method::plane,true);
    require(std::abs(yaw_information(shifted_l.H,shifted_l.count)-narrow_info)<1e-8,
            "yaw Schur information must be invariant to tangent offset");
    require(shifted_l.H(2,2)*100/shifted_l.count>1000*narrow_info,"conditional yaw should be misleading");
    // Positive control with exact known point correspondences on full-rank geometry.
    const Pose truth{exp(V3(0.02,-0.01,0.12)),V3(0.3,-0.2,0.1)};
    const auto target=make_map(scenes.back());
    std::vector<Point> paired;
    for(const auto& q:target)
        paired.push_back({truth.R.transpose()*(q.p-truth.t),truth.R.transpose()*q.n});
    for(const auto method:{Method::plane,Method::point,Method::anisotropic}) {
        const auto pfit=fit(paired,target,identity,method,true);
        require((pfit.t-truth.t).norm()<1e-7 && log(pfit.R*truth.R.transpose()).norm()<1e-7,
                "exact paired positive control failed");
    }
    std::cout<<std::setprecision(10);
    std::cout<<"scene,seed,initial_deg,method,rank,initial_yaw_deg,final_yaw_deg,rotation_deg,position_m,matched,total,yaw_information\n";
    int cases=0;
    for(const auto& scene:scenes) {
        const auto map=make_map(scene);
        for(std::uint32_t seed:{2701u,2702u}) {
            const auto scan=make_scan(scene,truth,seed);
            for(double angle:{1.0,5.0}) {
                const Pose initial{exp(V3(0.004,-0.003,angle*pi/180))*truth.R,
                    truth.t+V3(0.06,-0.04,0.02)*angle};
                for(auto method:{Method::plane,Method::point,Method::anisotropic}) {
                    const auto fitted=fit(scan,map,initial,method);
                    const auto l=linearize(scan,map,fitted,method);
                    const V3 error=log(fitted.R*truth.R.transpose())*180/pi;
                    const double pos=(fitted.t-truth.t).norm();
                    require(error.allFinite() && std::isfinite(pos) && l.count>0,"invalid result");
                    std::cout<<scene.name<<','<<seed<<','<<angle<<','<<name(method)<<','
                             <<spectrum(l.H).rank<<','<<angle<<','<<error.z()<<','<<error.norm()<<','
                             <<pos<<','<<l.count<<','<<scan.size()<<','<<yaw_information(l.H,l.count)<<'\n';
                    ++cases;
                }
            }
        }
    }
    require(cases==48,"case count mismatch");
    std::cout<<"PASS: analytic controls and "<<cases<<" independent-sampling registration cases\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
}
