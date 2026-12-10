#pragma once
#include "structural_tracker_research.hpp"
namespace structural_research {
struct Surface { int label; V3 c,u,v; double width,height; };
struct Frame {
    std::vector<V3> xyz;
    std::vector<int> labels;
    std::map<int,V3> normals;
    Pose truth,prior;
};
inline Frame make_frame(int frame,int scenario,std::uint32_t seed,double dynamic_step=0.45,double tangent_step=0.0,double rotation_step_deg=0.0,bool ground_only=false,int motion_start=3,int dynamic_end=12) {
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
        if(frame>=3 && frame<=dynamic_end) {
            const int elapsed=std::max(0,frame-motion_start);
            const int label=motion_start>3&&frame<=motion_start?99:100+frame;
            const double turn=rotation_step_deg*deg*elapsed;
            surfaces.push_back({label,V3(-4+tangent_step*elapsed,-3+dynamic_step*elapsed,1.4),
                V3(std::cos(turn),std::sin(turn),0),ez,2.4,2.0});
        }
    }
    if(ground_only) surfaces.erase(surfaces.begin()+1,surfaces.end());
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
inline int dominant(const Plane& p,const Frame& f) {
    std::map<int,int> counts;
    for(auto i:p.support) ++counts[f.labels.at(i)];
    for(const auto& [label,n]:counts)
        if(label>=0 && 10*n>=8*static_cast<int>(p.support.size())) return label;
    return -1;
}
inline double median(std::vector<double> x) {
    if(x.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(x.begin(),x.end());return (x[(x.size()-1)/2]+x[x.size()/2])*0.5;
}

} // namespace structural_research
