#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
using M32=Eigen::Matrix<double,3,2>;
using Vec=Eigen::VectorXd;
using Mat=Eigen::MatrixXd;
constexpr double deg=3.14159265358979323846/180.0;
constexpr int horizon=36, lag=6, lifetime=8, plane_base=10000;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Pose {M3 R;V3 t;};
struct Plane {V3 n;M32 U;};
M3 skew(const V3& x){M3 m;m<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;return m;}
Pose pose(int i){
    return {Eigen::AngleAxisd(0.035*i,V3(0.1,0.2,1).normalized()).toRotationMatrix(),
        V3(0.14*i,0.2*std::sin(0.19*i),0.1*std::cos(0.23*i))};
}
int width(int key){return key<plane_base?6:3;}
int plane_key(int i,int family){return plane_base+100*family+(i+2*family)/lifetime;}
Plane plane(int key){
    const int family=(key-plane_base)/100;
    const int id=(key-plane_base)%100;
    const V3 normals[3]={V3(0.1,-0.05,1),V3(0.2,1,0.12),V3(1,-0.45,0.15)};
    V3 n=(Eigen::AngleAxisd(0.025*id,V3::UnitZ())*normals[family]).normalized();
    M32 U;U.col(0)=n.unitOrthogonal();U.col(1)=n.cross(U.col(0));return {n,U};
}
struct Block {int key;Mat J;};
struct Factor {std::vector<Block> blocks;Vec b;};
Factor odometry(int i){
    const Pose a=pose(i-1),b=pose(i);
    Mat Ja=Mat::Zero(6,6),Jb=Mat::Zero(6,6);
    Ja.topLeftCorner<3,3>()=-b.R.transpose();
    Jb.topLeftCorner<3,3>()=b.R.transpose();
    Ja.bottomLeftCorner<3,3>()=a.R.transpose()*skew(b.t-a.t);
    Ja.bottomRightCorner<3,3>()=-a.R.transpose();
    Jb.bottomRightCorner<3,3>()=a.R.transpose();
    for(auto* J:{&Ja,&Jb}){J->topRows(3)/=(0.35*deg);J->bottomRows(3)/=0.025;}
    return {{{i-1,Ja},{i,Jb}},Vec::Zero(6)};
}
Factor observation(int i,int key){
    const Pose p=pose(i);const Plane l=plane(key);
    const V3 nlocal=p.R.transpose()*l.n;
    M32 U;U.col(0)=nlocal.unitOrthogonal();U.col(1)=nlocal.cross(U.col(0));
    Mat Jp=Mat::Zero(3,6),Jl=Mat::Zero(3,3);
    Jp.block<2,3>(0,0)=U.transpose()*p.R.transpose()*skew(l.n);
    Jp.block<1,3>(2,3)=-l.n.transpose();
    Jl.block<2,2>(0,0)=U.transpose()*p.R.transpose()*l.U;
    Jl.block<1,2>(2,0)=-p.t.transpose()*l.U;Jl(2,2)=1;
    for(auto* J:{&Jp,&Jl}){J->topRows(2)/=(0.3*deg);J->bottomRows(1)/=0.025;}
    return {{{i,Jp},{key,Jl}},Vec::Zero(3)};
}
Mat gauge(int key){
    Mat G=Mat::Zero(width(key),6);
    if(key<plane_base){
        G.topLeftCorner<3,3>().setIdentity();
        G.bottomLeftCorner<3,3>()=-skew(pose(key).t);
        G.bottomRightCorner<3,3>().setIdentity();
    }else{
        const auto l=plane(key);
        G.block<2,3>(0,0)=-l.U.transpose()*skew(l.n);
        G.block<1,3>(2,3)=l.n.transpose();
    }
    return G;
}
Vec truth(int key){
    Vec x=Vec::Zero(width(key));
    if(key!=0)for(int j=0;j<x.size();++j)x(j)=0.015*std::sin(0.17*(key%1000)+0.71*j);
    return x;
}
void synthesize(Factor& f,std::mt19937& rng,bool noisy){
    Mat null=Mat::Zero(f.b.size(),6);
    for(const auto& block:f.blocks){
        f.b+=block.J*truth(block.key);
        null+=block.J*gauge(block.key);
    }
    check(null.norm()<1e-9,"relative factor gauge");
    if(noisy){std::normal_distribution<double> noise(0,1);for(int j=0;j<f.b.size();++j)f.b(j)+=noise(rng);}
}
struct System {
    std::vector<int> keys;
    Mat H=Mat::Zero(0,0);Vec g=Vec::Zero(0);
    int index(int key)const{
        int off=0;for(int k:keys){if(k==key)return off;off+=width(k);}return -1;
    }
    void ensure(int key){
        if(key==0||index(key)>=0)return;
        const int n=H.rows(),d=width(key);
        H.conservativeResize(n+d,n+d);g.conservativeResize(n+d);
        H.bottomRows(d).setZero();H.rightCols(d).setZero();g.tail(d).setZero();
        keys.push_back(key);
    }
    void add(const Factor& f){
        for(const auto& a:f.blocks)ensure(a.key);
        for(const auto& a:f.blocks)if(a.key!=0){
            const int i=index(a.key),da=width(a.key);
            g.segment(i,da).noalias()+=a.J.transpose()*f.b;
            for(const auto& b:f.blocks)if(b.key!=0)
                H.block(i,index(b.key),da,width(b.key)).noalias()+=a.J.transpose()*b.J;
        }
    }
    void marginalize(const std::set<int>& drop){
        std::vector<int> a,b,keep;
        int offset=0;
        for(int k:keys){
            auto& target=drop.count(k)?a:b;
            if(!drop.count(k))keep.push_back(k);
            for(int j=0;j<width(k);++j)target.push_back(offset+j);
            offset+=width(k);
        }
        if(a.empty())return;
        check(!b.empty(),"empty retained system");
        const auto block=[&](const std::vector<int>& rows,const std::vector<int>& cols){
            Mat M(rows.size(),cols.size());
            for(std::size_t i=0;i<rows.size();++i)for(std::size_t j=0;j<cols.size();++j)M(i,j)=H(rows[i],cols[j]);
            return M;
        };
        const Mat A=block(a,a),B=block(a,b),C=block(b,b);
        Vec ga(a.size()),gb(b.size());
        for(std::size_t i=0;i<a.size();++i)ga(i)=g(a[i]);
        for(std::size_t i=0;i<b.size();++i)gb(i)=g(b[i]);
        Eigen::LDLT<Mat> solver(A);
        check(solver.info()==Eigen::Success&&solver.isPositive(),"marginal block SPD");
        H=C-B.transpose()*solver.solve(B);
        H=(0.5*(H+H.transpose())).eval();
        g=gb-B.transpose()*solver.solve(ga);keys=keep;
        check(H.allFinite()&&g.allFinite(),"nonfinite marginal prior");
    }
};
struct Solution{Vec x;Mat P;};
Solution solve(const System& s){
    Eigen::LDLT<Mat> ldlt(s.H);
    check(ldlt.info()==Eigen::Success&&ldlt.isPositive(),"active SPD");
    return {ldlt.solve(s.g),ldlt.solve(Mat::Identity(s.H.rows(),s.H.cols()))};
}
// Test-only batch oracle. Rebuild the design matrix from each prefix,
// without reusing the streaming normal equations or marginal prior.
Solution oracle(const std::vector<Factor>& factors,const System& live){
    std::map<int,int> indices;int cols=0,rows=0;
    for(const auto& f:factors){
        rows+=f.b.size();
        for(const auto& b:f.blocks)if(b.key!=0&&!indices.count(b.key)){
            indices[b.key]=cols;cols+=width(b.key);
        }
    }
    Mat J=Mat::Zero(rows,cols);Vec y(rows);int off=0;
    for(const auto& f:factors){
        y.segment(off,f.b.size())=f.b;
        for(const auto& b:f.blocks)if(b.key!=0)
            J.block(off,indices.at(b.key),f.b.size(),width(b.key))=b.J;
        off+=f.b.size();
    }
    const Mat H=J.transpose()*J;
    Eigen::LDLT<Mat> ldlt(H);
    check(ldlt.info()==Eigen::Success&&ldlt.isPositive(),"batch SPD");
    const Vec x=ldlt.solve(J.transpose()*y);
    Mat E=Mat::Zero(cols,live.H.rows());int j=0;
    Vec active(live.H.rows());
    for(int key:live.keys)for(int d=0;d<width(key);++d,++j){
        const int idx=indices.at(key)+d;E(idx,j)=1;active(j)=x(idx);
    }
    const Mat P=E.transpose()*ldlt.solve(E);
    return {active,P};
}
struct Online{
    System system;
    int last=-1,inserted=0,eliminated=0,peak=0,transient=0;
    std::vector<int> previous=std::vector<int>(3,-1);
    void step(int i,const std::vector<Factor>& factors){
        check(i==last+1,"nonmonotone input");
        check(factors.size()==static_cast<std::size_t>(i==0?3:4),"factor count");
        for(const auto& f:factors){system.add(f);++inserted;}
        transient=std::max(transient,static_cast<int>(system.H.rows()));
        std::set<int> drop;
        if(i>lag)drop.insert(i-lag);
        for(int family=0;family<3;++family){
            const int key=plane_key(i,family);
            if(previous[family]>=0&&previous[family]!=key)drop.insert(previous[family]);
            previous[family]=key;
        }
        for(int k:drop){check(system.index(k)>=0,"expired variable missing");++eliminated;}
        system.marginalize(drop);
        peak=std::max(peak,static_cast<int>(system.H.rows()));
        check(system.H.rows()<=6*lag+9,"active budget");
        check(system.H.rows()==6*std::min(i,lag)+9,"active dimensions");
        last=i;
    }
};
int main() try{
    // Coupled scalar-equivalent blocks: eliminating a variable must carry
    // both cross information and a nonzero RHS into retained variables.
    System toy;toy.ensure(plane_base);toy.ensure(plane_base+1);
    toy.H=Mat::Zero(6,6);
    toy.H.topLeftCorner<3,3>()=2*M3::Identity();
    toy.H.bottomRightCorner<3,3>()=3*M3::Identity();
    toy.H.topRightCorner<3,3>()=M3::Identity();
    toy.H.bottomLeftCorner<3,3>()=M3::Identity();
    toy.g=Vec::Ones(6);toy.g.tail(3).setConstant(4);
    const auto full=solve(toy);toy.marginalize({plane_base});
    const auto reduced=solve(toy);
    check((toy.H-2.5*M3::Identity()).norm()<1e-12&&(toy.g-Vec::Constant(3,3.5)).norm()<1e-12,
        "Schur H and g");
    check((full.x.tail(3)-reduced.x).norm()<1e-12&&
        (full.P.bottomRightCorner(3,3)-reduced.P).norm()<1e-12,"Schur parity");
    check((toy.H-3*M3::Identity()).norm()>0.1,"discard prior negative control");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,frames,factors,eliminated,peak_active_dim,peak_transient_dim,max_mean_error,max_cov_error,max_cross_cov_error,exact_error\n";
    for(bool noisy:{false,true})for(unsigned seed:{2801u,2802u}){
        Online online;std::vector<Factor> history;std::mt19937 rng(seed);
        double mean_error=0,cov_error=0,cross_error=0,exact_error=0;
        for(int i=0;i<horizon;++i){
            std::vector<Factor> factors;
            if(i>0)factors.push_back(odometry(i));
            for(int family=0;family<3;++family)factors.push_back(observation(i,plane_key(i,family)));
            for(auto& f:factors)synthesize(f,rng,noisy);
            online.step(i,factors);
            history.insert(history.end(),factors.begin(),factors.end());
            const auto s=solve(online.system),ref=oracle(history,online.system);
            mean_error=std::max(mean_error,(s.x-ref.x).cwiseAbs().maxCoeff());
            cov_error=std::max(cov_error,(s.P-ref.P).cwiseAbs().maxCoeff());
            const int pcols=6*std::min(i,lag);
            if(pcols>0){
                // Poses and planes are interleaved by insertion order.
                for(int k:online.system.keys)if(k<plane_base)
                    for(int l:online.system.keys)if(l>=plane_base){
                        const int a=online.system.index(k),b=online.system.index(l);
                        cross_error=std::max(cross_error,(s.P.block(a,b,6,3)-ref.P.block(a,b,6,3)).cwiseAbs().maxCoeff());
                    }
            }
            if(!noisy)for(int k:online.system.keys)
                exact_error=std::max(exact_error,(s.x.segment(online.system.index(k),width(k))-truth(k)).norm());
        }
        check(online.inserted==4*horizon-1,"factor count mismatch");
        check(online.eliminated>0&&online.peak==6*lag+9,"window exercised");
        check(mean_error<1e-7&&cov_error<1e-8&&cross_error<1e-8,"prefix batch parity");
        if(!noisy)check(exact_error<1e-7,"noiseless recovery");
        std::cout<<(noisy?"noisy":"exact")<<','<<seed<<','<<horizon<<','<<online.inserted<<','
            <<online.eliminated<<','<<online.peak<<','<<online.transient<<','<<mean_error<<','
            <<cov_error<<','<<cross_error<<','<<exact_error<<'\n';
    }
    std::cout<<"PASS: relative gauge, Schur H/g, causal prefix batch parity and bounded active state\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
