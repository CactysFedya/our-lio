#pragma once
#include "structural_optimization_research.hpp"
#include <Eigen/Eigenvalues>
constexpr int length=24, window=6, lifetime=8, plane_base=10000;
struct Node { Pose p{}; Landmark l{V3::UnitZ(),0}; };
using Nodes=std::map<int,Node>;
constexpr int normal_base=20000;
int dim(int key){return key<plane_base?6:key<normal_base?3:2;}
std::map<int,int> layout(const Nodes& nodes){
    std::map<int,int> out;int col=0;
    for(const auto& [k,v]:nodes)if(k!=0){out[k]=col;col+=dim(k);}
    return out;
}
int dimension(const Nodes& nodes){
    int n=0;for(const auto& [k,v]:nodes)if(k!=0)n+=dim(k);return n;
}
Node retract(Node n,int key,const Vec& d){
    if(key<plane_base)n.p=perturb(n.p,V6(d));
    else if(key<normal_base)n.l=perturb(n.l,V3(d));
    else {V3 v=V3::Zero();v.head<2>()=d;n.l=perturb(n.l,v);}
    return n;
}
Vec chart(const Node& ref,const Node& cur,int key){
    if(key<plane_base){
        V6 x;x.head<3>()=log(cur.p.R*ref.p.R.transpose());x.tail<3>()=cur.p.t-ref.p.t;
        check(x.head<3>().norm()<3.0,"rotation chart domain");return x;
    }
    const double dot=ref.l.n.dot(cur.l.n);
    check(dot>0.2,"plane chart domain");
    V3 x;x.head<2>()=tangent(ref.l.n).transpose()*cur.l.n/dot;
    x(2)=cur.l.d-ref.l.d;
    if(key>=normal_base)return x.head<2>();
    return x;
}
Nodes move_nodes(Nodes n,const Vec& d){
    const auto offsets=layout(n);
    for(const auto& [k,i]:offsets)n[k]=retract(n.at(k),k,d.segment(i,dim(k)));
    return n;
}
struct Prior {
    Nodes ref;Mat H=Mat::Zero(0,0);Vec g=Vec::Zero(0);double c=0;
};
struct Factor {int a,b;bool plane;Pose z{};Observation o{};};
Vec residual(const Factor& f,const Nodes& x){
    if(f.plane)return plane_residual(x.at(f.a).p,x.at(f.b).l,f.o);
    return odom_residual(x.at(f.a).p,x.at(f.b).p,f.z);
}
struct Quad {Mat H;Vec g;double c=0;};
void prior_add(Quad& q,const Prior& prior,const Nodes& x,bool jac){
    if(prior.ref.empty())return;
    const auto old=layout(prior.ref),now=layout(x);
    Vec d=Vec::Zero(prior.H.rows());
    Mat J=Mat::Zero(jac?d.size():0,jac?q.H.rows():0);
    for(const auto& [k,i]:old){
        const auto& r=prior.ref.at(k);const auto& n=x.at(k);
        d.segment(i,dim(k))=chart(r,n,k);
        if(jac)for(int j=0;j<dim(k);++j){
            Vec v=Vec::Zero(dim(k));v(j)=1e-6;
            J.block(i,now.at(k)+j,dim(k),1)=(chart(r,retract(n,k,v),k)-
                chart(r,retract(n,k,-v),k))/2e-6;
        }
    }
    q.c+=prior.c+prior.g.dot(d)+0.5*d.dot(prior.H*d);
    if(jac){
        q.H.noalias()+=J.transpose()*prior.H*J;
        q.g.noalias()+=J.transpose()*(prior.H*d+prior.g);
    }
}
Quad assemble(const Nodes& x,const std::vector<Factor>& factors,const Prior& prior,bool jac){
    const int n=dimension(x);const auto offsets=layout(x);
    Quad q{Mat::Zero(jac?n:0,jac?n:0),Vec::Zero(jac?n:0),0};
    prior_add(q,prior,x,jac);
    for(const auto& f:factors){
        const Vec r=residual(f,x);q.c+=0.5*r.squaredNorm();
        if(!jac)continue;
        Mat J=Mat::Zero(r.size(),n);
        for(int k:{f.a,f.b})if(k!=0){
            Nodes tmp;
            // Each residual depends on only two nodes.
            tmp.emplace(f.a,x.at(f.a));tmp.emplace(f.b,x.at(f.b));
            for(int j=0;j<dim(k);++j){
                Vec v=Vec::Zero(dim(k));v(j)=1e-6;
                tmp[k]=retract(x.at(k),k,v);const Vec rp=residual(f,tmp);
                tmp[k]=retract(x.at(k),k,-v);const Vec rm=residual(f,tmp);
                J.col(offsets.at(k)+j)=(rp-rm)/2e-6;
            }
        }
        q.H.noalias()+=J.transpose()*J;q.g.noalias()+=J.transpose()*r;
    }
    return q;
}
struct Fit {int iterations=0;std::string status="iteration_limit";double cost=0;};
Fit fit(Nodes& x,const std::vector<Factor>& factors,const Prior& prior){
    Fit out;double lambda=1e-4;
    for(int it=0;it<20;++it){
        const auto q=assemble(x,factors,prior,true);
        check(q.H.allFinite()&&q.g.allFinite()&&std::isfinite(q.c),"nonfinite quadratic");
        if(q.g.size()==0||q.g.lpNorm<Eigen::Infinity>()<1e-8){
            out.status="stationary";break;
        }
        bool accepted=false,small=false;
        for(int retry=0;retry<8;++retry){
            Mat H=q.H;H.diagonal().array()+=lambda*q.H.diagonal().array().max(1.0);
            const Eigen::LDLT<Mat> ldlt(H);
            if(ldlt.info()!=Eigen::Success||!ldlt.isPositive()){lambda*=10;continue;}
            const Vec dx=ldlt.solve(-q.g);
            if(!dx.allFinite()){lambda*=10;continue;}
            const Nodes candidate=move_nodes(x,dx);
            const double cost=assemble(candidate,factors,prior,false).c;
            if(std::isfinite(cost)&&cost<=q.c+1e-12){
                x=candidate;accepted=true;++out.iterations;
                small=dx.norm()<1e-8||q.c-cost<1e-11*std::max(1.0,std::abs(q.c));
                lambda=std::max(1e-10,lambda*0.3);break;
            }
            lambda*=10;
        }
        if(!accepted){out.status="no_step";break;}
        if(small){out.status="small_step";break;}
    }
    out.cost=assemble(x,factors,prior,false).c;
    check(std::isfinite(out.cost),"nonfinite cost");return out;
}
Mat gather(const Mat& H,const std::vector<int>& a,const std::vector<int>& b){
    Mat M(a.size(),b.size());
    for(std::size_t i=0;i<a.size();++i)for(std::size_t j=0;j<b.size();++j)M(i,j)=H(a[i],b[j]);
    return M;
}
Vec gather(const Vec& g,const std::vector<int>& a){
    Vec v(a.size());for(std::size_t i=0;i<a.size();++i)v(i)=g(a[i]);return v;
}
Prior eliminate(const Nodes& x,const Quad& q,const std::set<int>& drop){
    Prior p;std::vector<int> a,b;
    for(const auto& [k,i]:layout(x)){
        auto& dst=drop.count(k)?a:b;
        if(!drop.count(k))p.ref.emplace(k,x.at(k));
        for(int j=0;j<dim(k);++j)dst.push_back(i+j);
    }
    p.H=gather(q.H,b,b);p.g=gather(q.g,b);p.c=q.c;
    if(!a.empty()){
        const Mat A=gather(q.H,a,a),B=gather(q.H,a,b);
        const Vec ga=gather(q.g,a);
        const Eigen::LDLT<Mat> ldlt(A);
        check(ldlt.info()==Eigen::Success&&ldlt.isPositive()&&ldlt.vectorD().minCoeff()>1e-8,
              "unobservable eliminated block");
        p.H.noalias()-=B.transpose()*ldlt.solve(B);
        p.g.noalias()-=B.transpose()*ldlt.solve(ga);
        p.c-=0.5*ga.dot(ldlt.solve(ga));
    }
    p.H=(0.5*(p.H+p.H.transpose())).eval();
    const Eigen::SelfAdjointEigenSolver<Mat> es(p.H,Eigen::EigenvaluesOnly);
    check(es.info()==Eigen::Success&&es.eigenvalues().minCoeff()>-1e-6,"prior PSD");
    check(p.H.allFinite()&&p.g.allFinite()&&std::isfinite(p.c),"invalid prior");return p;
}
