#include "fixed_lag_nonlinear_research.hpp"
int plane_id(int i,int family){return plane_base+100*family+(i+2*family)/lifetime;}
struct Online {
    Nodes x;Prior prior;std::vector<Factor> active;
    int last=-1,inserted=0,absorbed=0,peak=0,peak_transient=0,peak_factors=0;
    std::vector<int> previous=std::vector<int>(3,-1);
    Fit step(int i,const Nodes& arrivals,const std::vector<Factor>& new_factors){
        check(i==last+1,"nonmonotone input");
        for(const auto& [k,v]:arrivals)if(!x.count(k))x.emplace(k,v);
        for(const auto& f:new_factors){
            check(f.a==i||(!f.plane&&f.b==i),"future or duplicate factor frame");
            check(x.count(f.a)&&x.count(f.b),"missing endpoint");
            active.push_back(f);++inserted;
        }
        peak_transient=std::max(peak_transient,dimension(x));
        const auto result=fit(x,active,prior);
        check(result.status!="no_step","online solve failed");
        std::set<int> drop;
        if(i>=window)drop.insert(i-window);
        for(int f=0;f<3;++f){
            const int key=plane_id(i,f);
            if(previous[f]>=0&&previous[f]!=key)drop.insert(previous[f]);
            previous[f]=key;
        }
        if(!drop.empty()){
            std::vector<Factor> consumed,remain;
            for(const auto& f:active)
                (drop.count(f.a)||drop.count(f.b)?consumed:remain).push_back(f);
            // Absorb only the old prior and factors incident to removed nodes.
            // Retained factors remain nonlinear and are never added to the prior here.
            prior=eliminate(x,assemble(x,consumed,prior,true),drop);
            absorbed+=consumed.size();active=std::move(remain);
            for(int k:drop)check(x.erase(k)==1,"missing expired node");
        }
        check(inserted==absorbed+static_cast<int>(active.size()),"factor accounting");
        check(dimension(x)<=6*window+9,"active dimension bound");
        check(active.size()<=4*window,"active factor bound");
        peak=std::max(peak,dimension(x));peak_factors=std::max(peak_factors,static_cast<int>(active.size()));
        last=i;return result;
    }
};
Pose true_pose(int i){
    return {exp(V3(0.012*std::sin(0.3*i),-0.01*i,0.045*i)),
        V3(0.18*i,0.3*std::sin(0.25*i),0.15*std::sin(0.21*i))};
}
Landmark true_plane(int key){
    const int f=(key-plane_base)/100,id=(key-plane_base)%100;
    const V3 ns[3]={V3(0.1,-0.05,1),V3(0.2,1,0.1),V3(1,-0.45,0.15)};
    return {(exp(V3(0,0,0.03*id))*ns[f]).normalized(),2.0+f+0.2*id};
}
int main() try{
    // Round trip in saved charts and prior gradient at a displaced state.
    Node a,b;a.p={exp(V3(0.2,-0.1,0.3)),V3(1,2,3)};
    a.l={V3(0.1,0.7,0.3).normalized(),2};
    for(int key:{1,plane_base}){
        const Vec v=Vec::Constant(dim(key),0.035);
        check((chart(a,retract(a,key,v),key)-v).norm()<1e-10,"chart roundtrip");
    }
    Prior p;p.ref={{1,a},{plane_base,a}};
    p.H=Mat::Identity(9,9);p.H(0,6)=p.H(6,0)=0.3;
    p.g=Vec::Constant(9,0.1);p.c=3;
    Nodes x=move_nodes(p.ref,Vec::Constant(9,0.03));
    const auto q=assemble(x,{},p,true);
    for(int j=0;j<9;++j){
        Vec v=Vec::Zero(9);v(j)=1e-6;
        const double fd=(assemble(move_nodes(x,v),{},p,false).c-
            assemble(move_nodes(x,-v),{},p,false).c)/2e-6;
        check(std::abs(fd-q.g(j))<1e-7,"transported prior gradient");
    }
    // Exact local quadratic elimination control with nonzero cross term and gradient.
    const auto reduced=eliminate(x,q,{plane_base});
    const Mat A=q.H.bottomRightCorner(3,3),B=q.H.bottomLeftCorner(3,6);
    const auto ldlt=A.ldlt();
    check((reduced.H-(q.H.topLeftCorner(6,6)-B.transpose()*ldlt.solve(B))).norm()<1e-10 &&
        (reduced.g-(q.g.head(6)-B.transpose()*ldlt.solve(q.g.tail(3)))).norm()<1e-10,
        "local Schur parity");
    std::cout<<std::setprecision(10);
    std::cout<<"scenario,seed,frames,inserted,absorbed,active_factors,peak_active,peak_transient,peak_factors,max_position_delta_m,max_rotation_delta_deg,max_exact_position_m,max_exact_rotation_deg,online_limit,batch_limit\n";
    for(bool noisy:{false,true})for(unsigned seed:{2811u,2812u}){
        std::mt19937 rng(seed);std::normal_distribution<double> gauss(0,1);
        Online online;Nodes batch;std::vector<Factor> history;
        Pose baseline=true_pose(0);double pos=0,rot=0,exact_p=0,exact_r=0;
        int online_limit=0,batch_limit=0;
        for(int i=0;i<length;++i){
            Nodes arrivals;std::vector<Factor> factors;
            if(i>0){
                Pose z=relative(true_pose(i-1),true_pose(i));
                if(noisy){
                    z.R=z.R*exp(rotation_sigma*V3(gauss(rng),gauss(rng),gauss(rng))+V3(0,0,0.2*deg));
                    z.t+=translation_sigma*V3(gauss(rng),gauss(rng),gauss(rng));
                }
                baseline=compose(baseline,z);
                factors.push_back({i-1,i,false,z,{}});
            }
            Node n;n.p=baseline;
            if(i>0&&!noisy)n.p=perturb(n.p,(V6()<<0.02,-0.01,0.015,0.03,-0.01,0.02).finished());
            arrivals[i]=n;
            for(int f=0;f<3;++f){
                const int key=plane_id(i,f);const auto l=true_plane(key);const Pose t=true_pose(i);
                V3 normal=t.R.transpose()*l.n;
                double d=l.d-l.n.dot(t.t);
                if(noisy){
                    normal=(normal+tangent(normal)*(normal_sigma*Eigen::Vector2d(gauss(rng),gauss(rng)))).normalized();
                    d+=offset_sigma*gauss(rng);
                }
                Node start;start.l={n.p.R*normal,d+(n.p.R*normal).dot(n.p.t)};
                arrivals[key]=start;
                factors.push_back({i,key,true,{},Observation{i,key,normal,d,true}});
            }
            const auto o=online.step(i,arrivals,factors);
            for(const auto& [k,v]:arrivals)if(!batch.count(k))batch.emplace(k,v);
            history.insert(history.end(),factors.begin(),factors.end());
            const auto bfit=fit(batch,history,Prior{});
            check(bfit.status!="no_step","batch solve failed");
            online_limit+=o.status=="iteration_limit";batch_limit+=bfit.status=="iteration_limit";
            const auto& u=online.x.at(i).p;const auto& b=batch.at(i).p;
            pos=std::max(pos,(u.t-b.t).norm());rot=std::max(rot,log(u.R*b.R.transpose()).norm()/deg);
            if(!noisy){
                exact_p=std::max(exact_p,(u.t-true_pose(i).t).norm());
                exact_r=std::max(exact_r,log(u.R*true_pose(i).R.transpose()).norm()/deg);
            }
        }
        check(online.inserted==4*length-1&&online.peak==6*window+9,"window exercised");
        check(online.peak_transient<=6*(window+1)+18,"transient dimension");
        check(online.absorbed>0,"prior not exercised");
        if(!noisy)check(exact_p<1e-5&&exact_r<1e-4&&pos<1e-5&&rot<1e-4,"exact prefix recovery");
        check(std::isfinite(pos)&&std::isfinite(rot),"invalid parity metric");
        std::cout<<(noisy?"noisy":"exact")<<','<<seed<<','<<length<<','<<online.inserted<<','
            <<online.absorbed<<','<<online.active.size()<<','<<online.peak<<','<<online.peak_transient<<','
            <<online.peak_factors<<','<<pos<<','<<rot<<','<<exact_p<<','<<exact_r<<','
            <<online_limit<<','<<batch_limit<<'\n';
    }
    std::cout<<"PASS: saved charts, prior gradient, local Schur parity, causal bounded nonlinear window\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
