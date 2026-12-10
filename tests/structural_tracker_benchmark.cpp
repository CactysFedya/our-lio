#include "structural_tracker_fixture.hpp"
using namespace structural_research;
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
