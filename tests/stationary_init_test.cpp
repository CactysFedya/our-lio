#include "our_lio/imu/stationary_init.hpp"
#include <iostream>
#include <stdexcept>
using namespace our_lio;
void require(bool ok,const char* what) { if (!ok) throw std::runtime_error(what); }
int main() try {
    constexpr std::size_t n=200;
    const Vec3 local_gravity=Vec3(0.25,-0.3,1.).normalized();
    const Vec3 bias(.003,-.006,.008);
    const Vec3 sum=n*local_gravity;
    const auto stationary=stationaryInitStats(sum,n,n*bias.squaredNorm(),n);
    require(stationary.accepted,"tilted static IMU rejected");
    require(((-sum/ sum.norm()*9.80665) -(-local_gravity*9.80665)).norm()<1e-12,
            "gravity direction differs");
    require(((n*bias)/n-bias).norm()<1e-14,"bias mean differs");
    require(!stationaryInitStats(sum,n,n*.2*.2,n).accepted,"rotation admitted");
    require(!stationaryInitStats(sum,n*(1+.1*.1),0,n).accepted,"motion variance admitted");
    require(!stationaryInitStats(1.4*sum,n*1.4*1.4,0,n).accepted,"acceleration magnitude admitted");
    require(stationaryInitStats(sum,n,0,n).accepted,"constant acceleration ambiguity");
    std::cout<<"PASS static tilt/bias, moving initialization rejection and constant-acceleration ambiguity\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
