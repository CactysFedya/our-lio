#include "our_lio/common/scan_profile.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>

using namespace our_lio;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc!=2 || (std::string_view(argv[1])!="full" && std::string_view(argv[1])!="dirty")) {
        std::cerr << "usage: dirty_voxels_benchmark full|dirty\n";
        return 2;
    }
    VoxelMap map(1, std::string_view(argv[1])=="full" ? FinalizeMode::full : FinalizeMode::dirty);
    PointCloud setup;
    PointCloud update;
    for (int i=0;i<64000;++i) {
        for (int a=1;a<=3;++a) for (int b=1;b<=3;++b) {
            Point p{Vec3(i%400+0.15*a,i/400+0.15*b,0.1),0};
            setup.push_back(p);
            if (i%64==0) update.push_back(p);
        }
    }
    map.insert(setup);
    PointCloud{}.swap(setup);
    map.finalize();
    std::cout << "iteration,insert_ms,finalize_ms,visited,eigensolves,voxels\n";
    for (int i=0;i<12;++i) {
        ScanProfile profile;
        const auto start=Clock::now();
        map.insert(update);
        const auto inserted=Clock::now();
        { ScanProfileScope capture(&profile); map.finalize(); }
        std::cout << i << ',' << std::chrono::duration<double,std::milli>(inserted-start).count()
                  << ',' << profile.milliseconds[static_cast<std::size_t>(ScanPhase::finalize)]
                  << ',' << profile.finalize_visited << ',' << profile.finalize_eigensolves
                  << ',' << map.voxelCount() << '\n';
    }
    rusage res{};
    if (getrusage(RUSAGE_SELF,&res)!=0) return 1;
    const auto seconds=[](const timeval& v) {return v.tv_sec+v.tv_usec/1e6;};
#ifdef __APPLE__
    const auto peak_bytes=res.ru_maxrss;
#else
    const auto peak_bytes=res.ru_maxrss*1024;
#endif
    std::cerr << "cpu_seconds=" << seconds(res.ru_utime)+seconds(res.ru_stime)
              << " peak_rss_bytes=" << peak_bytes << '\n';
}
