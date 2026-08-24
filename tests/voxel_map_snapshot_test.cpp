#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iostream>

using namespace our_lio;

int main() {

    VoxelMap map(
        0.40
    );

    PointCloud cloud;

    const double z = 0.05;

    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = 0; iy < 4; ++iy) {
            Point point;

            point.position =
                Vec3(
                    0.05 + 0.05 * ix,
                    0.05 + 0.05 * iy,
                    z
                );

            cloud.push_back(
                point
            );
        }
    }

    map.insert(
        cloud
    );

    map.finalize();

    const auto snapshot =
        map.surfelSnapshot();

    std::cout
        << "map voxels: "
        << map.voxelCount()
        << '\n';

    std::cout
        << "valid snapshot surfels: "
        << snapshot.size()
        << '\n';

    const bool ok =
        map.voxelCount() == 1 &&
        snapshot.size() == 1 &&
        snapshot.front().valid &&
        snapshot.front().observations == 16;

    if (!ok) {
        std::cerr
            << "FAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "PASSED\n";

    return EXIT_SUCCESS;
}
