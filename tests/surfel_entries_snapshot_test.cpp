#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iostream>

namespace {

void require(
    const bool condition,
    const char* message
) {
    if (!condition) {
        std::cerr
            << "FAILED: "
            << message
            << '\n';

        std::exit(EXIT_FAILURE);
    }
}

void addPlane(
    our_lio::PointCloud& cloud,
    const double offset_x
) {
    using namespace our_lio;

    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            Point point;

            point.position =
                Vec3(
                    offset_x +
                        0.10 +
                        0.03 * ix,
                    0.10 +
                        0.03 * iy,
                    0.20
                );

            cloud.push_back(
                point
            );
        }
    }
}

}  // namespace

int main() {
    using namespace our_lio;

    VoxelMap map(
        1.0
    );

    PointCloud cloud;

    /*
     * Two planar patches deliberately placed in
     * different x voxels:
     *
     * x = 0...
     * x = 2...
     */
    addPlane(
        cloud,
        0.0
    );

    addPlane(
        cloud,
        2.0
    );

    map.insert(
        cloud
    );

    map.finalize();

    const auto legacy =
        map.surfelSnapshot();

    const auto entries =
        map.surfelEntriesSnapshot();

    require(
        !entries.empty(),
        "keyed snapshot is empty"
    );

    require(
        entries.size() ==
            legacy.size(),
        "keyed and legacy snapshots differ in size"
    );

    bool found_x0 = false;
    bool found_x2 = false;

    for (const auto& entry : entries) {
        require(
            entry.surfel.valid,
            "keyed snapshot exposed invalid surfel"
        );

        if (
            entry.key.x == 0 &&
            entry.key.y == 0 &&
            entry.key.z == 0
        ) {
            found_x0 = true;
        }

        if (
            entry.key.x == 2 &&
            entry.key.y == 0 &&
            entry.key.z == 0
        ) {
            found_x2 = true;
        }
    }

    require(
        found_x0,
        "missing first voxel identity"
    );

    require(
        found_x2,
        "missing second voxel identity"
    );

    std::cout
        << "surfel_entries_snapshot_test PASSED\n";

    return EXIT_SUCCESS;
}
