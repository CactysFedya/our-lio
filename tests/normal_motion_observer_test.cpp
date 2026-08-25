#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdint>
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

bool near(
    const double a,
    const double b,
    const double eps = 1e-9
) {
    return std::abs(a - b) <= eps;
}

our_lio::VoxelKey initializePlane(
    our_lio::VoxelMap& map
) {
    using namespace our_lio;

    PointCloud cloud;

    /*
     * Dense planar patch entirely inside one
     * 1 m voxel.
     */
    for (int ix = 0; ix < 8; ++ix) {
        for (int iy = 0; iy < 8; ++iy) {
            Point point;

            point.position =
                Vec3(
                    0.10 + 0.03 * ix,
                    0.10 + 0.03 * iy,
                    0.20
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

    const auto match =
        map.findBestSurfelMatch(
            Vec3(
                0.20,
                0.20,
                0.20
            ),
            0.10
        );

    require(
        match.has_value(),
        "failed to initialize planar surfel"
    );

    require(
        match->surfel.valid,
        "initialized surfel is invalid"
    );

    return match->key;
}

our_lio::Surfel applyResidual(
    our_lio::VoxelMap& map,
    const our_lio::VoxelKey& key,
    const std::uint64_t scan_id,
    const std::uint64_t timestamp_ns,
    const double residual_m
) {
    using namespace our_lio;

    SurfelEvidenceAccumulator evidence;

    /*
     * effective_std=1 keeps HMM evidence finite and
     * simple. The V2-A observer uses signed residual
     * directly.
     */
    evidence.add(
        key,
        residual_m,
        1.0
    );

    map.applyStabilityEvidence(
        evidence,
        scan_id,
        TemporalStabilityOptions{},
        MapPersistenceOptions{},
        timestamp_ns
    );

    const auto surfel =
        map.findSurfel(
            key
        );

    require(
        surfel.has_value(),
        "surfel disappeared after evidence update"
    );

    return *surfel;
}

}  // namespace

int main() {
    using namespace our_lio;

    constexpr std::uint64_t kDtNs =
        100'000'000ULL;

    constexpr double kExpectedVelocity =
        0.20;

    /*
     * =================================================
     * CASE 1:
     *
     * residual:
     *
     * 0.00
     * 0.02
     * 0.04
     * 0.06 m
     *
     * dt = 0.1 s
     *
     * therefore:
     *
     * v_obs = +0.20 m/s
     * =================================================
     */
    {
        VoxelMap map(
            1.0
        );

        const VoxelKey key =
            initializePlane(
                map
            );

        constexpr std::uint64_t t0 =
            1'000'000'000ULL;

        Surfel surfel =
            applyResidual(
                map,
                key,
                1,
                t0,
                0.00
            );

        require(
            surfel.normal_motion.initialized,
            "positive sequence did not initialize"
        );

        require(
            surfel.normal_motion.residual_updates == 1,
            "unexpected first residual update count"
        );

        require(
            surfel.normal_motion.velocity_updates == 0,
            "velocity updated on first observation"
        );

        surfel =
            applyResidual(
                map,
                key,
                2,
                t0 + kDtNs,
                0.02
            );

        require(
            surfel.normal_motion.velocity_updates == 1,
            "first positive velocity observation missing"
        );

        require(
            near(
                surfel
                    .normal_motion
                    .last_velocity_observation_mps,
                +kExpectedVelocity
            ),
            "wrong first positive velocity observation"
        );

        require(
            near(
                surfel
                    .normal_motion
                    .normal_velocity_mps,
                +kExpectedVelocity
            ),
            "wrong initialized positive velocity"
        );

        surfel =
            applyResidual(
                map,
                key,
                3,
                t0 + 2 * kDtNs,
                0.04
            );

        surfel =
            applyResidual(
                map,
                key,
                4,
                t0 + 3 * kDtNs,
                0.06
            );

        require(
            surfel.normal_motion.residual_updates == 4,
            "positive residual update count"
        );

        require(
            surfel.normal_motion.velocity_updates == 3,
            "positive velocity update count"
        );

        require(
            near(
                surfel
                    .normal_motion
                    .normal_velocity_mps,
                +kExpectedVelocity
            ),
            "positive constant normal velocity"
        );

        require(
            surfel
                .normal_motion
                .normal_velocity_variance < 1.0,
            "positive predictable motion did not reduce variance"
        );
    }

    /*
     * =================================================
     * CASE 2:
     *
     * Mirror the exact sequence.
     *
     * Expected:
     *
     * v_obs = -0.20 m/s
     * =================================================
     */
    {
        VoxelMap map(
            1.0
        );

        const VoxelKey key =
            initializePlane(
                map
            );

        constexpr std::uint64_t t0 =
            2'000'000'000ULL;

        Surfel surfel =
            applyResidual(
                map,
                key,
                1,
                t0,
                0.00
            );

        surfel =
            applyResidual(
                map,
                key,
                2,
                t0 + kDtNs,
                -0.02
            );

        surfel =
            applyResidual(
                map,
                key,
                3,
                t0 + 2 * kDtNs,
                -0.04
            );

        surfel =
            applyResidual(
                map,
                key,
                4,
                t0 + 3 * kDtNs,
                -0.06
            );

        require(
            surfel.normal_motion.velocity_updates == 3,
            "negative velocity update count"
        );

        require(
            near(
                surfel
                    .normal_motion
                    .last_velocity_observation_mps,
                -kExpectedVelocity
            ),
            "wrong negative velocity observation"
        );

        require(
            near(
                surfel
                    .normal_motion
                    .normal_velocity_mps,
                -kExpectedVelocity
            ),
            "negative constant normal velocity"
        );
    }

    /*
     * =================================================
     * CASE 3:
     *
     * Constant residual must converge to zero motion.
     * =================================================
     */
    {
        VoxelMap map(
            1.0
        );

        const VoxelKey key =
            initializePlane(
                map
            );

        constexpr std::uint64_t t0 =
            3'000'000'000ULL;

        Surfel surfel =
            applyResidual(
                map,
                key,
                1,
                t0,
                0.015
            );

        for (
            std::uint64_t scan = 2;
            scan <= 5;
            ++scan
        ) {
            surfel =
                applyResidual(
                    map,
                    key,
                    scan,
                    t0 +
                        (scan - 1) *
                        kDtNs,
                    0.015
                );
        }

        require(
            near(
                surfel
                    .normal_motion
                    .normal_velocity_mps,
                0.0
            ),
            "constant residual produced apparent motion"
        );
    }

    std::cout
        << "normal_motion_observer_test PASSED\n";

    return EXIT_SUCCESS;
}
