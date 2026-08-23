#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeCandidateCloud() {
    PointCloud cloud;

    /*
     * Все точки находятся в одном voxel и образуют
     * плоскость z=0.
     *
     * Повторение облака в нескольких физических scans
     * должно увеличивать candidate geometry, но
     * promotion возможен только после трёх разных
     * scan_id.
     */
    cloud.push_back({
        Vec3(0.10, 0.10, 0.0),
        0
    });

    cloud.push_back({
        Vec3(0.20, 0.10, 0.0),
        0
    });

    cloud.push_back({
        Vec3(0.30, 0.10, 0.0),
        0
    });

    cloud.push_back({
        Vec3(0.10, 0.20, 0.0),
        0
    });

    cloud.push_back({
        Vec3(0.20, 0.20, 0.0),
        0
    });

    cloud.push_back({
        Vec3(0.30, 0.20, 0.0),
        0
    });

    return cloud;
}

}  // namespace

int main() {
    VoxelMap map(
        1.0
    );

    StabilityMapFusionOptions options;

    options.enable_candidate_probation =
        true;

    options.candidate.required_observation_scans =
        3;

    options.candidate.max_missed_scans =
        1;

    const PointCloud cloud =
        makeCandidateCloud();

    /*
     * ---------------------------------------------
     * Scan 1
     *
     * Geometry must remain candidate-only.
     * ---------------------------------------------
     */
    const MapFusionResult first =
        map.insertStabilityAware(
            cloud,
            1,
            options
        );

    map.finalize();

    const std::size_t voxels_after_first =
        map.voxelCount();

    const std::size_t candidates_after_first =
        map.candidateCount();

    /*
     * ---------------------------------------------
     * Scan 2
     *
     * Still probationary.
     * ---------------------------------------------
     */
    const MapFusionResult second =
        map.insertStabilityAware(
            cloud,
            2,
            options
        );

    map.finalize();

    const std::size_t voxels_after_second =
        map.voxelCount();

    const std::size_t candidates_after_second =
        map.candidateCount();

    /*
     * ---------------------------------------------
     * Scan 3
     *
     * Third independent observation -> promotion.
     * ---------------------------------------------
     */
    const MapFusionResult third =
        map.insertStabilityAware(
            cloud,
            3,
            options
        );

    map.finalize();

    const std::size_t voxels_after_third =
        map.voxelCount();

    const std::size_t candidates_after_third =
        map.candidateCount();

    const auto promoted =
        map.findBestSurfel(
            Vec3(
                0.20,
                0.15,
                0.0
            ),
            0.10
        );

    std::cout
        << "after scan 1: voxels="
        << voxels_after_first
        << " candidates="
        << candidates_after_first
        << '\n';

    std::cout
        << "after scan 2: voxels="
        << voxels_after_second
        << " candidates="
        << candidates_after_second
        << '\n';

    std::cout
        << "after scan 3: voxels="
        << voxels_after_third
        << " candidates="
        << candidates_after_third
        << '\n';

    std::cout
        << "first candidate points: "
        << first.candidate_points
        << '\n';

    std::cout
        << "second candidate points: "
        << second.candidate_points
        << '\n';

    std::cout
        << "third candidate points: "
        << third.candidate_points
        << '\n';

    std::cout
        << "first promoted: "
        << first.promoted_candidates
        << '\n';

    std::cout
        << "second promoted: "
        << second.promoted_candidates
        << '\n';

    std::cout
        << "third promoted: "
        << third.promoted_candidates
        << '\n';

    std::cout
        << "persistent surfel valid: "
        << std::boolalpha
        << promoted.has_value()
        << '\n';

    const bool ok =
        /*
         * First two physical scans must not modify
         * authoritative persistent geometry.
         */
        voxels_after_first ==
            0 &&
        candidates_after_first ==
            1 &&

        voxels_after_second ==
            0 &&
        candidates_after_second ==
            1 &&

        /*
         * Third scan promotes the accumulated
         * candidate into persistent storage.
         */
        voxels_after_third ==
            1 &&
        candidates_after_third ==
            0 &&

        /*
         * Six points from every scan are routed
         * through candidate probation.
         */
        first.candidate_points ==
            cloud.size() &&
        second.candidate_points ==
            cloud.size() &&
        third.candidate_points ==
            cloud.size() &&

        first.promoted_candidates ==
            0 &&
        second.promoted_candidates ==
            0 &&
        third.promoted_candidates ==
            1 &&

        promoted.has_value();

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
