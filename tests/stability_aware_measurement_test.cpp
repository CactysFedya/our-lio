#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makePlane() {
    PointCloud cloud;

    constexpr double step =
        0.05;

    for (
        double x = 0.10;
        x <= 0.90;
        x += step
    ) {
        for (
            double y = 0.10;
            y <= 0.90;
            y += step
        ) {
            cloud.push_back({
                Vec3(
                    x,
                    y,
                    0.0
                ),
                0
            });
        }
    }

    return cloud;
}

VoxelMap makeMap(
    const PointCloud& plane
) {
    VoxelMap map(
        2.0
    );

    map.insert(
        plane
    );

    map.finalize();

    return map;
}

VoxelKey findKey(
    const VoxelMap& map
) {
    const auto match =
        map.findBestSurfelMatch(
            Vec3(
                0.5,
                0.5,
                0.0
            ),
            0.20
        );

    if (!match.has_value()) {
        std::cerr
            << "FAILED: surfel missing\n";

        std::exit(
            EXIT_FAILURE
        );
    }

    return
        match->key;
}

void applyEvidence(
    VoxelMap& map,
    const VoxelKey& key,
    const double residual,
    const int scan_count,
    std::uint64_t& scan_id
) {
    constexpr double sigma =
        0.020;

    for (
        int scan = 0;
        scan < scan_count;
        ++scan
    ) {
        SurfelEvidenceAccumulator evidence;

        /*
         * Many point observations in the scan,
         * but one temporal transition.
         */
        for (
            int point = 0;
            point < 100;
            ++point
        ) {
            evidence.add(
                key,
                residual,
                sigma
            );
        }

        map.applyStabilityEvidence(
            evidence,
            scan_id
        );

        ++scan_id;
    }
}

PointToPlaneLinearization evaluate(
    const PointCloud& scan,
    const VoxelMap& map,
    const bool use_stability
) {
    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.20;

    options.measurement_std =
        0.020;

    options.use_stability_weighting =
        use_stability;

    options.stability_warmup_updates =
        3;

    options.transient_information_scale =
        0.35;

    options.dynamic_information_scale =
        0.02;

    options.minimum_stability_weight =
        0.02;

    Pose pose;

    return
        PointToPlaneMeasurement::linearize(
            scan,
            map,
            pose,
            options
        );
}

}  // namespace

int main() {
    const PointCloud plane =
        makePlane();

    /*
     * ------------------------------------------------
     * Fresh map:
     *
     * stability is untrained -> weight MUST be 1.
     * ------------------------------------------------
     */

    VoxelMap fresh_map =
        makeMap(
            plane
        );

    const auto fresh =
        evaluate(
            plane,
            fresh_map,
            true
        );

    /*
     * ------------------------------------------------
     * Persistent map
     * ------------------------------------------------
     */

    VoxelMap persistent_map =
        makeMap(
            plane
        );

    const VoxelKey persistent_key =
        findKey(
            persistent_map
        );

    std::uint64_t persistent_scan_id =
        1;

    applyEvidence(
        persistent_map,
        persistent_key,
        0.005,
        20,
        persistent_scan_id
    );

    const auto persistent =
        evaluate(
            plane,
            persistent_map,
            true
        );

    /*
     * ------------------------------------------------
     * Dynamic map
     * ------------------------------------------------
     */

    VoxelMap dynamic_map =
        makeMap(
            plane
        );

    const VoxelKey dynamic_key =
        findKey(
            dynamic_map
        );

    std::uint64_t dynamic_scan_id =
        1;

    applyEvidence(
        dynamic_map,
        dynamic_key,
        0.005,
        20,
        dynamic_scan_id
    );

    applyEvidence(
        dynamic_map,
        dynamic_key,
        0.100,
        8,
        dynamic_scan_id
    );

    const auto dynamic =
        evaluate(
            plane,
            dynamic_map,
            true
        );

    /*
     * Same dynamic map but weighting disabled.
     *
     * Must recover the old information model.
     */
    const auto dynamic_unweighted =
        evaluate(
            plane,
            dynamic_map,
            false
        );

    const double persistent_ratio =
        persistent.pose_information.trace() /
        fresh.pose_information.trace();

    const double dynamic_ratio =
        dynamic.pose_information.trace() /
        dynamic_unweighted
            .pose_information
            .trace();

    /*
     * ------------------------------------------------
     * Post-fit evidence collector sanity check
     * ------------------------------------------------
     */

    PointToPlaneMeasurementOptions evidence_options;

    evidence_options.max_plane_distance =
        0.20;

    evidence_options.measurement_std =
        0.020;

    Pose corrected_pose;

    const auto corrected_evidence =
        PointToPlaneMeasurement::
            collectStabilityEvidence(
                plane,
                fresh_map,
                corrected_pose,
                evidence_options
            );

    Pose bad_pose;

    bad_pose.translation.z() =
        0.100;

    const auto bad_evidence =
        PointToPlaneMeasurement::
            collectStabilityEvidence(
                plane,
                fresh_map,
                bad_pose,
                evidence_options
            );

    const double corrected_z =
        corrected_evidence
            .entries()
            .begin()
            ->second
            .meanNormalizedResidual();

    const double bad_z =
        bad_evidence
            .entries()
            .begin()
            ->second
            .meanNormalizedResidual();

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO stability-aware measurement test\n\n";

    std::cout
        << "--- Fresh map ---\n";

    std::cout
        << "mean stability weight: "
        << fresh.mean_stability_weight
        << '\n';

    std::cout
        << "\n--- Persistent map ---\n";

    std::cout
        << "mean stability weight: "
        << persistent.mean_stability_weight
        << '\n';

    std::cout
        << "information ratio: "
        << persistent_ratio
        << '\n';

    std::cout
        << "\n--- Dynamic map ---\n";

    std::cout
        << "mean stability weight: "
        << dynamic.mean_stability_weight
        << '\n';

    std::cout
        << "information ratio: "
        << dynamic_ratio
        << '\n';

    std::cout
        << "\n--- Post-fit evidence ---\n";

    std::cout
        << "corrected z: "
        << corrected_z
        << '\n';

    std::cout
        << "bad pose z: "
        << bad_z
        << '\n';

    const bool ok =
        fresh.correspondences >
            100 &&
        fresh.mean_stability_weight >
            0.999999 &&
        persistent.mean_stability_weight >
            0.95 &&
        persistent_ratio >
            0.95 &&
        dynamic.mean_stability_weight <
            0.05 &&
        dynamic_ratio <
            0.05 &&
        dynamic_unweighted.mean_stability_weight >
            0.999999 &&
        corrected_z <
            1e-6 &&
        bad_z >
            4.5;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
