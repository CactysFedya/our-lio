#include "our_lio/map/candidate_voxel.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

bool near(
    const double a,
    const double b,
    const double eps = 1e-12
) {
    return
        std::abs(
            a - b
        ) <= eps;
}

}  // namespace

int main() {
    GeometryCandidateOptions options;

    options.required_observation_scans =
        3;

    options.max_missed_scans =
        1;

    CandidateVoxel candidate(
        options
    );

    /*
     * ------------------------------------------------
     * Scan 10:
     *
     * Three points improve geometric statistics,
     * but must produce only ONE temporal confirmation.
     * ------------------------------------------------
     */
    bool promoted =
        candidate.observePoint(
            Vec3(
                0.0,
                0.0,
                0.0
            ),
            10
        );

    promoted =
        candidate.observePoint(
            Vec3(
                1.0,
                0.0,
                0.0
            ),
            10
        ) ||
        promoted;

    promoted =
        candidate.observePoint(
            Vec3(
                2.0,
                0.0,
                0.0
            ),
            10
        ) ||
        promoted;

    const std::size_t scans_after_first =
        candidate.observationScans();

    const std::size_t points_after_first =
        candidate.pointCount();

    /*
     * Scan 11: second independent confirmation.
     */
    const bool promoted_second =
        candidate.observePoint(
            Vec3(
                3.0,
                0.0,
                0.0
            ),
            11
        );

    /*
     * Scan 12: third confirmation -> promotion.
     */
    const bool promoted_third =
        candidate.observePoint(
            Vec3(
                4.0,
                0.0,
                0.0
            ),
            12
        );

    const Vec3 mean =
        candidate.mean();

    const Mat3 covariance =
        candidate.covariance();

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "scans after first: "
        << scans_after_first
        << '\n';

    std::cout
        << "points after first: "
        << points_after_first
        << '\n';

    std::cout
        << "promoted second: "
        << std::boolalpha
        << promoted_second
        << '\n';

    std::cout
        << "promoted third: "
        << promoted_third
        << '\n';

    std::cout
        << "final promoted: "
        << candidate.promoted()
        << '\n';

    std::cout
        << "observation scans: "
        << candidate.observationScans()
        << '\n';

    std::cout
        << "point count: "
        << candidate.pointCount()
        << '\n';

    std::cout
        << "effective observations: "
        << candidate.effectiveObservations()
        << '\n';

    std::cout
        << "mean: "
        << mean.transpose()
        << '\n';

    std::cout
        << "covariance xx: "
        << covariance(0, 0)
        << '\n';

    /*
     * Samples are:
     *
     * x = [0, 1, 2, 3, 4]
     *
     * mean = 2
     *
     * population variance =
     * (4 + 1 + 0 + 1 + 4) / 5 = 2
     */
    /*
     * ------------------------------------------------
     * Geometry and temporal support must reset
     * together after a discontinuity.
     * ------------------------------------------------
     */
    CandidateVoxel discontinuous(
        options
    );

    (void)discontinuous.observePoint(
        Vec3(
            100.0,
            0.0,
            0.0
        ),
        20
    );

    (void)discontinuous.observePoint(
        Vec3(
            102.0,
            0.0,
            0.0
        ),
        20
    );

    /*
     * max_missed_scans = 1.
     *
     * From scan 20 to scan 23:
     * scans 21 and 22 were missed -> continuity lost.
     *
     * Old geometry around x=100 must disappear.
     */
    const bool promoted_after_gap =
        discontinuous.observePoint(
            Vec3(
                5.0,
                0.0,
                0.0
            ),
            23
        );

    const Vec3 mean_after_gap =
        discontinuous.mean();

    std::cout
        << "gap promoted: "
        << promoted_after_gap
        << '\n';

    std::cout
        << "gap scans: "
        << discontinuous.observationScans()
        << '\n';

    std::cout
        << "gap points: "
        << discontinuous.pointCount()
        << '\n';

    std::cout
        << "gap mean: "
        << mean_after_gap.transpose()
        << '\n';

    const bool gap_reset_ok =
        !promoted_after_gap &&
        discontinuous.observationScans() ==
            1 &&
        discontinuous.pointCount() ==
            1 &&
        near(
            discontinuous.effectiveObservations(),
            1.0
        ) &&
        near(
            mean_after_gap.x(),
            5.0
        );

    const bool ok =
        !promoted &&
        scans_after_first ==
            1 &&
        points_after_first ==
            3 &&
        !promoted_second &&
        promoted_third &&
        candidate.promoted() &&
        candidate.observationScans() ==
            3 &&
        candidate.pointCount() ==
            5 &&
        near(
            candidate.effectiveObservations(),
            5.0
        ) &&
        near(
            mean.x(),
            2.0
        ) &&
        near(
            mean.y(),
            0.0
        ) &&
        near(
            mean.z(),
            0.0
        ) &&
        near(
            covariance(0, 0),
            2.0
        ) &&
        near(
            covariance(1, 1),
            0.0
        ) &&
        near(
            covariance(2, 2),
            0.0
        ) &&
        gap_reset_ok;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
