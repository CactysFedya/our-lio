#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

bool near(
    const double a,
    const double b,
    const double eps = 1e-12
) {
    return std::abs(a - b) <= eps;
}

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

}  // namespace

int main() {
    using namespace our_lio;

    /*
     * ------------------------------------------------
     * CASE 1
     *
     * Verify that the historical HMM evidence keeps
     * absolute normalized residual semantics while
     * the V2-A channel preserves sign.
     * ------------------------------------------------
     */
    SurfelEvidence evidence;

    evidence.add(
        +0.04,
        0.02
    );

    evidence.add(
        -0.02,
        0.02
    );

    require(
        evidence.correspondences == 2,
        "correspondence count"
    );

    /*
     * Historical channel:
     *
     * mean(
     *   |0.04| / 0.02,
     *   |-0.02| / 0.02
     * )
     *
     * = mean(2, 1)
     * = 1.5
     */
    require(
        near(
            evidence.meanNormalizedResidual(),
            1.5
        ),
        "absolute normalized residual changed"
    );

    /*
     * New signed channel:
     *
     * mean(+0.04, -0.02)
     * = +0.01 m
     */
    require(
        near(
            evidence.meanSignedResidual(),
            +0.01
        ),
        "positive signed residual mean"
    );

    /*
     * ------------------------------------------------
     * CASE 2
     *
     * Mirror the observations.
     * Historical HMM evidence must remain identical,
     * but V2-A evidence must reverse sign.
     * ------------------------------------------------
     */
    SurfelEvidence mirrored;

    mirrored.add(
        -0.04,
        0.02
    );

    mirrored.add(
        +0.02,
        0.02
    );

    require(
        near(
            mirrored.meanNormalizedResidual(),
            1.5
        ),
        "mirroring changed historical HMM evidence"
    );

    require(
        near(
            mirrored.meanSignedResidual(),
            -0.01
        ),
        "negative signed residual mean"
    );

    /*
     * ------------------------------------------------
     * CASE 3
     *
     * Empty evidence remains neutral.
     * ------------------------------------------------
     */
    SurfelEvidence empty;

    require(
        near(
            empty.meanNormalizedResidual(),
            0.0
        ),
        "empty normalized evidence"
    );

    require(
        near(
            empty.meanSignedResidual(),
            0.0
        ),
        "empty signed evidence"
    );

    /*
     * ------------------------------------------------
     * CASE 4
     *
     * V2-A.4 within-scan residual uncertainty.
     * ------------------------------------------------
     *
     * Samples:
     *
     *     +0.01, +0.03, +0.05 m
     *
     * mean = 0.03
     *
     * unbiased sample variance:
     *
     *     ((-.02)^2 + 0 + (.02)^2) / 2
     *     = 0.0004 m^2
     *
     * standard error of mean:
     *
     *     sqrt(0.0004 / 3)
     */
    SurfelEvidence uncertainty;

    uncertainty.add(
        +0.01,
        0.02
    );

    uncertainty.add(
        +0.03,
        0.02
    );

    uncertainty.add(
        +0.05,
        0.02
    );

    require(
        near(
            uncertainty.meanSignedResidual(),
            0.03
        ),
        "wrong uncertainty-test residual mean"
    );

    require(
        near(
            uncertainty.signedResidualSampleVariance(),
            0.0004
        ),
        "wrong signed residual sample variance"
    );

    require(
        near(
            uncertainty.meanSignedResidualStd(),
            std::sqrt(
                0.0004 / 3.0
            )
        ),
        "wrong signed residual mean std"
    );

    std::cout
        << "normal_motion_evidence_test PASSED\n";

    return EXIT_SUCCESS;
}
