#include "our_lio/motion/normal_motion_track_bank.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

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

        std::exit(
            EXIT_FAILURE
        );
    }
}

bool near(
    const double a,
    const double b,
    const double eps = 1e-9
) {
    return
        std::abs(a - b) <= eps;
}

our_lio::NormalMotionTrackObservation
observation(
    const int voxel_x,
    const double x,
    const std::uint64_t timestamp_ns
) {
    using namespace our_lio;

    NormalMotionTrackObservation out;

    out.key =
        VoxelKey{
            voxel_x,
            0,
            0
        };

    out.position =
        Vec3(
            x,
            0.0,
            0.0
        );

    out.normal =
        Vec3::UnitX();

    out.timestamp_ns =
        timestamp_ns;

    return out;
}

}  // namespace

int main() {
    using namespace our_lio;

    NormalMotionTrackOptions options;

    options.voxel_neighbor_radius = 1;

    options.max_position_distance_m =
        0.20;

    options.minimum_normal_alignment =
        0.95;

    options.maximum_dt_s =
        0.20;

    options.maximum_missed_updates =
        2;

    options.velocity_alpha =
        0.20;

    options.innovation_alpha =
        0.20;

    NormalMotionTrackBank bank(
        options
    );

    constexpr std::uint64_t dt_ns =
        100000000ULL;

    /*
     * First observation creates a track.
     */
    auto result =
        bank.update(
            {
                observation(
                    0,
                    0.00,
                    1000000000ULL
                )
            },
            1000000000ULL
        );

    require(
        result.created == 1,
        "first observation did not create track"
    );

    require(
        bank.tracks().size() == 1,
        "unexpected initial track count"
    );

    const std::uint64_t id =
        bank.tracks()[0].id;

    /*
     * Same physical local surface moves +5 cm
     * along its normal every 0.1 s:
     *
     *     v_n = +0.5 m/s
     *
     * while map association migrates:
     *
     *     voxel 0 -> voxel 1 -> voxel 2
     */
    result =
        bank.update(
            {
                observation(
                    1,
                    0.05,
                    1000000000ULL +
                        dt_ns
                )
            },
            1000000000ULL +
                dt_ns
        );

    require(
        result.matched == 1,
        "neighbor voxel did not continue track"
    );

    require(
        result.created == 0,
        "neighbor migration created false track"
    );

    require(
        bank.tracks().size() == 1,
        "track split during first migration"
    );

    require(
        bank.tracks()[0].id == id,
        "track identity changed at voxel boundary"
    );

    require(
        bank.tracks()[0].key.x == 1,
        "track key did not migrate to voxel 1"
    );

    require(
        near(
            bank.tracks()[0]
                .normal_velocity_mps,
            0.5
        ),
        "wrong first normal velocity"
    );

    result =
        bank.update(
            {
                observation(
                    2,
                    0.10,
                    1000000000ULL +
                        2 * dt_ns
                )
            },
            1000000000ULL +
                2 * dt_ns
        );

    require(
        result.matched == 1,
        "second neighbor voxel did not continue track"
    );

    require(
        bank.tracks().size() == 1,
        "track split during second migration"
    );

    require(
        bank.tracks()[0].id == id,
        "track identity changed at second boundary"
    );

    require(
        bank.tracks()[0].key.x == 2,
        "track key did not migrate to voxel 2"
    );

    require(
        near(
            bank.tracks()[0]
                .normal_velocity_mps,
            0.5
        ),
        "constant velocity estimate drifted"
    );

    require(
        near(
            bank.tracks()[0]
                .mean_abs_velocity_innovation_mps,
            0.0
        ),
        "predictable constant motion produced innovation"
    );

    /*
     * Surprise:
     *
     * expected +5 cm,
     * observed +15 cm.
     */
    result =
        bank.update(
            {
                observation(
                    3,
                    0.25,
                    1000000000ULL +
                        3 * dt_ns
                )
            },
            1000000000ULL +
                3 * dt_ns
        );

    require(
        result.matched == 1,
        "surprising motion lost existing track"
    );

    require(
        bank.tracks()[0]
            .mean_abs_velocity_innovation_mps >
        0.0,
        "surprising motion produced no innovation"
    );

    const double innovation_after_surprise =
        bank.tracks()[0]
            .mean_abs_velocity_innovation_mps;

    /*
     * Motion becomes coherent again.
     *
     * Several observations follow the updated trend.
     */
    double x = 0.30;

    for (int i = 4; i <= 10; ++i) {
        const auto timestamp =
            1000000000ULL +
            static_cast<std::uint64_t>(i) *
                dt_ns;

        (void)bank.update(
            {
                observation(
                    3,
                    x,
                    timestamp
                )
            },
            timestamp
        );

        x += 0.05;
    }

    require(
        bank.tracks().size() == 1,
        "predictable motion fragmented track"
    );

    require(
        bank.tracks()[0].id == id,
        "predictable continuation changed identity"
    );

    require(
        bank.tracks()[0]
            .mean_abs_velocity_innovation_mps <
        innovation_after_surprise,
        "innovation did not recover after predictable motion"
    );

    /*
     * ------------------------------------------------
     * V2-A.4 velocity observation uncertainty
     * ------------------------------------------------
     *
     * sigma_0 = 0.01 m
     * sigma_1 = 0.02 m
     * dt      = 0.10 s
     *
     * expected:
     *
     * sigma_v =
     *   sqrt(0.01^2 + 0.02^2) / 0.10
     */
    NormalMotionTrackBank uncertainty_bank(
        options
    );

    NormalMotionTrackObservation u0 =
        observation(
            0,
            0.00,
            2000000000ULL
        );

    u0.normal_position_std_m =
        0.01;

    u0.has_normal_position_std =
        true;

    (void)uncertainty_bank.update(
        {u0},
        2000000000ULL
    );

    NormalMotionTrackObservation u1 =
        observation(
            0,
            0.05,
            2000000000ULL +
                dt_ns
        );

    u1.normal_position_std_m =
        0.02;

    u1.has_normal_position_std =
        true;

    const auto uncertainty_result =
        uncertainty_bank.update(
            {u1},
            2000000000ULL +
                dt_ns
        );

    require(
        uncertainty_result.matched == 1,
        "uncertainty changed association"
    );

    require(
        uncertainty_bank.tracks().size() == 1,
        "uncertainty split track"
    );

    const double expected_velocity_std =
        std::sqrt(
            0.01 * 0.01 +
            0.02 * 0.02
        ) /
        0.10;

    require(
        near(
            uncertainty_bank.tracks()[0]
                .last_velocity_observation_std_mps,
            expected_velocity_std
        ),
        "wrong propagated velocity observation std"
    );

    /*
     * ------------------------------------------------
     * Association must NOT use estimated velocity
     * ------------------------------------------------
     *
     * Build a separate track with a high estimated
     * velocity.
     *
     * Its next observation is close to the
     * velocity-predicted position, but farther than the
     * spatial gate from the last observed position.
     *
     * V2-A.2 validation requires a NEW track here.
     * Otherwise association would be conditioned on
     * the same velocity whose predictability we later
     * evaluate.
     */
    NormalMotionTrackOptions blind_options;

    blind_options.voxel_neighbor_radius =
        1;

    blind_options.max_position_distance_m =
        0.15;

    blind_options.minimum_normal_alignment =
        0.95;

    blind_options.maximum_dt_s =
        0.20;

    NormalMotionTrackBank blind_bank(
        blind_options
    );

    (void)blind_bank.update(
        {
            observation(
                0,
                0.00,
                3000000000ULL
            )
        },
        3000000000ULL
    );

    /*
     * 0.10 m / 0.10 s = 1.0 m/s.
     */
    auto blind_result =
        blind_bank.update(
            {
                observation(
                    0,
                    0.10,
                    3100000000ULL
                )
            },
            3100000000ULL
        );

    require(
        blind_result.matched == 1,
        "velocity setup did not continue track"
    );

    require(
        blind_bank.tracks().size() == 1,
        "velocity setup fragmented track"
    );

    /*
     * Estimated prediction would be around x=0.20.
     *
     * Observation x=0.26:
     *
     * distance from predicted ~= 0.06 m  -> would match
     *
     * distance from last observation =
     *     0.16 m
     *     >
     *     0.15 m spatial gate
     *
     * Therefore velocity-blind association MUST reject
     * continuation and create a new identity.
     */
    blind_result =
        blind_bank.update(
            {
                observation(
                    0,
                    0.26,
                    3200000000ULL
                )
            },
            3200000000ULL
        );

    require(
        blind_result.matched == 0,
        "association used motion prediction"
    );

    require(
        blind_result.created == 1,
        "velocity-blind gate did not create new track"
    );

    /*
     * A geometrically incompatible normal must NOT
     * steal the active track.
     */
    NormalMotionTrackObservation incompatible =
        observation(
            3,
            x,
            2100000000ULL
        );

    incompatible.normal =
        Vec3::UnitY();

    result =
        bank.update(
            {
                incompatible
            },
            2100000000ULL
        );

    require(
        result.created == 1,
        "normal gate accepted incompatible surface"
    );

    require(
        bank.tracks().size() >= 2,
        "incompatible observation did not create new identity"
    );

    std::cout
        << "normal_motion_track_bank_test PASSED\n";

    return EXIT_SUCCESS;
}
