#include "our_lio/motion/pose_history.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    constexpr double pi =
        3.14159265358979323846;

    PoseHistory history;

    Pose start;

    Pose end;
    end.translation =
        Vec3(1.0, 0.0, 0.0);

    end.rotation =
        Eigen::AngleAxisd(
            pi / 2.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    history.add(
        0,
        start
    );

    history.add(
        1'000'000'000ULL,
        end
    );

    const auto middle =
        history.interpolate(
            500'000'000ULL
        );

    if (!middle.has_value()) {
        std::cerr << "FAILED: no interpolated pose\n";
        return EXIT_FAILURE;
    }

    const Vec3 expected_translation(
        0.5,
        0.0,
        0.0
    );

    const Mat3 expected_rotation =
        Eigen::AngleAxisd(
            pi / 4.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    const double translation_error =
        (
            middle->translation -
            expected_translation
        ).norm();

    const Mat3 delta =
        expected_rotation.transpose() *
        middle->rotation;

    const double rotation_error =
        std::abs(
            Eigen::AngleAxisd(delta).angle()
        );

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO pose history test\n";

    std::cout
        << "history size: "
        << history.size()
        << '\n';

    std::cout
        << "translation error: "
        << translation_error
        << " m\n";

    std::cout
        << "rotation error: "
        << rotation_error
        << " rad\n";

    const bool ok =
        translation_error < 1e-12 &&
        rotation_error < 1e-12;

    if (!ok) {
        std::cerr << "\nFAILED\n";
        return EXIT_FAILURE;
    }

    std::cout << "\nPASSED\n";

    return EXIT_SUCCESS;
}
