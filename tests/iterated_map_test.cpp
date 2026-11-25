#include "our_lio/estimation/error_state_filter.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace our_lio;
void check(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}
IteratedModel translationModel(double target) {
  return {{0, 1},
          [target](const Pose &pose) {
            IteratedSystem result;
            const auto residual = pose.translation.x() - target;
            result.information(3, 3) = 4.;
            result.gradient(3) = 4. * residual;
            result.cost = 2. * residual * residual;
            return result;
          },
          {}};
}
} // namespace

int main() try {
  Mat15 prior = Mat15::Identity();
  prior(3, 6) = prior(6, 3) = .3;
  for (const auto limit : {1U, 2U, 3U, 5U}) {
    ErrorStateFilter filter({}, prior);
    IteratedReport report;
    auto build = [](const Pose &) { return translationModel(.5); };
    check(filter.correctIterated(build, {limit, false}, 2, report) ==
              CorrectionStatus::accepted,
          "linear solve rejected");
    check(std::abs(filter.state().pose.translation.x() - .4) < 1e-13,
          "incorrect mean");
    check(std::abs(filter.state().velocity.x() - .12) < 1e-13,
          "cross-state update lost");
    const Mat15 expected = prior - (.8 * prior.col(3) * prior.row(3));
    check(filter.covariance().isApprox(expected, 1e-12),
          "reused measurements or wrong posterior");
    check(report.steps == 1 && report.cost_final < report.cost_initial,
          "linear convergence");
  }
  ErrorStateFilter filter({}, prior);
  IteratedReport report;
  auto model = [](const Pose &p) {
    return translationModel(p.translation.x() == 0 ? .5 : 2.0);
  };
  check(filter.correctIterated(model, {5, true}, 2, report) ==
                CorrectionStatus::accepted &&
            report.rejected_rematches == 1 && report.rematches == 0,
        "accepted worse rematch");
  auto inconsistent = [](const Pose &) {
    return IteratedModel{{0},
                         [](const Pose &pose) {
                           IteratedSystem result;
                           result.gradient(3) = 1.;
                           result.cost = (pose.translation.x() - .4) *
                                         (pose.translation.x() - .4);
                           return result;
                         },
                         {}};
  };
  const auto saved_state = filter.state();
  const auto saved_cov = filter.covariance();
  check(filter.correctIterated(inconsistent, {2, false}, 1, report) ==
            CorrectionStatus::invalid_candidate,
        "accepted increasing objective");
  check(filter.state().pose.translation == saved_state.pose.translation &&
            filter.covariance() == saved_cov,
        "failed correction changed state");
  std::cout << "PASS one fixed prior, no double-count, cross-covariance and "
               "rejection\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
