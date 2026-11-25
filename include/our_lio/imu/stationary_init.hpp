#pragma once
#include "our_lio/common/types.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace our_lio {
struct StationaryInitStats {
    double acceleration_deviation_g;
    double angular_rms_rad_s;
    double acceleration_mean_norm_g;
    bool accepted;
};

// Пороговый индикатор, не доказательство покоя при постоянном ускорении.
inline StationaryInitStats stationaryInitStats(
    const Vec3& sum_acc_g,double sum_acc_squared_g,
    double sum_gyro_squared_rad_s,std::size_t count) {
    if (!count || !sum_acc_g.allFinite() || !std::isfinite(sum_acc_squared_g) ||
        !std::isfinite(sum_gyro_squared_rad_s) || sum_acc_squared_g<0 || sum_gyro_squared_rad_s<0)
        throw std::invalid_argument("Invalid IMU initialization window");
    const auto mean=sum_acc_g/static_cast<double>(count);
    const double deviation=std::sqrt(std::max(0.,sum_acc_squared_g/count-mean.squaredNorm()));
    const double gyro=std::sqrt(sum_gyro_squared_rad_s/count);
    const double norm=mean.norm();
    return {deviation,gyro,norm,deviation<=0.07 && gyro<=0.05 && std::abs(norm-1.)<=0.15};
}
}  // namespace our_lio
