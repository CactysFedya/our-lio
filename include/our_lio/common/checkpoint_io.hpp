#pragma once
#include <Eigen/Core>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <type_traits>

namespace our_lio::checkpoint {
// Локальный формат одного поколения: только арифметические поля, без layout объектов STL/Eigen.
template<class T> void put(std::ostream& out, const T& value) {
    static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T,bool>);
    if (!out.write(reinterpret_cast<const char*>(&value),sizeof(T)))
        throw std::runtime_error("Checkpoint write failed");
}
template<class T> T get(std::istream& in) {
    static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T,bool>);
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value),sizeof(T)))
        throw std::runtime_error("Truncated checkpoint");
    return value;
}
inline void flag(std::ostream& out,bool v) { put(out,static_cast<unsigned char>(v)); }
inline bool flag(std::istream& in) {
    auto v=get<unsigned char>(in);
    if (v>1) throw std::runtime_error("Invalid checkpoint flag");
    return v!=0;
}
template<class M> void matrix(std::ostream& out,const Eigen::MatrixBase<M>& m) {
    for(Eigen::Index i=0;i<m.size();++i) put(out,m.derived().coeff(i));
}
template<class M> M matrix(std::istream& in) {
    M value;
    for(Eigen::Index i=0;i<value.size();++i) value.coeffRef(i)=get<double>(in);
    if(!value.allFinite()) throw std::runtime_error("Non-finite checkpoint matrix");
    return value;
}
}  // namespace our_lio::checkpoint
