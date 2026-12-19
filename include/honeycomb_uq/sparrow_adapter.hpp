#pragma once

#include <array>
#include <cmath>
#include <vector>
#include "otinum/otinum.hpp"
#include "honeycomb_uq/atlas.hpp"

namespace honeycomb::uq {

// Any compatible scalar-templated model can use this adapter in its own C++ module.
// Returned coefficients are already divided by alpha!; do not divide again.
template<int D, int P, class Model>
std::vector<double> full_jets(const double* anchors, std::size_t count, Model model) {
    using T = oti::otinum<D, P>;
    const auto indices = multi_indices(D, P);
    if (count > std::numeric_limits<std::size_t>::max() / indices.size())
        throw std::length_error("jet storage overflow");
    std::vector<double> result(count * indices.size());
    for (std::size_t k = 0; k < count; ++k) {
        std::array<T, D> x;
        for (int a = 0; a < D; ++a) {
            if (!std::isfinite(anchors[k*D+a])) throw std::invalid_argument("nonfinite anchor");
            if constexpr (P == 0) x[a] = T(anchors[k*D+a]);
            else x[a] = T::variable(a, anchors[k*D+a]);
        }
        const T y = model(x);
        for (std::size_t j = 0; j < indices.size(); ++j) {
            typename T::alpha_type alpha{};
            for (int a = 0; a < D; ++a) alpha[a] = indices[j][a];
            const double value = y.coeff(alpha);
            if (!std::isfinite(value)) throw std::runtime_error("SPARROW returned a nonfinite coefficient");
            result[k*indices.size()+j] = value;
        }
    }
    return result;
}

// Physical dimension is runtime-sized; only retained rank R enters the algebra.
// Each basis is row-major D by R. Mixed terms are propagated in one execution.
template<int R, int P, class Model>
std::vector<double> directional_jets(const double* anchors, std::size_t count,
                                    int dimension, const double* bases, Model model) {
    using T = oti::otinum<R,P>;
    if (dimension < R) throw std::invalid_argument("rank exceeds physical dimension");
    const auto indices = multi_indices(R,P);
    if (count > std::numeric_limits<std::size_t>::max()/indices.size() ||
        count > std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(dimension)/R)
        throw std::length_error("directional jet storage overflow");
    std::vector<double> result(count*indices.size());
    std::vector<T> x(dimension);
    for (std::size_t k = 0; k < count; ++k) {
        for (int a = 0; a < dimension; ++a) {
            const double anchor = anchors[k*dimension+a];
            if (!std::isfinite(anchor)) throw std::invalid_argument("nonfinite anchor");
            x[a] = T(anchor);
            for (int j = 0; j < R; ++j) {
                const double b = bases[(k*dimension+a)*R+j];
                if (!std::isfinite(b)) throw std::invalid_argument("nonfinite direction");
                if constexpr (P > 0) x[a] = x[a]+b*T::variable(j,0.);
            }
        }
        const T y = model(x);
        for (std::size_t j = 0; j < indices.size(); ++j) {
            typename T::alpha_type alpha{};
            for (int a = 0; a < R; ++a) alpha[a] = indices[j][a];
            const double value = y.coeff(alpha);
            if (!std::isfinite(value)) throw std::runtime_error("SPARROW returned a nonfinite coefficient");
            result[k*indices.size()+j] = value;
        }
    }
    return result;
}

namespace models {
struct Quadratic {
    template<class Container> auto operator()(const Container& x) const {
        typename Container::value_type y = 0;
        for (const auto& v : x) y = y + v*v;
        return y;
    }
};
struct Polynomial {
    template<class Container> auto operator()(const Container& x) const {
        return 1 + x[0] + 2*x[1] + x[0]*x[0] + x[0]*x[1] + 2*x[1]*x[1];
    }
};
struct Ishigami {
    template<class Container> auto operator()(const Container& x) const {
        using std::sin; using oti::sin;
        const auto s1 = sin(x[0]), s2 = sin(x[1]);
        return s1 + 7*s2*s2 + 0.1*x[2]*x[2]*x[2]*x[2]*s1;
    }
};
struct Exponential {
    template<class Container> auto operator()(const Container& x) const {
        using std::exp; using oti::exp;
        return exp(x[0]);
    }
};
// Three plane waves at 120 degrees, wave number 2 pi: a hexagonal (honeycomb) pattern, used by the workflow tutorial.
struct Honeycomb {
    template<class Container> auto operator()(const Container& x) const {
        using std::cos; using oti::cos;
        constexpr double k = 6.283185307179586476925;     // 2 pi
        constexpr double s = 0.8660254037844386467637;    // sqrt(3)/2
        return (cos(k*x[0]) + cos(k*(-0.5*x[0] + s*x[1])) + cos(k*(-0.5*x[0] - s*x[1])))*(1.0/3.0);
    }
};
// Dense, orthonormal ridge directions, used by the reproducible directional tutorial.
struct RidgePolynomial {
    template<class Container> auto operator()(const Container& x) const {
        using T = typename Container::value_type;
        const double d = static_cast<double>(x.size());
        T u = 0, v = 0;
        for (std::size_t a = 0; a < x.size(); ++a) {
            u = u+x[a]/std::sqrt(d);
            v = v+x[a]*(static_cast<double>(a)-(d-1)/2)/std::sqrt(d*(d*d-1)/12);
        }
        return 1+u+2*v+u*u+u*v+2*v*v;
    }
};
// The honeycomb function of RidgePolynomial's two directions, plus a small bowl 0.003 |x|^2 in every input: a response
// that varies mostly along a plane, used by the many-inputs tutorial.
struct HoneycombRidge {
    template<class Container> auto operator()(const Container& x) const {
        using T = typename Container::value_type;
        const double d = static_cast<double>(x.size());
        T u = 0, v = 0, q = 0;
        for (std::size_t a = 0; a < x.size(); ++a) {
            u = u+x[a]/std::sqrt(d);
            v = v+x[a]*(static_cast<double>(a)-(d-1)/2)/std::sqrt(d*(d*d-1)/12);
            q = q+x[a]*x[a];
        }
        const std::array<T,2> plane{u, v};
        return Honeycomb{}(plane)+0.003*q;
    }
};
} // namespace models
} // namespace honeycomb::uq
