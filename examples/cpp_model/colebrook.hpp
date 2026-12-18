#pragma once
// The Darcy friction factor f of a full pipe in turbulent flow, from the Colebrook equation
//     1/sqrt(f) = -2 log10( (eps/D)/3.7 + 2.51/(Re sqrt(f)) ),
// written once for any number type: double for a plain run, oti::otinum<2, p> for a TSE of order p.
// Inputs: x[0] = Re, the Reynolds number; x[1] = eps/D, the pipe's relative roughness.
#include <cmath>
#include "otinum/otinum.hpp"

namespace colebrook {

// Two helpers for code that runs on both types: a number's value, and the order of its TSE (0 for a double).
inline double value(double v) { return v; }
template<int M, int N> double value(const oti::otinum<M, N>& v) { return v.real(); }
template<class T> constexpr int order = 0;
template<int M, int N> constexpr int order<oti::otinum<M, N>> = N;

// The residual of the equation for w = 1/sqrt(f): zero at the solution.
template<class W, class X>
auto residual(const W& w, const X& Re, const X& roughness) {
    using std::log10; using oti::log10;
    return w + 2.0*log10(roughness/3.7 + 2.51*w/Re);
}

struct FrictionFactor {
    template<class Inputs> auto operator()(const Inputs& x) const {
        using T = typename Inputs::value_type;
        const double Re = value(x[0]), roughness = value(x[1]);

        // 1. The value: solve for w = 1/sqrt(f) in doubles, by fixed-point iteration, to about machine precision.
        double w0 = 7.0;
        for (int k = 0; k < 100; ++k) {
            const double next = -2.0*std::log10(roughness/3.7 + 2.51*w0/Re);
            const bool done = std::abs(next - w0) <= 1e-14*std::abs(next);
            w0 = next;
            if (done) break;
        }

        // 2. The derivatives, by the residual method: one correction per order, with the Jacobian dR/dw at the
        //    solution. Each correction makes one more order exact; the value stays w0.
        const double jacobian = 1.0 + (2.0/std::log(10.0))*(2.51/Re)/(roughness/3.7 + 2.51*w0/Re);
        T w = 0*x[0] + w0;
        for (int k = 0; k < order<T>; ++k) {
            const auto r = residual(w, x[0], x[1]);
            w = w - (r - value(r))/jacobian;
        }
        return 1.0/(w*w);
    }
};

}  // namespace colebrook
