// Data for Tutorial 4's figure of the two routes to the friction factor's TSE (not needed for a model of your own):
// the TSE of order 6 at Re = 1e5, eps/D = 4.5e-4, (a) after each iteration of the solver run on SPARROW numbers, and
// (b) after each correction of the residual method, as in colebrook.hpp. Prints one line per snapshot: a label, a
// count, then the 28 coefficients D^alpha f/alpha! in the order of honeycomb_uq.multi_indices(2, 6).
#include <cstdio>
#include <vector>
#include "honeycomb_uq/sparrow_adapter.hpp"
#include "colebrook.hpp"

using honeycomb::uq::full_jets;

void print(const char* label, int count, const std::vector<double>& c) {
    std::printf("%s %d", label, count);
    for (double v : c) std::printf(" %.17g", v);
    std::printf("\n");
}

int main() {
    const double anchor[2] = {1e5, 4.5e-4};
    // The fixed-point map w <- w - R(w) = -2 log10(...), run on SPARROW numbers from w = 7 for n iterations, with no
    // stopping test (n = 60: the reference, converged in every order).
    for (int n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 60}) {
        print(n == 60 ? "reference" : "iteration", n, full_jets<2, 6>(anchor, 1, [n](const auto& x) {
            auto w = 0*x[0] + 7.0;
            for (int k = 0; k < n; ++k) w = w - colebrook::residual(w, x[0], x[1]);
            return 1.0/(w*w);
        }));
    }
    // Where a stopping test on the value alone stops: the first iteration whose change is below tol.
    for (double tol : {1e-6, 1e-12}) {
        double w = 7.0;
        int n = 0;
        for (bool done = false; !done; ++n) {
            const double next = w - colebrook::residual(w, anchor[0], anchor[1]);
            done = std::abs(next - w) <= tol*std::abs(next);
            w = next;
        }
        std::printf("stop %.0e %d\n", tol, n);
    }
    // The residual method of colebrook.hpp, stopped after k corrections.
    for (int k = 0; k <= 6; ++k) {
        print("correction", k, full_jets<2, 6>(anchor, 1, [k](const auto& x) {
            const double Re = colebrook::value(x[0]), roughness = colebrook::value(x[1]);
            double w0 = 7.0;
            for (int i = 0; i < 100; ++i) w0 = -2.0*std::log10(roughness/3.7 + 2.51*w0/Re);
            const double jacobian = 1.0 + (2.0/std::log(10.0))*(2.51/Re)/(roughness/3.7 + 2.51*w0/Re);
            auto w = 0*x[0] + w0;
            for (int i = 0; i < k; ++i) {
                const auto r = colebrook::residual(w, x[0], x[1]);
                w = w - (r - colebrook::value(r))/jacobian;
            }
            return 1.0/(w*w);
        }));
    }
}
