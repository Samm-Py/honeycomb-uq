// Frozen arithmetic of the original fused lookup/evaluation for a rank-2,
// quadratic directional atlas. Shared library loaded only by the benchmark.
#include <cstddef>
#include <limits>
extern "C" void reference(const double* x, const double* anchors, const double* maps,
                           const double* coefficients, std::size_t n, std::size_t kmax,
                           int d, double* out, std::size_t* ids) {
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t nearest = 0;
        long double best = std::numeric_limits<long double>::infinity();
        for (std::size_t k = 0; k < kmax; ++k) {
            long double distance = 0;
            for (int a = 0; a < d; ++a) {
                const long double dx = static_cast<long double>(x[i*d+a])-anchors[k*d+a];
                distance += dx*dx;
            }
            if (distance < best) { best = distance; nearest = k; }
        }
        double t[2] = {};
        for (int r = 0; r < 2; ++r)
            for (int a = 0; a < d; ++a)
                t[r] += maps[(nearest*2+r)*d+a]*(x[i*d+a]-anchors[nearest*d+a]);
        const double* c = coefficients+nearest*6;
        double value = c[0];
        const double monomials[]{1, t[0], t[1], t[0]*t[0], t[1]*t[0], t[1]*t[1]};
        for (int j = 1; j < 6; ++j) value += c[j]*monomials[j];
        out[i] = value; ids[i] = nearest;
    }
}
