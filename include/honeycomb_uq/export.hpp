#pragma once
// Export a scalar-templated SPARROW model through a plain C interface, for honeycomb_uq.CppModel.
//
//   #include "honeycomb_uq/export.hpp"
//   #include "my_model.hpp"
//   HONEYCOMB_EXPORT_MODEL(MyModel, 2, 6)     // 2 inputs, TSEs of orders 0..6
//
// MyModel is default-constructible, and its templated operator() takes std::array<T, DIM> and returns T, for T an
// oti::otinum<DIM, p>, and on std::array<double, DIM> for a plain run. Build the file into a shared library and load it with honeycomb_uq.CppModel(path). One model
// per library: the exported names are fixed. Each order p = 0..MAX_ORDER is compiled once, so compile time and memory
// grow with MAX_ORDER and DIM.
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <cstring>
#include <exception>
#include <type_traits>
#include <utility>
#include "honeycomb_uq/sparrow_adapter.hpp"

#if defined(_WIN32)
#define HONEYCOMB_API extern "C" __declspec(dllexport)
#else
#define HONEYCOMB_API extern "C" __attribute__((visibility("default")))
#endif

namespace honeycomb::uq::detail {

// Version of the C interface below; CppModel refuses a library built for another.
inline constexpr int export_abi_version = 1;

inline void write_error(char* buffer, std::size_t size, const char* message) {
    if (buffer && size) {
        std::strncpy(buffer, message, size - 1);
        buffer[size - 1] = '\0';
    }
}

// full_jets<D, p> for the requested order, p one of 0..MaxOrder; false if the order was not compiled.
template<int D, class Model, int... P>
bool export_jets(std::integer_sequence<int, P...>, const double* x, std::size_t n, int order, double* out) {
    bool found = false;
    auto one = [&](auto p) {
        constexpr int Q = decltype(p)::value;
        if (order != Q) return;
        const auto jets = full_jets<D, Q>(x, n, Model{});
        if (!jets.empty()) std::memcpy(out, jets.data(), jets.size() * sizeof(double));
        found = true;
    };
    (one(std::integral_constant<int, P>{}), ...);
    return found;
}

// The body of honeycomb_jets: 0 on success, 1 for an order not compiled, 2 for a C++ exception (its message in
// `error`), 3 for anything else thrown.
template<int D, int MaxOrder, class Model>
int export_call(const double* x, std::size_t n, int order, double* out, char* error, std::size_t error_size) noexcept {
    static_assert(D >= 1, "HONEYCOMB_EXPORT_MODEL: the model needs at least one input");
    static_assert(MaxOrder >= 0, "HONEYCOMB_EXPORT_MODEL: the highest order cannot be negative");
    static_assert(std::is_default_constructible_v<Model>, "HONEYCOMB_EXPORT_MODEL: the model must be default-constructible");
    try {
        if (n > 0 && (x == nullptr || out == nullptr)) {
            write_error(error, error_size, "null input or output buffer");
            return 2;
        }
        if (!export_jets<D, Model>(std::make_integer_sequence<int, MaxOrder + 1>{}, x, n, order, out)) {
            write_error(error, error_size, "order not compiled into this library");
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_error(error, error_size, e.what());
        return 2;
    } catch (...) {
        write_error(error, error_size, "unknown C++ exception");
        return 3;
    }
}

// The body of honeycomb_values: the model on doubles at n points, a plain run each. 0 on success, 2 for a C++
// exception or a nonfinite input or value (its message in `error`), 3 for anything else thrown.
template<int D, class Model>
int export_values(const double* x, std::size_t n, double* out, char* error, std::size_t error_size) noexcept {
    try {
        if (n > 0 && (x == nullptr || out == nullptr)) {
            write_error(error, error_size, "null input or output buffer");
            return 2;
        }
        for (std::size_t k = 0; k < n; ++k) {
            std::array<double, D> point;
            for (int a = 0; a < D; ++a) {
                if (!std::isfinite(x[k*D + a])) throw std::invalid_argument("nonfinite input");
                point[a] = x[k*D + a];
            }
            const double value = Model{}(point);
            if (!std::isfinite(value)) throw std::runtime_error("the model returned a nonfinite value");
            out[k] = value;
        }
        return 0;
    } catch (const std::exception& e) {
        write_error(error, error_size, e.what());
        return 2;
    } catch (...) {
        write_error(error, error_size, "unknown C++ exception");
        return 3;
    }
}

}  // namespace honeycomb::uq::detail

// The C interface CppModel reads: the version, the number of inputs, the highest order, the TSEs at n points
// (x row-major n by DIM; out row-major n by choose(DIM + order, order), coefficients D^alpha f / alpha! in the
// order of honeycomb_uq.multi_indices), and plain runs, the model on doubles (out: n values).
#define HONEYCOMB_EXPORT_MODEL(MODEL, DIM, MAX_ORDER)                                                         \
    HONEYCOMB_API int honeycomb_abi_version(void) { return honeycomb::uq::detail::export_abi_version; }       \
    HONEYCOMB_API int honeycomb_dimension(void) { return DIM; }                                               \
    HONEYCOMB_API int honeycomb_max_order(void) { return MAX_ORDER; }                                         \
    HONEYCOMB_API int honeycomb_jets(const double* x, std::size_t n, int order, double* out,                  \
                                     char* error, std::size_t error_size) {                                   \
        return honeycomb::uq::detail::export_call<DIM, MAX_ORDER, MODEL>(x, n, order, out, error, error_size); \
    }                                                                                                         \
    HONEYCOMB_API int honeycomb_values(const double* x, std::size_t n, double* out,                           \
                                       char* error, std::size_t error_size) {                                 \
        return honeycomb::uq::detail::export_values<DIM, MODEL>(x, n, out, error, error_size);               \
    }
