// Link colebrook::friction_factor for honeycomb_uq.CppModel: 2 inputs, TSEs of orders 0 to 6.
#include <array>
#include "honeycomb_uq/export.hpp"
#include "colebrook.hpp"

// The wrapper: default-constructible, and its operator() takes the inputs as std::array<T, 2> and returns one T.
struct FrictionFactor {
    template<class T>
    T operator()(const std::array<T, 2>& x) const {
        return colebrook::friction_factor(x[0], x[1]);   // x[0] = Re, x[1] = eps/D
    }
};

HONEYCOMB_EXPORT_MODEL(FrictionFactor, 2, 6)
