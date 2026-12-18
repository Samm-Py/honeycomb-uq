// Export the friction factor for honeycomb_uq.CppModel: 2 inputs, TSEs of orders 0 to 6.
#include "honeycomb_uq/export.hpp"
#include "colebrook.hpp"
HONEYCOMB_EXPORT_MODEL(colebrook::FrictionFactor, 2, 6)
