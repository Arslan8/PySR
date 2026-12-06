// ABI bindings for repeated in-process calls into pinned ArduPilot C++ source.
#include <AP_Math/AP_Math.h>
#include <Filter/AverageFilter.h>

extern "C" float squared_length(float x, float y) {
    return Vector2f(x, y).length_squared();
}

extern "C" void* create_average() { return new AverageFilterFloat_Size5(); }
extern "C" void destroy_average(void* p) { delete static_cast<AverageFilterFloat_Size5*>(p); }
extern "C" void reset_average(void* p) { static_cast<AverageFilterFloat_Size5*>(p)->reset(); }
extern "C" float apply_average(void* p, float x) {
    return static_cast<AverageFilterFloat_Size5*>(p)->apply(x);
}
