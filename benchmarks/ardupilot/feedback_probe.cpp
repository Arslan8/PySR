#include <Filter/LowPassFilter2p.h>

extern "C" void* create_filter(float hz, float cutoff) {
    return new LowPassFilter2pFloat(hz, cutoff);
}
extern "C" void destroy_filter(void* p) { delete static_cast<LowPassFilter2pFloat*>(p); }
extern "C" void reset_filter(void* p) { static_cast<LowPassFilter2pFloat*>(p)->reset(); }
extern "C" float apply_filter(void* p, float x) { return static_cast<LowPassFilter2pFloat*>(p)->apply(x); }
