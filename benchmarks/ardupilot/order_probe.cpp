#include <Filter/ModeFilter.h>
#include <cstddef>

// A new upstream instance starts each episode, including its eviction phase.
template <uint8_t N>
static void episode(uint8_t rank, const int16_t* x, size_t n, int16_t* y) {
    ModeFilter<int16_t,N> filter(rank);
    for (size_t i=0; i<n; ++i) {
        y[i]=filter.apply(x[i]);
    }
}
extern "C" void order3(uint8_t r, const int16_t* x, size_t n, int16_t* y) {
    episode<3>(r,x,n,y);
}
extern "C" void order5(uint8_t r, const int16_t* x, size_t n, int16_t* y) {
    episode<5>(r,x,n,y);
}
