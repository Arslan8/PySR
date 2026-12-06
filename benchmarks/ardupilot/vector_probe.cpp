#include <AP_Math/AP_Math.h>

static Vector3f v(const float* p) { return {p[0],p[1],p[2]}; }
extern "C" void vector_dot(const float* a,const float* b,float* y) {
    y[0] = v(a) * v(b);
}
extern "C" void vector_cross(const float* a,const float* b,float* y) {
    const auto out = v(a) % v(b);
    y[0]=out.x; y[1]=out.y; y[2]=out.z;
}
