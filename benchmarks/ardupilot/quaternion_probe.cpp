#include <AP_Math/AP_Math.h>

extern "C" void quaternion_product(const float* a,const float* b,float* y) {
    const Quaternion left(a[0],a[1],a[2],a[3]), right(b[0],b[1],b[2],b[3]);
    const Quaternion out = left * right;
    y[0]=out.q1; y[1]=out.q2; y[2]=out.q3; y[3]=out.q4;
}

extern "C" void quaternion_rotate(const float* a,const float* b,float* y) {
    const Quaternion q(a[0],a[1],a[2],a[3]);
    const auto out = q * Vector3f(b[0],b[1],b[2]);
    y[0]=out.x; y[1]=out.y; y[2]=out.z;
}
