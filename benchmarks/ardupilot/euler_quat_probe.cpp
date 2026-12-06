#include <AP_Math/AP_Math.h>

static void store(const Quaternion& q,float* y) {
    y[0]=q.q1; y[1]=q.q2; y[2]=q.q3; y[3]=q.q4;
}
extern "C" void quat_euler(const float* x,float* y) {
    Quaternion q; q.from_euler(x[0],x[1],x[2]); store(q,y);
}
extern "C" void quat_euler_vector(const float* x,float* y) {
    Quaternion q; q.from_euler(Vector3f(x[0],x[1],x[2])); store(q,y);
}
