#include <AP_Math/AP_Math.h>

static void store(const Matrix3f& m,float* y) {
    const Vector3f rows[] = {m.a, m.b, m.c};
    for (unsigned i=0;i<3;i++) {
        y[3*i]=rows[i].x; y[3*i+1]=rows[i].y; y[3*i+2]=rows[i].z;
    }
}
extern "C" void matrix_euler(const float* x,float* y) {
    Matrix3f m; m.from_euler(x[0],x[1],x[2]); store(m,y);
}
extern "C" void matrix_euler312(const float* x,float* y) {
    Matrix3f m; m.from_euler312(x[0],x[1],x[2]); store(m,y);
}
