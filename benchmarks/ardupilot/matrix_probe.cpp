#include <AP_Math/AP_Math.h>

static Vector3f vec(const float* p) { return {p[0], p[1], p[2]}; }
static Matrix3f mat(const float* p) { return {vec(p), vec(p+3), vec(p+6)}; }
static void store(Vector3f v, float* p) { p[0]=v.x; p[1]=v.y; p[2]=v.z; }

extern "C" void matrix_product(const float* a, const float* b, float* y) {
    const Matrix3f out = mat(a) * mat(b);
    store(out.a, y);
    store(out.b, y+3);
    store(out.c, y+6);
}
extern "C" void matrix_vector(const float* a, const float* b, float* y) {
    store(mat(a) * vec(b), y);
}
extern "C" void transpose_vector(const float* a, const float* b, float* y) {
    store(mat(a).mul_transpose(vec(b)), y);
}
extern "C" void matrix_xy(const float* a, const float* b, float* y) {
    const Vector2f out = mat(a).mulXY(vec(b));
    y[0] = out.x;
    y[1] = out.y;
}
