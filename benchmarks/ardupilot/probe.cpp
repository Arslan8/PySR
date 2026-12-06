// Thin public-API adapter. Each input line starts an independent observation.
#include <AP_Math/AP_Math.h>
#include <Filter/AverageFilter.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string task = argv[1];
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    float a, b, c, d, e;
    while (std::cin >> a >> b) {
        float result;
        if (task == "norm2") {
            result = Vector2f(a, b).length_squared();
        } else if (task == "dot2" || task == "cross2") {
            if (!(std::cin >> c >> d)) return 2;
            const Vector2f left(a, b), right(c, d);
            result = task == "dot2" ? left * right : left % right;
        } else if (task == "average2" || task == "average5") {
            AverageFilterFloat_Size5 filter;
            filter.reset();
            filter.apply(a);
            result = filter.apply(b);
            if (task == "average5") {
                if (!(std::cin >> c >> d >> e)) return 2;
                filter.apply(c);
                filter.apply(d);
                result = filter.apply(e);
            }
        } else {
            return 2;
        }
        std::cout << result << '\n';
    }
    return std::cin.eof() ? 0 : 2;
}
