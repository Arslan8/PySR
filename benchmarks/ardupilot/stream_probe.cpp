// One upstream object across all input samples. "r" calls its public reset.
#include <AP_Math/AP_Math.h>
#include <Filter/AverageFilter.h>
#include <iomanip>
#include <iostream>
#include <limits>

int main() {
    AverageFilterFloat_Size5 filter;
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    char command;
    while (std::cin >> command) {
        if (command == 'r') {
            filter.reset();
        } else if (command == 'x') {
            float sample;
            if (!(std::cin >> sample)) return 2;
            std::cout << filter.apply(sample) << '\n';
        } else {
            return 2;
        }
    }
    return std::cin.eof() ? 0 : 2;
}
