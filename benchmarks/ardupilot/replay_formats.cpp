// Read the wire schema from the same pinned headers as the Replay executable.
#include <AP_Math/AP_Math.h>
#include <AP_Logger/LogStructure.h>
#include <cstdio>

int main() {
    const LogStructure formats[] = { LOG_COMMON_STRUCTURES };
    for (const auto &f : formats) {
        std::printf("%u\t%u\t%s\t%s\t%s\n", f.msg_type, f.msg_len, f.name, f.format, f.labels);
    }
}
