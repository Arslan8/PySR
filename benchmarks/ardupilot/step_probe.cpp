#include <AP_Math/crc.h>

extern "C" void step8(uint32_t state, uint16_t* out) {
    for (unsigned b=0; b<256; ++b) out[b]=crc8_dvb_s2(state,b);
}
extern "C" void step16(uint32_t state, uint16_t* out) {
    for (unsigned b=0; b<256; ++b) out[b]=crc_xmodem_update(state,b);
}
