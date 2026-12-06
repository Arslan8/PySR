// All public arguments other than the buffer and its length are fixed here.
#include <AP_Math/crc.h>

#define WRAP(name, expression) \
    extern "C" uint32_t probe_##name(uint8_t *p, uint8_t n) { return expression; }
WRAP(crc_crc8, crc_crc8(p, n))
WRAP(crc8_generic, crc8_generic(p, n, 0x31))
WRAP(crc8_dvb_s2_update, crc8_dvb_s2_update(0, p, n))
WRAP(crc8_dvb_update, crc8_dvb_update(0, p, n))
WRAP(crc8_maxim, crc8_maxim(p, n))
WRAP(crc8_sae, crc8_sae(p, n))
WRAP(crc_xmodem, crc_xmodem(p, n))
WRAP(crc_crc32, crc_crc32(0, p, n))
WRAP(crc32_small, crc32_small(0, p, n))
WRAP(crc_crc24, crc_crc24(p, n))
WRAP(crc_crc16_ibm, crc_crc16_ibm(0, p, n))
WRAP(crc16_ccitt, crc16_ccitt(p, n, 0))
WRAP(crc16_ccitt_r, crc16_ccitt_r(p, n, 0xffff, 0xffff))
WRAP(crc16_ccitt_GDL90, crc16_ccitt_GDL90(p, n, 0))
WRAP(calc_crc_modbus, calc_crc_modbus(p, n))
WRAP(crc_sum_of_bytes, crc_sum_of_bytes(p, n))
WRAP(crc_sum_of_bytes_16, crc_sum_of_bytes_16(p, n))
WRAP(crc_sum8_with_carry, crc_sum8_with_carry(p, n))
WRAP(crc_fletcher16, crc_fletcher16(p, n))
