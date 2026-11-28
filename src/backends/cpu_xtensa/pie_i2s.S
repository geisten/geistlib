/*
 * src/backends/cpu_xtensa/pie_i2s.S — I2_S row dot product with the PIE
 * vector extension of the ESP32-S3 (Xtensa LX7). Layer: BACKEND.
 *
 * int32_t cpu_xtensa_pie_i2s_dot128(const uint8_t *row, const int8_t *xq,
 *                                   int groups, const uint32_t *mask03);
 *
 * Returns sum(code[i] * xq[i]) over groups * 128 weights. One group is 32
 * weight bytes (two vectors w0, w1) and 128 activations (eight vectors, read
 * in order): the field at bits 6-7 of w0 meets xq[0..15], that of w1
 * xq[16..31], then bits 4-5, 2-3 and 0-1 likewise. The 32-bit shift drags
 * bits across byte borders; the mask 0x03 removes them. Preconditions:
 * internal.h. Empty on every other target.
 */
#if defined(__XTENSA__)
    .text
    .align  4
    .global cpu_xtensa_pie_i2s_dot128
    .type   cpu_xtensa_pie_i2s_dot128, @function
cpu_xtensa_pie_i2s_dot128:
    entry   a1, 32
    movi.n  a8, 2
    movi.n  a9, 4
    movi.n  a10, 6
    ee.vldbc.32     q7, a5
    ee.zero.accx
    ee.vld.128.ip   q1, a3, 16
    loopgtz a4, .Li_end
    ee.vld.128.ip   q0, a2, 16
    ee.vld.128.ip   q3, a2, 16
    wsr.sar         a10
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    ee.vsr.32       q2, q3
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    wsr.sar         a9
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    ee.vsr.32       q2, q3
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    wsr.sar         a8
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    ee.vsr.32       q2, q3
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    ee.andq         q2, q0, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    ee.andq         q2, q3, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
.Li_end:
    nop
    nop
    rur.accx_0      a2
    retw.n
    .size   cpu_xtensa_pie_i2s_dot128, .-cpu_xtensa_pie_i2s_dot128
#endif
