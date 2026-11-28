/*
 * src/backends/cpu_xtensa/pie_tern.S — ternary dot product with the PIE
 * vector extension of the ESP32-S3 (Xtensa LX7). Layer: BACKEND.
 *
 * int32_t cpu_xtensa_pie_tern_dot64(const uint8_t *row, const int8_t *x,
 *                                   int blocks, const uint32_t *mask03);
 *
 * Returns sum(code[i] * x[i]) over blocks * 64 weights; the caller subtracts
 * sum(x) to get sum(weight[i] * x[i]). Storage and preconditions:
 * internal.h. Empty on every other target.
 */
#if defined(__XTENSA__)
    .text
    .align  4
    .global cpu_xtensa_pie_tern_dot64
    .type   cpu_xtensa_pie_tern_dot64, @function
cpu_xtensa_pie_tern_dot64:
    entry   a1, 32
    movi.n  a8, 2
    movi.n  a9, 4
    movi.n  a10, 6
    ee.vldbc.32     q7, a5
    ee.zero.accx
    ee.vld.128.ip   q1, a3, 16
    loopgtz a4, .Lt_end
    ee.vld.128.ip   q0, a2, 16
    ee.andq         q2, q0, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    wsr.sar         a8
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    wsr.sar         a9
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
    wsr.sar         a10
    ee.vsr.32       q2, q0
    ee.andq         q2, q2, q7
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
.Lt_end:
    nop
    nop
    rur.accx_0      a2
    retw.n
    .size   cpu_xtensa_pie_tern_dot64, .-cpu_xtensa_pie_tern_dot64
#endif
