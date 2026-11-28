/*
 * src/backends/cpu_xtensa/pie_q8.S — int8 x int8 row dot product with the
 * PIE vector extension of the ESP32-S3 (Xtensa LX7). Layer: BACKEND.
 *
 * int32_t cpu_xtensa_pie_q8_dot32(const int8_t *w, const int8_t *x, int pairs);
 *
 * Returns sum(w[i] * x[i]) over pairs * 32 elements. w and x are 16-byte
 * aligned; the loop loads x one vector ahead, so 16 readable bytes follow
 * x[32 * pairs - 1]. Empty on every other target.
 */
#if defined(__XTENSA__)
    .text
    .align  4
    .global cpu_xtensa_pie_q8_dot32
    .type   cpu_xtensa_pie_q8_dot32, @function
cpu_xtensa_pie_q8_dot32:
    entry   a1, 32
    ee.zero.accx
    ee.vld.128.ip   q1, a3, 16
    loopgtz a4, .Lq_end
    ee.vld.128.ip   q0, a2, 16
    ee.vld.128.ip   q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q0, q1
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q1
.Lq_end:
    nop
    nop
    rur.accx_0      a2
    retw.n
    .size   cpu_xtensa_pie_q8_dot32, .-cpu_xtensa_pie_q8_dot32
#endif
