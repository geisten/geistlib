/* The CUDA backend skeleton on a real device:
 *
 *   - buffer upload/download round trips in VRAM (KV_CACHE role) and in
 *     host-visible memory (the default), the latter also through map;
 *   - a view at an offset reads and writes its parent's bytes;
 *   - buffer_copy device to device, and between aliased host memory and
 *     the device;
 *   - memory_info: 0 < free <= total, not unified;
 *   - prims->add on 1, 1000 and 1<<20 elements, in VRAM and in place,
 *     bit-identical to the host's float add.
 *
 * SKIPs (exit 77) when the build has no cuda backend or the machine no
 * NVIDIA driver/device. */
#include "test_helpers.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_util.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define check(ok, what) (g_fail |= geist_expect((ok), (what)))

static struct geist_backend *g_be;

static struct geist_buffer *buf_new(size_t bytes, enum geist_buffer_role role) {
    struct geist_buffer *b = nullptr;
    return g_be->desc->vtbl->buffer_create(g_be, bytes, role, GEIST_MEMORY_AUTO, &b) == GEIST_OK
                   ? b
                   : nullptr;
}

static void test_buffers(void) {
    const struct geist_backend_vtbl *v   = g_be->desc->vtbl;
    constexpr size_t                 N   = 4096;
    uint8_t                         *src = malloc(N), *got = malloc(N);
    for (size_t i = 0; i < N; i++) {
        src[i] = (uint8_t) (i * 131u + 7u);
    }
    /* VRAM and host-visible round trips */
    struct geist_buffer *dev  = buf_new(N, GEIST_BUFFER_KV_CACHE);
    struct geist_buffer *host = buf_new(N, GEIST_BUFFER_SCRATCH);
    check(dev != nullptr && host != nullptr, "buffer_create");
    check(v->buffer_map(dev) == nullptr, "VRAM has no host mapping");
    check(v->buffer_upload(dev, N, src) == GEIST_OK, "upload VRAM");
    memset(got, 0, N);
    check(v->buffer_download(N, got, dev) == GEIST_OK && memcmp(got, src, N) == 0,
          "VRAM round trip");
    check(v->buffer_upload(host, N, src) == GEIST_OK, "upload host-visible");
    const uint8_t *m = v->buffer_map(host);
    check(m != nullptr && memcmp(m, src, N) == 0, "host-visible map sees the upload");
    v->buffer_unmap(host);

    /* a view at an offset */
    struct geist_buffer *view = nullptr;
    check(v->buffer_create_view(g_be, dev, 1000, 96, GEIST_BUFFER_KV_CACHE, &view) == GEIST_OK,
          "buffer_create_view");
    check(v->buffer_create_view(
                  g_be, dev, N - 8, 9, GEIST_BUFFER_KV_CACHE, &(struct geist_buffer *) {nullptr}) ==
                  GEIST_E_INVALID_ARG,
          "a view past its parent is refused");
    memset(got, 0, N);
    check(v->buffer_download(96, got, view) == GEIST_OK && memcmp(got, src + 1000, 96) == 0,
          "view reads its parent at the offset");
    uint8_t ones[96];
    memset(ones, 0xA5, sizeof ones);
    check(v->buffer_upload(view, sizeof ones, ones) == GEIST_OK, "upload into the view");
    check(v->buffer_download(N, got, dev) == GEIST_OK && memcmp(got + 1000, ones, 96) == 0 &&
                  memcmp(got, src, 1000) == 0 && memcmp(got + 1096, src + 1096, N - 1096) == 0,
          "the view wrote its range only");

    /* device to device, aliased host <-> device */
    struct geist_buffer *dev2 = buf_new(N, GEIST_BUFFER_KV_CACHE);
    check(dev2 != nullptr && v->buffer_copy(dev2, 0, dev, 0, N) == GEIST_OK, "copy DtoD");
    memset(got, 0, N);
    check(v->buffer_download(N, got, dev2) == GEIST_OK && memcmp(got + 1000, ones, 96) == 0 &&
                  memcmp(got, src, 1000) == 0,
          "DtoD copied every byte");
    uint8_t             *ext   = malloc(N);
    struct geist_buffer *alias = nullptr;
    check(v->buffer_create_aliased(g_be, ext, N, GEIST_BUFFER_WEIGHT, &alias) == GEIST_OK,
          "buffer_create_aliased");
    check(v->buffer_map(alias) == ext, "aliased map is the host pointer");
    check(v->buffer_copy(alias, 0, dev2, 0, N) == GEIST_OK && memcmp(ext, got, N) == 0,
          "copy device -> aliased host");
    ext[0] ^= 0xFF;
    check(v->buffer_copy(dev2, 0, alias, 0, 1) == GEIST_OK &&
                  v->buffer_download(1, got, dev2) == GEIST_OK && got[0] == ext[0],
          "copy aliased host -> device");
    check(v->buffer_copy(dev2, N - 4, dev, 0, 5) == GEIST_E_INVALID_ARG,
          "a copy past the end is refused");

    struct geist_backend_memory mem;
    check(geist_backend_memory_info(g_be, &mem) == GEIST_OK, "memory_info");
    printf("  memory: %.2f of %.2f GiB free\n",
           (double) mem.free_bytes / (1u << 30),
           (double) mem.total_bytes / (1u << 30));
    check(mem.total_bytes > 0 && mem.free_bytes > 0 && mem.free_bytes <= mem.total_bytes &&
                  !mem.unified_memory,
          "memory_info is sane");

    v->buffer_destroy(g_be, alias);
    v->buffer_destroy(g_be, view);
    v->buffer_destroy(g_be, dev2);
    v->buffer_destroy(g_be, host);
    v->buffer_destroy(g_be, dev);
    free(ext);
    free(src);
    free(got);
}

/* y = a + b in VRAM, then a += b in place in host-visible memory. */
static void test_add(size_t n) {
    const struct geist_backend_vtbl *v   = g_be->desc->vtbl;
    float                           *a   = geist_test_fill(n, 0.37f, 0.3f, 3.0f, 0.5f);
    float                           *b   = geist_test_fill(n, 0.11f, 1.1f, 2.0f, -0.25f);
    float                           *ref = malloc(n * sizeof(float));
    float                           *got = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        ref[i] = a[i] + b[i];
    }
    const size_t         bytes = n * sizeof(float);
    struct geist_buffer *ba    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *bb    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *by    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *bh    = buf_new(bytes, GEIST_BUFFER_ACTIVATION);
    check(ba != nullptr && bb != nullptr && by != nullptr && bh != nullptr, "add buffers");
    check(v->buffer_upload(ba, bytes, (const uint8_t *) a) == GEIST_OK &&
                  v->buffer_upload(bb, bytes, (const uint8_t *) b) == GEIST_OK &&
                  v->buffer_upload(bh, bytes, (const uint8_t *) a) == GEIST_OK,
          "add uploads");
    struct geist_tensor ta = geist_test_tensor_f32(ba, 1, (int64_t) n, 0, 0);
    struct geist_tensor tb = geist_test_tensor_f32(bb, 1, (int64_t) n, 0, 0);
    struct geist_tensor ty = geist_test_tensor_f32(by, 1, (int64_t) n, 0, 0);
    struct geist_tensor th = geist_test_tensor_f32(bh, 1, (int64_t) n, 0, 0);
    check(g_be->desc->prims->add(g_be, &ta, &tb, &ty) == GEIST_OK, "add dispatch (VRAM)");
    check(v->buffer_download(bytes, (uint8_t *) got, by) == GEIST_OK, "add download");
    const bool same = memcmp(got, ref, bytes) == 0;
    check(g_be->desc->prims->add(g_be, &th, &tb, &th) == GEIST_OK, "add dispatch (in place)");
    const float *h      = v->buffer_map(bh);
    const bool   same_h = h != nullptr && memcmp(h, ref, bytes) == 0;
    printf("  add n=%-8zu VRAM %s, in place host-visible %s\n",
           n,
           same ? "exact" : "DIFFERS",
           same_h ? "exact" : "DIFFERS");
    check(same, "add in VRAM is the host's float add");
    check(same_h, "add in place is the host's float add");
    struct geist_tensor bad = ty;
    bad.shape[0]            = (int64_t) n + 1;
    check(g_be->desc->prims->add(g_be, &ta, &tb, &bad) == GEIST_E_INVALID_ARG,
          "add refuses a view past its buffer");
    v->buffer_destroy(g_be, ba);
    v->buffer_destroy(g_be, bb);
    v->buffer_destroy(g_be, by);
    v->buffer_destroy(g_be, bh);
    free(a);
    free(b);
    free(ref);
    free(got);
}

int main(void) {
    enum geist_status s = geist_backend_create("cuda", nullptr, nullptr, &g_be);
    if (s == GEIST_E_NOT_FOUND || s == GEIST_E_UNSUPPORTED) {
        printf("  (%s)\n", geist_last_create_error());
        GEIST_SKIP("CUDA backend unavailable");
    }
    if (s != GEIST_OK || g_be == nullptr) {
        fprintf(stderr, "FAIL: CUDA create: %s\n", geist_last_create_error());
        return GEIST_TEST_FAIL;
    }
    test_buffers();
    test_add(1);
    test_add(1000);
    test_add((size_t) 1 << 20);
    struct geist_tensor none = {0};
    check(g_be->desc->prims->silu(g_be, &none, &none) == GEIST_E_UNSUPPORTED,
          "an unimplemented primitive says so");
    geist_backend_destroy(g_be);
    if (g_fail == 0) {
        printf("PASS: cuda backend skeleton\n");
    }
    return g_fail != 0 ? GEIST_TEST_FAIL : GEIST_TEST_PASS;
}
