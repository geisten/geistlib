/*
 * src/base/heap.h — aligned, overflow-checked allocation (AGENT.md §3).
 * Every allocation here frees with safe_free(); all but heap_alloc_large's
 * also free with free().
 */
#pragma once
#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdalign.h>

constexpr int CACHE_LINE_SIZE = 64;

#if defined(__AVX512F__)
constexpr int SIMD_ALIGNMENT = 64;
#elif defined(__AVX__) || defined(__AVX2__)
constexpr int SIMD_ALIGNMENT = 32;
#elif defined(__SSE__) || defined(__SSE2__) || defined(__NEON__)
constexpr int SIMD_ALIGNMENT = 16;
#else
constexpr int SIMD_ALIGNMENT = 8;
#endif

/* Minimum alignment of every allocation: the larger of cache line and SIMD width. */
constexpr int OPTIMAL_ALIGNMENT =
        CACHE_LINE_SIZE > SIMD_ALIGNMENT ? CACHE_LINE_SIZE : SIMD_ALIGNMENT;

static_assert((CACHE_LINE_SIZE & (CACHE_LINE_SIZE - 1)) == 0,
              "CACHE_LINE_SIZE must be a power of 2");
static_assert((SIMD_ALIGNMENT & (SIMD_ALIGNMENT - 1)) == 0, "SIMD_ALIGNMENT must be a power of 2");
static_assert(OPTIMAL_ALIGNMENT >= 8, "OPTIMAL_ALIGNMENT must be at least 8 bytes");

/* `alignment` 0 means OPTIMAL_ALIGNMENT; smaller powers of two are raised to
 * it, non-powers of two fail. Returns nullptr on a zero size, overflow or OOM.
 * On Linux, allocations >= 2 MiB are advised MADV_HUGEPAGE unless
 * GEIST_NO_HUGEPAGE is set. */
void *heap_alloc_aligned(size_t size, size_t alignment);
/* Zeroed count * size bytes; nullptr on overflow or a zero count/size. */
void *heap_calloc_aligned(size_t count, size_t size, size_t alignment);

/* Uninitialized count * size bytes. The product is computed here so the
 * overflow is refused instead of arriving wrapped. Returns nullptr on
 * overflow or on a zero count/size. */
void *heap_alloc_n_aligned(size_t count, size_t size, size_t alignment);

/* heap_alloc_aligned for a block a kernel reads on every token. Where the
 * platform has faster and slower RAM (ESP-IDF: internal RAM and PSRAM) it
 * comes from the faster one while it fits, else as heap_alloc_aligned;
 * everywhere else it is heap_alloc_aligned. */
void *heap_alloc_hot_aligned(size_t size, size_t alignment);

/* Successful heap_alloc_aligned calls since process start. Hot paths are
 * specified allocation-free (include/geist_weight.h, src/engine/sampler.h);
 * a bench or test asserts a zero delta across its measured loop instead of
 * trusting the comment. Monotonic, relaxed — a counter, not a barrier. */
[[nodiscard]] uint64_t heap_alloc_count(void);

/* Test hook: while `on`, every allocation in this header fails and returns
 * nullptr as if memory were exhausted — the only way a test reaches the
 * code that handles that. Process-wide and relaxed; nothing outside tests
 * sets it. */
void heap_fail_allocations(bool on);

/* Test hook for walking every allocation of an error path (#349): the next
 * `n` allocations in this header succeed and every later one fails, until
 * a negative `n` turns it off. A test repeats a call for n = 0, 1, ...
 * until it succeeds, so each allocation inside it fails once. */
void heap_fail_after(int64_t n);

/* Typed array allocation. Count and element size reach the overflow check
 * separately: model-controlled counts (tensor dims, image geometry, KV
 * capacities) must not wrap into a small allocation. */
#define heap_alloc_array_aligned(_type, _num) \
    ((_type *) heap_alloc_n_aligned((_num), sizeof(_type), alignof(_type)))

#define heap_calloc_array_aligned(_type, _num) \
    ((_type *) heap_calloc_aligned((_num), sizeof(_type), alignof(_type)))

/* Long-lived weight-sized buffers (backend repacks, encoder weights): at
 * HEAP_LARGE_MIN and above, an anonymous mmap that safe_free unmaps, so the
 * pages leave the process when the model goes. macOS malloc caches freed
 * large blocks (~1.3 GB after a cpu_neon model destroy, #733). Page-aligned
 * and zero-filled; smaller requests, or alignment above a page, fall back to
 * heap_alloc_aligned. Free with safe_free() only, never free(). */
constexpr size_t HEAP_LARGE_MIN = (size_t) 1u << 20;

void *heap_alloc_large(size_t size, size_t alignment);

/* Release *ptr (free(), or munmap for a heap_alloc_large mapping) and set
 * *ptr = nullptr; tolerates null ptr and null *ptr. */
void safe_free(void **ptr);

/* Grow *buf, an array of *cap elements of `size` bytes aligned to `align`
 * (0 = OPTIMAL_ALIGNMENT), to exactly `need` elements. True without
 * allocating while *cap >= need. heap.h has no realloc: alignment and
 * heap_alloc_large mappings rule it out.
 *
 * heap_grow keeps the *cap elements, and on overflow or OOM returns false
 * with *buf and *cap untouched: for arrays that are appended to (pass a
 * doubled need).
 *
 * heap_scratch_grow drops the contents and frees the old buffer first; on
 * overflow or OOM it returns false with *buf == nullptr and *cap == 0, so
 * every later call retries and a kernel takes its no-scratch fallback until
 * one succeeds (test_linear_fallback_unit). For per-call scratch. */
[[nodiscard]] bool
heap_grow_slow(void **buf, size_t *cap, size_t need, size_t size, size_t align, bool keep);
[[nodiscard]] static inline bool
heap_grow(void **buf, size_t *cap, size_t need, size_t size, size_t align) {
    return *cap >= need || heap_grow_slow(buf, cap, need, size, align, true);
}
[[nodiscard]] static inline bool
heap_scratch_grow(void **buf, size_t *cap, size_t need, size_t size, size_t align) {
    return *cap >= need || heap_grow_slow(buf, cap, need, size, align, false);
}
#define heap_grow_array(_ptr, _cap, _need) \
    heap_grow((void **) &(_ptr), &(_cap), (_need), sizeof *(_ptr), alignof(typeof(*(_ptr))))
#define heap_scratch_grow_array(_ptr, _cap, _need) \
    heap_scratch_grow((void **) &(_ptr), &(_cap), (_need), sizeof *(_ptr), alignof(typeof(*(_ptr))))

/* A thread's high-water scratch buffer: *buf holds *cap elements of `size`
 * bytes. Grows it to at least `count` (contents dropped) and frees it when
 * the thread exits, so a kernel's `static _Thread_local` scratch does not
 * leak with every thread that ends (#100). `buf` must point to a
 * _Thread_local variable. Returns false on overflow or OOM, with *buf ==
 * nullptr and *cap == 0; true without allocating while *cap >= count. */
[[nodiscard]] bool heap_tl_grow(void **buf, size_t *cap, size_t count, size_t size);
/* The steady state (big enough) stays inline: no call on the hot path. */
#define heap_tl_grow_array(_ptr, _cap, _num) \
    ((_cap) >= (_num) || heap_tl_grow((void **) &(_ptr), &(_cap), (_num), sizeof *(_ptr)))
