/*
 * ports/esp32s3 — anonymous mmap on top of the ESP-IDF heap. See sys/mman.h.
 */
#include <sys/mman.h>

#include <errno.h>
#include <string.h>

#include "esp_heap_caps.h"

/* A mapping starts on a page: safe_free (src/base/heap.c) tells one from a
 * malloc block by that, and takes 4096 where sysconf has no page size. */
#define SHIM_PAGE 4096

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void) addr;
    (void) prot;
    (void) off;
    if (!(flags & MAP_ANONYMOUS) || fd >= 0) {
        errno = ENOSYS;
        return MAP_FAILED;
    }
    void *p = heap_caps_aligned_alloc(SHIM_PAGE, len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p == NULL) {
        p = heap_caps_aligned_alloc(SHIM_PAGE, len, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (p == NULL) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    memset(p, 0, len); /* anonymous pages read as zero */
    return p;
}

int munmap(void *addr, size_t len) {
    (void) len;
    heap_caps_free(addr);
    return 0;
}
