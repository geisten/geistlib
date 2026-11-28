/*
 * ports/esp32s3 — <sys/mman.h> for a chip without virtual memory.
 *
 * The library takes its large blocks from anonymous mmap. Here they come
 * from the external RAM (PSRAM), internal RAM when there is none. Mapping a
 * file is not possible: a model is read from memory the caller provides
 * (flash mapped with esp_partition_mmap, or an embedded file).
 */
#ifndef GEIST_PORT_ESP32S3_SYS_MMAN_H
#define GEIST_PORT_ESP32S3_SYS_MMAN_H

#include <stddef.h>
#include <sys/types.h>

#define PROT_NONE       0
#define PROT_READ       1
#define PROT_WRITE      2
#define MAP_SHARED      1
#define MAP_PRIVATE     2
#define MAP_ANONYMOUS   0x20
#define MAP_ANON        MAP_ANONYMOUS
#define MAP_FAILED      ((void *) -1)
#define MADV_NORMAL     0
#define MADV_RANDOM     1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED   3
#define MADV_DONTNEED   4
#define MADV_HUGEPAGE   14

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off);
int   munmap(void *addr, size_t len);
int   madvise(void *addr, size_t len, int advice);

#endif /* GEIST_PORT_ESP32S3_SYS_MMAN_H */
