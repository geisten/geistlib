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

/* Only what the library's sources use on this target. No MADV_*: the
 * library advises a mapping only where the constant is defined. */
#define PROT_READ     1
#define PROT_WRITE    2
#define MAP_PRIVATE   2
#define MAP_ANONYMOUS 0x20
#define MAP_FAILED    ((void *) -1)

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off);
int   munmap(void *addr, size_t len);

#endif /* GEIST_PORT_ESP32S3_SYS_MMAN_H */
