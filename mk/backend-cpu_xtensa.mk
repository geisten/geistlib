# mk/backend-cpu_xtensa.mk — backend for the Xtensa LX7 of the ESP32-S3.
#
# Enabled via `make BACKENDS="cpu_xtensa"`. Registered at runtime in
# src/engine/backend_registry.c under GEIST_BACKEND_CPU_XTENSA. cpu_scalar's
# tables under a name of its own, plus kernels for I2_S and dense F16 weights
# (docs/ESP32S3.md).
#
# Portable C apart from the pie_*.S kernels, which only the firmware build
# compiles (ports/esp32s3/, by ESP-IDF, not by this Makefile); each has a C
# twin, so the backend builds and runs on any host.

# cpu_xtensa borrows cpu_scalar's resolver, primitives and fused table, so
# its units are compiled in even when cpu_scalar is not a selected backend.
ifeq ($(filter cpu_scalar,$(BACKENDS)),)
include mk/backend-cpu_scalar.mk
endif

BACKEND_SOURCES += \
    src/backends/cpu_xtensa/attention.c \
    src/backends/cpu_xtensa/backend.c \
    src/backends/cpu_xtensa/elementwise.c \
    src/backends/cpu_xtensa/linear_f16.c \
    src/backends/cpu_xtensa/linear_i2s.c \
    src/backends/cpu_xtensa/profile.c
