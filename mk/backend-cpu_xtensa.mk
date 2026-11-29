# mk/backend-cpu_xtensa.mk — backend for the Xtensa LX7 of the ESP32-S3.
#
# Enabled via `make BACKENDS="cpu_xtensa"`. Registered at runtime in
# src/engine/backend_registry.c under GEIST_BACKEND_CPU_XTENSA. First step of
# the port (docs/ESP32S3.md): cpu_scalar's tables under a name of its own,
# plus the PIE kernel for ternary weights, which is not bound to a dtype yet.
#
# Portable C apart from pie_tern.S, which is empty off Xtensa, so the backend
# builds and runs on any host. The firmware itself is built by ESP-IDF from
# ports/esp32s3/, not by this Makefile.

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
    src/backends/cpu_xtensa/profile.c \
    src/backends/cpu_xtensa/tern_dot.c
