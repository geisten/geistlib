# CUDA backend (skeleton, docs/BACKENDS.md). libcuda is dlopen'd at runtime
# (no link-time dependency, no CUDA toolkit for the build): the backend
# declares the driver API it calls itself (src/backends/cuda/cu_internal.h).
# Kernels: src/backends/cuda/kernels/*.cu are compiled to PTX and committed
# as *_ptx.h headers — `make cuda-kernels` (needs the pinned nvcc, see
# NVCC_VERSION) regenerates them; end-user builds never invoke nvcc. The
# driver JIT-compiles the PTX for the card when the module loads, so one
# compute_75 PTX runs on Turing and every later GPU.
BACKEND_SOURCES += src/backends/cuda/backend.c
LDLIBS += -ldl

CUDA_CU := $(wildcard src/backends/cuda/kernels/*.cu)
# Pinned compiler: another nvcc emits different (equivalent) PTX for the
# same source, so the checked-in headers would churn with whoever
# regenerated them last. 12.4 is Ubuntu 24.04's nvidia-cuda-toolkit.
# NVCC_VERSION_CHECK=0 skips the check (for experiments, never commits).
NVCC ?= nvcc
NVCC_VERSION := V12.4.131
NVCC_ARCH := compute_75
NVCC_VERSION_CHECK ?= 1
.PHONY: cuda-kernels
cuda-kernels:
	@if [ "$(NVCC_VERSION_CHECK)" != 0 ]; then \
	  have=$$($(NVCC) --version 2>/dev/null | sed -n 's/.*release [0-9.]*, \(V[0-9.]*\).*/\1/p'); \
	  if [ "$$have" != "$(NVCC_VERSION)" ]; then \
	    echo "cuda-kernels: $(NVCC) is '$$have'," >&2; \
	    echo "  the headers are pinned to '$(NVCC_VERSION)' (see mk/backend-cuda.mk)." >&2; \
	    echo "  NVCC_VERSION_CHECK=0 overrides; do not commit headers built that way." >&2; \
	    exit 1; \
	  fi; \
	fi
	@set -e; for f in $(CUDA_CU); do \
	  out="$${f%.cu}_ptx.h"; sym=$$(basename $${f%.cu})_ptx; \
	  $(NVCC) -ptx -arch=$(NVCC_ARCH) -O3 "$$f" -o "$$out.ptx"; \
	  { echo "/* generated from $$f — make cuda-kernels */"; \
	    echo "#pragma GCC diagnostic push"; \
	    echo "#pragma GCC diagnostic ignored \"-Woverlength-strings\""; \
	    echo "static const char $$sym[] ="; \
	    sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/        "/' -e 's/$$/\\n"/' "$$out.ptx"; \
	    echo "        ;"; \
	    echo "#pragma GCC diagnostic pop"; } > "$$out"; \
	  rm -f "$$out.ptx"; echo "  $$out"; \
	done
