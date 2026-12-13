/*
 * src/backends/cuda/kernels/ew.cu — F32 elementwise kernels of the CUDA
 * backend. `make cuda-kernels` compiles this file to PTX (the pinned nvcc,
 * mk/backend-cuda.mk) into ew_ptx.h, which the build embeds; the driver
 * JIT-compiles the PTX for the card at load. extern "C": the backend looks
 * the kernels up by these names (cuModuleGetFunction).
 */

/* y[i] = a[i] + b[i], i < n; a grid-stride loop, any launch geometry.
 * y may alias a or b. Plain IEEE add (no -use_fast_math): bit-identical to
 * the host's float add. */
extern "C" __global__ void geist_add_f32(const float *a,
                                         const float *b,
                                         float       *y,
                                         unsigned long long n) {
    const unsigned long long stride = (unsigned long long) gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        y[i] = a[i] + b[i];
    }
}
