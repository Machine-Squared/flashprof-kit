// gpubw: VRAM and PCIe bandwidth ceilings. Run with nothing else on the GPU.
//   nvcc -O3 -arch=native -o gpubw gpubw.cu
//   ./gpubw [VRAM_MIB=2048] [HOST_MIB=1024] [REPS=10]
// VRAM: read kernel (16-byte loads, one sum per thread), write kernel, device-to-device copy (bytes = read + write).
// PCIe: pinned host <-> device copies one way at a time and both ways at once, pageable host -> device.
// Best of REPS, timed with CUDA events. GB = 1e9 bytes.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void kread(const int4 * __restrict__ p, size_t n, int * out) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        int4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) *out = acc;   // practically never true; keeps the loads
}
__global__ void kwrite(int4 * __restrict__ p, size_t n, int v) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = make_int4(v, v, v, v);
}

int main(int argc, char ** argv) {
    size_t vbytes = (size_t) (argc > 1 ? atol(argv[1]) : 2048) << 20;
    size_t hbytes = (size_t) (argc > 2 ? atol(argv[2]) : 1024) << 20;
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int sms = pr.multiProcessorCount;
    printf("device %s, %d SMs, %.1f GiB, bus %d-bit\n", pr.name, sms, pr.totalGlobalMem / 1073741824.0, pr.memoryBusWidth);
    char *d, *d2, *hp, *hp2, *hpg; int * dout;
    CK(cudaMalloc(&d, vbytes)); CK(cudaMalloc(&d2, vbytes)); CK(cudaMalloc(&dout, 4));
    CK(cudaMallocHost(&hp, hbytes)); CK(cudaMallocHost(&hp2, hbytes));
    hpg = (char *) malloc(hbytes); memset(hpg, 1, hbytes); memset(hp, 1, hbytes); memset(hp2, 1, hbytes);
    CK(cudaMemset(d, 1, vbytes)); CK(cudaMemset(d2, 1, vbytes));
    cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    size_t n4 = vbytes / 16;
    auto timeit = [&](const char * name, double bytes, auto fn) {
        float best = 1e30f;
        for (int r = 0; r < reps + 1; r++) {   // first rep = warm-up
            CK(cudaEventRecord(a, s1)); fn(); CK(cudaEventRecord(b, s1)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (r > 0 && ms < best) best = ms;
        }
        printf("%-34s %8.1f GB/s  (%.3f ms for %.0f MiB)\n", name, bytes / (best * 1e-3) / 1e9, best, bytes / 1048576.0);
    };
    timeit("VRAM read (kernel)", (double) vbytes, [&] { kread<<<sms * 8, 512, 0, s1>>>((const int4 *) d, n4, dout); });
    timeit("VRAM write (kernel)", (double) vbytes, [&] { kwrite<<<sms * 8, 512, 0, s1>>>((int4 *) d, n4, 3); });
    timeit("VRAM copy D2D (read+write)", 2.0 * vbytes, [&] { CK(cudaMemcpyAsync(d2, d, vbytes, cudaMemcpyDeviceToDevice, s1)); });
    timeit("PCIe H2D pinned", (double) hbytes, [&] { CK(cudaMemcpyAsync(d, hp, hbytes, cudaMemcpyHostToDevice, s1)); });
    timeit("PCIe D2H pinned", (double) hbytes, [&] { CK(cudaMemcpyAsync(hp, d, hbytes, cudaMemcpyDeviceToHost, s1)); });
    timeit("PCIe both ways pinned (sum)", 2.0 * hbytes, [&] {
        cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); CK(cudaEventRecord(e, s1));
        CK(cudaStreamWaitEvent(s2, e, 0));
        CK(cudaMemcpyAsync(d, hp, hbytes, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(hp2, d2, hbytes, cudaMemcpyDeviceToHost, s2));
        CK(cudaEventRecord(e, s2)); CK(cudaStreamWaitEvent(s1, e, 0)); CK(cudaEventDestroy(e));
    });
    timeit("PCIe H2D pageable", (double) hbytes, [&] { CK(cudaMemcpyAsync(d, hpg, hbytes, cudaMemcpyHostToDevice, s1)); });
    for (size_t kb : {64, 512, 4096}) {
        char nm[64]; snprintf(nm, sizeof nm, "PCIe H2D pinned, %zu KiB pieces", kb);
        size_t piece = kb << 10, cnt = (64u << 20) / piece;
        timeit(nm, (double) piece * cnt, [&] {
            for (size_t i = 0; i < cnt; i++) CK(cudaMemcpyAsync(d + i * piece, hp + i * piece, piece, cudaMemcpyHostToDevice, s1));
        });
    }
    return 0;
}
