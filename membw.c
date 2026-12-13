// membw: DRAM bandwidth with threads pinned to given CPUs.
//   gcc -O3 -march=native -pthread -o membw membw.c
//   ./membw CPULIST [SIZE_MIB=4096] [REPS=7]        e.g. ./membw 0,2,4,6,8,10,12,14
// One buffer (far larger than the last-level cache), split evenly across the threads. Reports the best of REPS for
// read (sum of 64-bit words), write (store of a constant) and copy (half the buffer to the other half; bytes counted
// = read + write). GB = 1e9 bytes.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static uint8_t * buf;
static size_t size;
static int nth, reps, cpus[1024];
static pthread_barrier_t bar;
static volatile uint64_t sink;
static double best[3];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint64_t rd(const uint64_t * p, size_t n) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (size_t i = 0; i < n; i += 8) {
        a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        a4 += p[i + 4]; a5 += p[i + 5]; a6 += p[i + 6]; a7 += p[i + 7];
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

static void * worker(void * arg) {
    int id = (int) (intptr_t) arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id], &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs) != 0) fprintf(stderr, "pin to cpu %d failed\n", cpus[id]);
    size_t chunk = size / nth / 64 * 64, off = chunk * id;
    memset(buf + off, 1, chunk);   // first touch on this thread
    size_t half = chunk / 2 / 64 * 64;
    for (int test = 0; test < 3; test++) {
        for (int r = 0; r < reps; r++) {
            pthread_barrier_wait(&bar);
            double t0 = now();
            if (test == 0) sink += rd((const uint64_t *) (buf + off), chunk / 8);
            else if (test == 1) memset(buf + off, r + 2, chunk);
            else memcpy(buf + off + half, buf + off, half);
            pthread_barrier_wait(&bar);
            if (id == 0) {
                double dt = now() - t0, bytes = test == 2 ? 2.0 * half * nth : (double) chunk * nth;
                double gbs = bytes / dt / 1e9;
                if (gbs > best[test]) best[test] = gbs;
            }
        }
    }
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s CPULIST [SIZE_MIB] [REPS]\n", argv[0]); return 1; }
    char * s = strdup(argv[1]);
    for (char * tok = strtok(s, ","); tok && nth < 1024; tok = strtok(NULL, ",")) cpus[nth++] = atoi(tok);
    size = (size_t) (argc > 2 ? atol(argv[2]) : 4096) << 20;
    reps = argc > 3 ? atoi(argv[3]) : 7;
    buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(buf, size, MADV_HUGEPAGE);
    pthread_barrier_init(&bar, NULL, nth);
    pthread_t th[1024];
    for (int i = 0; i < nth; i++) pthread_create(&th[i], NULL, worker, (void *) (intptr_t) i);
    for (int i = 0; i < nth; i++) pthread_join(th[i], NULL);
    printf("threads %2d  cpus %-40s  read %6.1f GB/s  write %6.1f GB/s  copy %6.1f GB/s\n", nth, argv[1], best[0], best[1],
           best[2]);
    return 0;
}
