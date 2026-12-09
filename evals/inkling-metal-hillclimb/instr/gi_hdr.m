#include <stdatomic.h>
#include <pthread.h>
// GI_GPU_IDLE=1: GPU start/end of every tracked command buffer. Prints, every GI_WIN buffers
// and at exit, the GPU busy share and the idle gaps between buffers, ignoring gaps over 5 ms
// (between requests). Gaps are host handoffs: commit-to-start and finish-to-next-submit.
#define GI_CAP 400000
#define GI_WIN 4096
static double gi_iv[2][GI_CAP]; static atomic_int gi_n = 0;
static pthread_mutex_t gi_mu = PTHREAD_MUTEX_INITIALIZER;
static void gi_report(int lo, int hi, const char * tag) {
    int n = hi - lo; if (n < 10) return;
    static double s0[GI_CAP], s1[GI_CAP];
    for (int i = 0; i < n; i++) { s0[i] = gi_iv[0][lo+i]; s1[i] = gi_iv[1][lo+i]; }
    for (int i = 1; i < n; i++) { double a=s0[i], b=s1[i]; int j=i-1; while (j>=0 && s0[j]>a){s0[j+1]=s0[j];s1[j+1]=s1[j];j--;} s0[j+1]=a; s1[j+1]=b; }
    double busy=0, idle=0, span=0, end=s1[0], start=s0[0]; int gaps=0, long_gaps=0;
    // gap histogram: <50us, 50-200us, 200us-1ms, 1-5ms (count and summed ms)
    int hc[4] = {0}; double hs[4] = {0};
    busy = s1[0]-s0[0];
    for (int i=1;i<n;i++){
        double a=s0[i], b=s1[i];
        if (a > end) {
            double g = a - end;
            if (g > 0.005) { span += end - start; start = a; long_gaps++; }
            else { idle += g; gaps++; int b = g < 50e-6 ? 0 : g < 200e-6 ? 1 : g < 1e-3 ? 2 : 3; hc[b]++; hs[b] += g; }
            busy += b - a; end = b;
        } else if (b > end) { busy += b - end; end = b; }
    }
    span += end - start;
    fprintf(stderr, "GI_GPU_IDLE %s: cbs=%d active_ms=%.1f busy=%.1f%% idle_ms=%.2f gaps=%d mean_gap_us=%.1f long_gaps=%d hist[<50us %d/%.1fms 50-200us %d/%.1fms 200us-1ms %d/%.1fms 1-5ms %d/%.1fms]\n",
            tag, n, span*1e3, span > 0 ? busy/span*100 : 0, idle*1e3, gaps, gaps ? idle/gaps*1e6 : 0, long_gaps,
            hc[0], hs[0]*1e3, hc[1], hs[1]*1e3, hc[2], hs[2]*1e3, hc[3], hs[3]*1e3);
}
static void gi_dump(void) { pthread_mutex_lock(&gi_mu); int n = atomic_load(&gi_n); gi_report(0, n < GI_CAP ? n : GI_CAP, "total"); pthread_mutex_unlock(&gi_mu); }
static void gi_track(id<MTLCommandBuffer> cb) {
    static int inited = 0; if (!getenv("GI_GPU_IDLE")) return;
    if (!inited) { inited = 1; atexit(gi_dump); }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
        int i = atomic_fetch_add(&gi_n, 1);
        if (i >= GI_CAP) { atomic_fetch_sub(&gi_n, 1); return; }
        gi_iv[0][i] = c.GPUStartTime; gi_iv[1][i] = c.GPUEndTime;
        if ((i + 1) % GI_WIN == 0) { pthread_mutex_lock(&gi_mu); gi_report(i + 1 - GI_WIN, i + 1, "window"); pthread_mutex_unlock(&gi_mu); }
    }];
}
