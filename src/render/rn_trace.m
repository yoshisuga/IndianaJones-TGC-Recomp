// One recording of everything a frame costs (Metal 4), RT_RN_TRACE=<directory>: every command buffer, every encoder
// with the GPU's own timestamps, every present and the CPU samples (RT_RN_CPU_PROF's), all on one clock. The report is
// made afterwards: tools/trace.py <directory>.
//
// Timing an encoder costs something, and splitting compute encoders by shader costs more, so the recording goes round
// three modes, PHASE seconds each, and every record says which it was made in:
//   0 nothing but command buffers and presents: the real frame time
//   1 timestamps at each encoder's start and end
//   2 the same, with a new compute encoder for each shader: what each shader costs
//
// trace.txt, a line each (times in seconds, CACurrentMediaTime's clock):
//   F frame time mode                                       a present
//   C serial created committed start end tag kinds          a command buffer that ran (tags: rn_debug.m's timeline)
//   E serial order kind mode start vertex_end end barriers width height name*calls ...
//     (vertex_end: render encoders; end 0: made by code that does not report its end)
//   T port name                                             a thread of the CPU samples
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_mtl.h"

enum { ENTRIES = 16384, PER_HEAP = 1024, SLOTS = 4, HEAPS = ENTRIES / PER_HEAP, NAMES = 24, OPEN = 4096 };
#define PHASE 3.0
typedef struct {
    void *enc;                 // while it is open
    uint64_t serial;
    uint32_t order, barriers, width, height;
    int kind, mode;
    bool ended;
    const char *name[NAMES];
    uint32_t calls[NAMES], nname;
} Entry;

static Entry entries[ENTRIES];
static id<MTL4CounterHeap> heaps[HEAPS];
static _Atomic uint32_t next_entry;
static uint32_t open_at[OPEN];   // a hash of the open encoders: an entry's index + 1
static pthread_mutex_t open_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *out;
static pthread_mutex_t out_mu = PTHREAD_MUTEX_INITIALIZER;
static double seconds_per_tick;
_Atomic int rn_trace_mode;       // 0 while nothing is recorded, too

static const char *directory(void) {
    static const char *dir;
    static bool asked;
    if (!asked) {
        asked = true;
        dir = getenv("RT_RN_TRACE");
        if (dir && !*dir) dir = NULL;
    }
    return dir;
}
static bool start(void) {
    static int on = -1;
    if (on >= 0) return on;
    on = 0;
    if (!directory()) return false;
    MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
    d.type = MTL4CounterHeapTypeTimestamp;
    d.count = PER_HEAP * SLOTS;
    for (int i = 0; i < HEAPS; i++) {
        NSError *error = nil;
        heaps[i] = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newCounterHeapWithDescriptor:d error:&error];
        if (!heaps[i]) {
            RN_LOG("trace: no timestamps: %s\n", error.localizedDescription.UTF8String);
            return false;
        }
    }
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    seconds_per_tick = (double)tb.numer / tb.denom / 1e9;
    char path[1200];
    mkdir(directory(), 0755);
    snprintf(path, sizeof path, "%s/trace.txt", directory());
    out = fopen(path, "w");
    if (!out) {
        RN_LOG("trace: cannot write %s\n", path);
        return false;
    }
    setvbuf(out, NULL, _IOFBF, 1 << 20);
    on = 1;
    RN_LOG("trace: to %s\n", path);
    return true;
}

// ---------------- encoders ----------------
static uint32_t hash_of(void *enc) { return (uint32_t)(((uintptr_t)enc >> 4) * 2654435761u) % OPEN; }
static Entry *entry_of(void *enc) {
    static __thread Entry *last;
    if (last && last->enc == enc) return last;
    Entry *found = NULL;
    pthread_mutex_lock(&open_mu);
    uint32_t h = hash_of(enc);
    for (uint32_t i = 0; i < 64 && !found; i++) {
        uint32_t at = open_at[(h + i) % OPEN];
        if (at && entries[at - 1].enc == enc) found = &entries[at - 1];
    }
    pthread_mutex_unlock(&open_mu);
    if (found) last = found;
    return found;
}
static void finished(uint32_t i) {
    Entry *e = &entries[i];
    NSData *data = [heaps[i / PER_HEAP] resolveCounterRange:NSMakeRange((i % PER_HEAP) * SLOTS, SLOTS)];
    if (data.length < SLOTS * sizeof(uint64_t)) return;
    const uint64_t *t = data.bytes;
    char line[4096];
    int n = snprintf(line, sizeof line, "E %llu %u %d %d %.7f %.7f %.7f %u %u %u", (unsigned long long)e->serial, e->order, e->kind, e->mode,
                     t[0] * seconds_per_tick, e->ended && e->kind == RN_ENC_RENDER ? t[1] * seconds_per_tick : 0.0,
                     e->ended ? t[2] * seconds_per_tick : 0.0, e->barriers, e->width, e->height);
    for (uint32_t k = 0; k < e->nname && n < (int)sizeof line - 300; k++) n += snprintf(line + n, sizeof line - n, " %.250s*%u", e->name[k], e->calls[k]);
    pthread_mutex_lock(&out_mu);
    fputs(line, out);
    fputc('\n', out);
    pthread_mutex_unlock(&out_mu);
}
// an encoder was made (rn_mtl.m, every one of them)
void rn_trace_begin(void *cb, uint64_t serial, void *enc, int kind, void *pass) {
    int mode = rn_trace_mode;
    if (!mode || !enc) return;
    uint32_t i = next_entry++ % ENTRIES;
    Entry *e = &entries[i];
    memset(e, 0, sizeof *e);
    static _Atomic uint32_t order;
    e->serial = serial;
    e->order = order++;
    e->kind = kind;
    e->mode = mode;
    MTLRenderPassDescriptor *rp = (__bridge MTLRenderPassDescriptor *)pass;
    id<MTLTexture> target = rp.colorAttachments[0].texture ?: rp.depthAttachment.texture;
    e->width = (uint32_t)target.width;
    e->height = (uint32_t)target.height;
    e->enc = enc;
    pthread_mutex_lock(&open_mu);
    uint32_t h = hash_of(enc);
    for (uint32_t k = 0; k < 64; k++) {
        uint32_t *at = &open_at[(h + k) % OPEN];
        if (*at && entries[*at - 1].enc && entries[*at - 1].enc != enc) continue;
        *at = i + 1;
        break;
    }
    pthread_mutex_unlock(&open_mu);
    id<MTL4CounterHeap> heap = heaps[i / PER_HEAP];
    NSUInteger slot = (i % PER_HEAP) * SLOTS;
    if (kind == RN_ENC_RENDER) {
        [(__bridge id<MTL4RenderCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageVertex intoHeap:heap atIndex:slot];
    } else [(__bridge id<MTL4ComputeCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:slot];
    rn_cb_done(cb, ^(double gpu_start, double gpu_end, NSError *error) {
        if (gpu_end > 0) finished(i);
        e->enc = NULL;
    });
}
// it is about to end (rn_enc_end, rn_order_end: whichever comes first)
void rn_trace_end(void *enc) {
    Entry *e = enc && out ? entry_of(enc) : NULL;
    if (!e || e->ended) return;
    uint32_t i = (uint32_t)(e - entries);
    id<MTL4CounterHeap> heap = heaps[i / PER_HEAP];
    NSUInteger slot = (i % PER_HEAP) * SLOTS;
    if (e->kind == RN_ENC_RENDER) {
        id<MTL4RenderCommandEncoder> r = (__bridge id<MTL4RenderCommandEncoder>)enc;
        [r writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageVertex intoHeap:heap atIndex:slot + 1];
        [r writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageFragment intoHeap:heap atIndex:slot + 2];
    } else [(__bridge id<MTL4ComputeCommandEncoder>)enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:slot + 2];
    e->ended = true;
    e->enc = NULL;
}
// a draw or dispatch with this pipeline (names live as long as the pipelines do)
void rn_trace_name(void *enc, const char *name) {
    Entry *e = enc && out && name ? entry_of(enc) : NULL;
    if (!e) return;
    uint32_t k = 0;
    while (k < e->nname && e->name[k] != name) k++;
    if (k == NAMES) return;
    if (k == e->nname) {
        e->name[k] = name;
        e->nname++;
    }
    e->calls[k]++;
}
void rn_trace_barrier(void *enc) {
    Entry *e = enc && out ? entry_of(enc) : NULL;
    if (e) e->barriers++;
}
// mode 2: does the open compute encoder have to end before a dispatch of this shader?
bool rn_trace_split(void *enc, const char *name) {
    if (rn_trace_mode != 2) return false;
    Entry *e = enc && out ? entry_of(enc) : NULL;
    return !e || (e->nname && e->name[0] != name);
}

// ---------------- command buffers, frames, threads ----------------
void rn_trace_cb(uint64_t serial, double created, double committed, double gpu_start, double gpu_end, const char *kinds, int tag) {
    if (!out) return;
    pthread_mutex_lock(&out_mu);
    fprintf(out, "C %llu %.7f %.7f %.7f %.7f %d %s\n", (unsigned long long)serial, created, committed, gpu_start, gpu_end, tag, kinds[0] ? kinds : "-");
    pthread_mutex_unlock(&out_mu);
}
void rn_trace_frame(int frame) {
    if (!start()) return;
    double now = rn_now() / 1e9;
    static double began, flushed;
    if (!began) began = now;
    rn_trace_mode = (int)((now - began) / PHASE) % 3;
    pthread_mutex_lock(&out_mu);
    fprintf(out, "F %d %.7f %d\n", frame, now, rn_trace_mode);
    if (now - flushed > 2) {   // (what is there survives a crash)
        fflush(out);
        flushed = now;
    }
    pthread_mutex_unlock(&out_mu);
}
void rn_trace_thread(uint32_t port, const char *name) {
    if (!out) return;
    pthread_mutex_lock(&out_mu);
    fprintf(out, "T %u %s\n", port, name);
    pthread_mutex_unlock(&out_mu);
}
