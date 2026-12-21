// Which copies of one Metal 4 encoder have to wait for the ones before them. Metal runs them side by side, Vulkan in
// order: a copy waits (a barrier) when it writes bytes that an earlier one read or wrote, or reads bytes that an
// earlier one wrote. Copies that share a buffer but no bytes run together.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#define RN_RANGES 128
typedef struct RnRange { uint64_t lo, hi; } RnRange;   // GPU addresses, hi past the end
typedef struct RnRanges {
    RnRange wrote[RN_RANGES], read[RN_RANGES];         // since the last barrier
    uint32_t nwrote, nread;
} RnRanges;
static inline void rn_ranges_clear(RnRanges *r) { r->nwrote = r->nread = 0; }
static inline bool rn_ranges_hit(const RnRange *list, uint32_t n, RnRange a) {
    for (uint32_t i = 0; i < n; i++) if (a.lo < list[i].hi && list[i].lo < a.hi) return true;
    return false;
}
static inline void rn_ranges_add(RnRange *list, uint32_t *n, RnRange a) {
    if (a.lo == a.hi) return;
    if (*n && list[*n - 1].hi == a.lo) { list[*n - 1].hi = a.hi; return; }   // (mostly one after the other)
    list[(*n)++] = a;
}
// The next copy reads src and writes dst (empty ranges: none). true: it needs a barrier first, and the list starts over.
static inline bool rn_ranges_copy(RnRanges *r, RnRange src, RnRange dst) {
    bool wait = r->nwrote == RN_RANGES || r->nread == RN_RANGES || rn_ranges_hit(r->wrote, r->nwrote, dst) ||
                rn_ranges_hit(r->wrote, r->nwrote, src) || rn_ranges_hit(r->read, r->nread, dst);
    if (wait) rn_ranges_clear(r);
    rn_ranges_add(r->wrote, &r->nwrote, dst);
    rn_ranges_add(r->read, &r->nread, src);
    return wait;
}
