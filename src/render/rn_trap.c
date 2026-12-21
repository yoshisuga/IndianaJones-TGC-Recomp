// The engine's Vulkan entry points, as traps. Every command name the exe contains (rn_vk_names.h) that has no native
// (rn_natives.h) gets a strong I_vulkan_1_dll_<name> here: the translator binds the 59 imports to these (its own
// "unimplemented import" stubs are weak), and vkGetDeviceProcAddr / vkGetInstanceProcAddr hand them out for the other
// commands. So every Vulkan call the engine makes reaches either a native or a trap.
//
// One run of the game therefore lists the call sites still to rewrite, in the order the engine reaches them, as RE1-
// Remake-Recomp's trapping D3D9 tokens do. Each trap returns 0, which is VK_SUCCESS for the commands with a result, so
// the engine keeps going as far as it can without the work done.
#include <string.h>
#include <pthread.h>
#include "rn.h"
#include "rn_natives.h"

// RN_IF_NATIVE(n)(a)(b): a if rn_natives.h marks n, else b (the preprocessor test for "is this macro defined as 1")
#define RN_SECOND(a, b, ...) b
#define RN_PROBE_1 ~, 1
#define RN_IS1(x) RN_IS1_X(x)
#define RN_IS1_X(x) RN_IS1_(RN_PROBE_##x)
#define RN_IS1_(...) RN_SECOND(__VA_ARGS__, 0, ~)
#define RN_CAT(a, b) RN_CAT_(a, b)
#define RN_CAT_(a, b) a##b
#define RN_IF_0(a, b) b
#define RN_IF_1(a, b) a
#define RN_IF_NATIVE(n, a, b) RN_CAT(RN_IF_, RN_IS1(RN_NATIVE_##n))(a, b)

// Called for every unwired engine call (most of them on purpose: see the comment above), from all the job workers at
// once, so the "first time at this site" check is a lock-free hash lookup; only a new site takes the lock.
#define SEEN 4096
static struct { const char *cmd; uint64_t site; } seen[SEEN];   // accessed with __atomic builtins
static int seen_find(const char *command, uint64_t ret) {   // 1 known, 0 new (and now recorded), -1 table full
    uint32_t h = (uint32_t)((ret ^ (uintptr_t)command * 0x9E3779B97F4A7C15ull) >> 40) & (SEEN - 1);
    for (uint32_t i = 0; i < SEEN; i++, h = (h + 1) & (SEEN - 1)) {
        uint64_t s = __atomic_load_n(&seen[h].site, __ATOMIC_ACQUIRE);
        if (!s) {
            static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
            pthread_mutex_lock(&mu);
            int r = -2;
            if (!__atomic_load_n(&seen[h].site, __ATOMIC_ACQUIRE)) {
                __atomic_store_n(&seen[h].cmd, command, __ATOMIC_RELAXED);
                __atomic_store_n(&seen[h].site, ret, __ATOMIC_RELEASE);
                r = 0;
            }
            pthread_mutex_unlock(&mu);
            if (r == 0) return 0;
            s = __atomic_load_n(&seen[h].site, __ATOMIC_ACQUIRE);   // another thread filled it meanwhile
        }
        if (s == ret && __atomic_load_n(&seen[h].cmd, __ATOMIC_RELAXED) == command) return 1;
    }
    return -1;
}
void rn_trap(CPU *c, const char *command) {
    static int strict = -1;
    if (strict < 0) strict = getenv("RT_RN_STRICT") != NULL;
    uint64_t ret = rd64(c->rsp);   // the engine's return address (import thunks are jmps, so this is the call site's)
    if (!seen_find(command, ret)) {
        rt_log("[rn] not rewritten: %s, called from %llx (in F_%llx)\n", command,
               (unsigned long long)ret, (unsigned long long)c->fn);
        if (strict) { rt_backtrace(c); rt_log("[rn] RT_RN_STRICT: stopping at the first call that is not rewritten\n"); abort(); }
    }
    c->rax = 0;
}

// the traps: one per command without a native; natives are only declared here (defined in their own files)
#define X(n) RN_IF_NATIVE(n, void I_vulkan_1_dll_##n(CPU *c);, void I_vulkan_1_dll_##n(CPU *c) { rn_trap(c, #n); })
#include "rn_vk_names.h"
#undef X

// name -> entry; the entry symbol is resolved at link time, so it is the native when there is one
static const struct { const char *name; gfn fn; } entries[] = {
#define X(n) { #n, I_vulkan_1_dll_##n },
#include "rn_vk_names.h"
#undef X
};
uint64_t rn_entry(const char *command) {
    for (size_t i = 0; i < sizeof entries / sizeof *entries; i++)
        if (!strcmp(entries[i].name, command)) {
            static char syms[sizeof entries / sizeof *entries][96];
            if (!syms[i][0]) snprintf(syms[i], sizeof syms[i], "vulkan-1.dll!%s", command);
            return rt_host_fn(entries[i].fn, syms[i]);
        }
    rt_log("[rn] the engine asked for %s, which it never names: no entry\n", command);
    return 0;
}
