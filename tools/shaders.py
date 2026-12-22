#!/usr/bin/env python3
"""Convert the game's shaders to Metal (build time; no Vulkan runs).

shaders.py SPIRV_DIR OUT_DIR [--spirv-cross PATH] [-j N]

SPIRV_DIR holds <hash>.spv files (the engine's stage blobs, captured by the renderer with RT_RN_SHADER_DUMP=1:
src/render/rn_shader.m). Each becomes MSL (SPIRV-Cross, language version 3.x, tier-2 argument buffers, entry point s_<hash>)
and all of them one metallib, OUT_DIR/doom.metallib, plus OUT_DIR/manifest.txt, which the renderer reads to bind
the engine's resources:

  S <hash> <vert|frag|comp>                     a shader
  P <hash> <buffer index> <size>                 push constants (bytes) at this buffer index
  T <hash> <set> <buffer index> <size>           descriptor set -> argument buffer at this buffer index, size bytes
  F <hash> <set> <binding> <offset> <count> <kind>   an argument buffer entry (count 0: runtime-sized, the last field): kind b (buffer; B: one the shader writes), t (texture),
                                                     s (sampler), w (writable texture)
  A <hash> <location>                            vertex input attribute
  C <hash> <color index>                         fragment output
  X <hash>                                       it stores through raw addresses (to no buffer it is given)
  W <hash> <x> <y> <z>                           compute workgroup size
  M <hash>                                       it reduces its minimum / maximum samplers itself when asked
                                                 (minmax_samplers.txt, the rn_minmax function constant)

SPIRV-Cross keeps only the resources a stage uses and numbers their argument buffer ids itself, so entries are
mapped back to the engine's (set, binding) through the reflection's variable ids. Tier-2 argument buffers hold one
8-byte value per element (GPU address, texture or sampler resource ID), laid out in declaration order."""
import sys, os, re, json, struct, subprocess, glob, tempfile, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_shaders, rt_glue   # ray tracing stages: rewritten to compute modules, glued into rt.metal

args = [a for a in sys.argv[1:]]
def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
# RN_SHADER_MATH: the Metal compiler's math flags. Default: IEEE arithmetic (no reordering, NaN and infinity as the
# code has them, as Vulkan's compilers leave it) with Metal's standard math functions; -fno-fast-math would also pick
# the 'precise' functions, which cost the full-screen compute passes 10 to 60 % of their GPU time.
# -freciprocal-math (a / b as a * (1 / b)) and -fno-signed-zeros are within what Vulkan lets a driver do: division may
# be 2.5 ULP off, and a zero's sign only counts where a shader declares SignedZeroInfNanPreserve (none of the game's
# does). Reordering sums and products is not, so there is no -fassociative-math or relaxed mode here.
MATH = os.environ.get('RN_SHADER_MATH', '-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast '
                      '-freciprocal-math -fno-signed-zeros').split()
RELAXED = any(m in ('-ffast-math', '-frelaxed-math', '-fmetal-math-mode=relaxed', '-fmetal-math-mode=fast') for m in MATH)
xc = opt('--spirv-cross', None)
if not xc:
    cands = sorted(glob.glob(os.path.expanduser('~/VulkanSDK/*/macOS/bin/spirv-cross')))
    xc = cands[-1] if cands else 'spirv-cross'
jobs = int(opt('-j', str(os.cpu_count() or 8)))
# --source: no offline Metal compiler (it comes with Xcode, not the Command Line Tools): the shaders are left as
# Metal source the app compiles with macOS's own compiler (OUT_DIR/source: batch_*.metal, rt.metal, manifest.txt)
source = '--source' in args
if source: args.remove('--source')
# --one <spv>: a single shader into OUT_DIR/<hash>.metal (in its namespace, as a --source batch holds it) and
# OUT_DIR/<hash>.manifest. The app runs this for a shader its library does not have (src/render/rn_pipeline.m).
one = opt('--one', None)
if one: src, out = None, args[0]
else: src, out = args[0], args[1]
rt_mods = {}
os.makedirs(os.path.join(out, 'msl'), exist_ok=True)
os.makedirs(os.path.join(out, 'air'), exist_ok=True)

STAGE = {'vert': 'vertex', 'frag': 'fragment', 'comp': 'kernel'}
RT_STAGES = {'rgen', 'rchit', 'rahit', 'rmiss'}

# experiment: vertex shaders whose output is not flipped
NO_FLIP = set(os.environ.get('NO_FLIP', '').split(','))
# A loop whose end depends on data (a count, a float march, an end marker in a particle program) spins forever
# when that data is wrong, and on Apple GPUs a hang can take WindowServer down. Every such loop gets an iteration
# cap (LOOP_CAP, default 8192; 0: none): past it the loop breaks, which costs a wrong pixel instead of the machine.
# Loops with a fixed count are left alone. (A loop holding a barrier runs the same number of times in every thread
# of the group, or the shader would be invalid on Vulkan too, so its cap trips in all of them at once.)
LOOP_CAP = int(os.environ.get('LOOP_CAP', '8192'))
_LIT = r'-?\d+(?:\.\d+)?(?:e[-+]?\d+)?[uUfF]?'
_FOR = re.compile(r'^(\s*)for \((.*?);(.*?);(.*?)\)\s*$')
_CONST = re.compile(r'^\s*(?:u?int\()?\w+\)?\s*(?:<|<=|>|>=|!=)\s*' + _LIT + r'\s*$')
def guard_loops(msl):
    if not LOOP_CAP: return msl
    lines = msl.split('\n'); out = []; n = 0; i = 0
    while i < len(lines):
        l = lines[i]
        m = _FOR.match(l)
        loop = (m and not _CONST.match(m.group(3)) and not re.search(r'\b(Rows|Cols|RCols|LCols)\b', l)) or \
               re.match(r'^\s*(while \(.*\)|do)\s*$', l)
        if loop and i + 1 < len(lines) and lines[i + 1].strip() == '{':
            ind = re.match(r'^(\s*)', l).group(1); v = '_rn_loop%d' % n; n += 1
            out += [ind + 'uint %s = 0u;' % v, l, lines[i + 1], ind + '    if (++%s > %du) break;' % (v, LOOP_CAP)]
            i += 2; continue
        out.append(l); i += 1
    return '\n'.join(out)

# Index guards. The engine's records mark "no data" with offset -1, and its shaders skip those reads with a branch.
# Apple's GPU compiler may still evaluate a skipped read, and a read gigabytes past (or just before) a buffer is a GPU
# page fault there: the command buffer dies and, repeated, so does the GPU. Every non-constant subscript of a struct
# member or descriptor array (_mN[..], m_N[..]) goes through _rn_ix, which turns a negative or >= 2^31 index into 0:
# no real index is that large. INDEX_GUARD=0: off.
INDEX_GUARD = os.environ.get('INDEX_GUARD', '1') != '0'
_IX_DEF = ('template<typename T> static inline __attribute__((always_inline)) T _rn_ix(T i) '
           '{ return (i < T(0) || uint(i) >= 0x80000000u) ? T(0) : i; }')
_IX_AT = re.compile(r'\b(?:_m|m_)\d+\[')
def guard_index(msl):
    if not INDEX_GUARD: return msl
    out = []; i = 0; n = 0
    while True:
        m = _IX_AT.search(msl, i)
        if not m: out.append(msl[i:]); break
        j = m.end(); depth = 1; k = j
        while k < len(msl) and depth:
            c = msl[k]
            if c == '[': depth += 1
            elif c == ']': depth -= 1
            elif c in ';{}\n': break
            k += 1
        if depth:   # not a subscript expression on one line: left alone
            out.append(msl[i:j]); i = j; continue
        expr = msl[j:k - 1]
        out.append(msl[i:j])
        if re.fullmatch(r'\s*\d+[uU]?\s*', expr) or not expr.strip(): out.append(expr)
        else: out.append('_rn_ix(' + _guard_nested(expr) + ')'); n += 1
        out.append(']'); i = k
    msl = ''.join(out)
    if n: msl = msl.replace('using namespace metal;\n', 'using namespace metal;\n\n' + _IX_DEF + '\n', 1)
    return msl
def _guard_nested(expr):   # subscripts inside a subscript
    out = []; i = 0
    while True:
        m = _IX_AT.search(expr, i)
        if not m: out.append(expr[i:]); break
        j = m.end(); depth = 1; k = j
        while k < len(expr) and depth:
            if expr[k] == '[': depth += 1
            elif expr[k] == ']': depth -= 1
            k += 1
        if depth: out.append(expr[i:j]); i = j; continue
        e = expr[j:k - 1]
        out.append(expr[i:j])
        out.append(e if re.fullmatch(r'\s*\d+[uU]?\s*', e) else '_rn_ix(' + _guard_nested(e) + ')')
        out.append(']'); i = k
    return ''.join(out)

# Ray queries and Vulkan's two per-instance values. A Vulkan instance carries a custom index and a hit group offset
# (24 bits each); a Metal instance one user value, which the renderer fills with the hit group offset (rn_rt.m).
#   - RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR (6021), which SPIRV-Cross has no MSL for, is
#     turned into ...InstanceCustomIndexKHR (6019) in the SPIR-V: MSL's get_*_user_instance_id(), the right value.
#   - the real custom index reads (their result ids are kept) are rewritten in the MSL to look the value up, by
#     instance id, in a table the renderer keeps per acceleration structure. Its address is a new argument buffer
#     member right after the structure (_rn_ci_<id>, manifest field kind 'c'); the ids after it move up by one.
def rq_patch(data):
    w = list(struct.unpack('<%dI' % (len(data) // 4), data)); i = 5; ci = []; n = 0
    while i < len(w):
        op = w[i] & 0xffff; k = w[i] >> 16
        if not k: break
        if op == 6019: ci.append(w[i + 2])
        elif op == 6021: w[i] = (k << 16) | 6019; n += 1
        i += k
    return (struct.pack('<%dI' % len(w), *w) if n else data), ci, n
def rq_msl(msl, ci):
    if not ci: return msl, None
    accs = re.findall(r'^\s*raytracing::acceleration_structure<[^;]*>\s+m_(\d+) \[\[id\((\d+)\)\]\];', msl, re.M)
    if len(accs) != 1: return msl, 'custom index read with %d acceleration structures' % len(accs)
    aid, slot = accs[0][0], int(accs[0][1])
    sm = None
    for m in re.finditer(r'struct spvDescriptorSetBuffer(\d+)\n\{\n(.*?)\n\};', msl, re.S):
        if re.search(r'\bm_%s \[\[id\(' % aid, m.group(2)): sm = m
    if not sm: return msl, 'acceleration structure outside an argument buffer'
    s = sm.group(1); body = []
    for l in sm.group(2).split('\n'):
        im = re.search(r'\[\[id\((\d+)\)\]\]', l)
        if im and int(im.group(1)) > slot and not l.lstrip().startswith('//'):
            l = l[:im.start()] + '[[id(%d)]]' % (int(im.group(1)) + 1) + l[im.end():]
        body.append(l)
        if im and int(im.group(1)) == slot and re.search(r'\bm_%s \[\[id' % aid, l):
            body.append('    const device uint* _rn_ci_%s [[id(%d)]];' % (aid, slot + 1))
    msl = msl[:sm.start(2)] + '\n'.join(body) + msl[sm.end(2):]
    for rid in ci:
        pat = re.compile(r'(\b_%d = )(\w+)\.get_(candidate|committed)_user_instance_id\(\);' % rid)
        msl, k = pat.subn(lambda m: '%sspvDescriptorSet%s._rn_ci_%s[uint(%s.get_%s_instance_id())];' % (m.group(1), s, aid, m.group(2), m.group(3)), msl)
        if k != 1: return msl, 'custom index read %%%d not found as a statement (%d)' % (rid, k)
    return rq_msl_helpers(msl, s, aid), None
# A ray query in a helper function: SPIRV-Cross passes the helper the structure as a parameter named _<id>, where the
# argument buffer is out of sight. Such helpers get the table as a parameter after it (_rn_ci_<id>), read it from
# there, and every call that passes the structure (_<id> in a helper, spvDescriptorSet<s>.m_<id> in the entry point)
# passes the table after it.
def rq_msl_helpers(msl, s, aid):
    sig = re.compile(r'\braytracing::acceleration_structure<[\w:, ]*> _%s(?=\s*[,)])' % aid)
    names = []
    for m in sig.finditer(msl):
        line = msl[msl.rfind('\n', 0, m.start()) + 1:m.start()]
        fm = re.match(r'\s*[\w:<>, ]+?\b(\w+)\(', line)
        if fm: names.append(fm.group(1))
    if not names: return msl
    msl = sig.sub(lambda m: m.group(0) + ', const device uint* _rn_ci_%s' % aid, msl)
    whole = 'spvDescriptorSet%s._rn_ci_%s' % (s, aid)
    # the reads inside the helpers: from the parameter
    for name in names:
        m = re.search(r'^[^\n;]*\b%s\([^\n]*_rn_ci_%s[^\n]*\)\s*\n\{' % (name, aid), msl, re.M)
        if not m: continue
        i = m.end(); depth = 1
        while i < len(msl) and depth:
            depth += {'{': 1, '}': -1}.get(msl[i], 0); i += 1
        msl = msl[:m.end()] + msl[m.end():i].replace(whole, '_rn_ci_%s' % aid) + msl[i:]
    # the calls: the table after the structure
    out = []; i = 0
    call = re.compile(r'\b(%s)\(' % '|'.join(names))
    while True:
        m = call.search(msl, i)
        if not m: out.append(msl[i:]); break
        j = m.end(); depth = 1; args = []; a0 = j
        while j < len(msl) and depth:
            c = msl[j]
            if c in '([': depth += 1
            elif c in ')]': depth -= 1
            if (c == ',' and depth == 1) or depth == 0: args.append(msl[a0:j]); a0 = j + 1
            j += 1
        new = []
        for a in args:
            new.append(a)
            if a.strip() == '_%s' % aid: new.append(' _rn_ci_%s' % aid)
            elif a.strip() == 'spvDescriptorSet%s.m_%s' % (s, aid): new.append(' ' + whole)
        out.append(msl[i:m.end()] + ','.join(new) + ')'); i = j
    return ''.join(out)

# 64-bit compare-and-swap (SHaRC's hash table insert in the path tracing cache update), which Metal does not have
# (its 64-bit atomics are min and max) and SPIRV-Cross refuses. In the SPIR-V each one becomes a plain load of the
# same pointer, so SPIRV-Cross writes the pointer's expression; in the MSL that load becomes rn_cas64 on it. rn_cas64
# swaps the low half with a 32-bit compare-and-swap and then writes the high half: not one atomic step, so a thread
# that reads a slot another thread is still filling sees a different key (SHaRC then probes the next slot and the
# key gets a second slot). A loser never waits for the winner: GPU threads that wait on each other can hang.
RN_CAS64 = '''
static inline ulong rn_cas64(device ulong& slot, ulong cmp, ulong val) {
    device atomic_uint* w = reinterpret_cast<device atomic_uint*>(&slot);
    uint lo = uint(cmp);
    bool swapped = false;
    for (int k = 0; k < 16 && !swapped; k++) {   // (Metal's compare-and-swap may fail spuriously: lo still cmp's)
        lo = uint(cmp);
        swapped = atomic_compare_exchange_weak_explicit(&w[0], &lo, uint(val), memory_order_relaxed, memory_order_relaxed);
        if (!swapped && lo != uint(cmp)) break;
    }
    uint hi = atomic_load_explicit(&w[1], memory_order_relaxed);
    if (!swapped) return (ulong(hi) << 32) | lo;
    if (hi == uint(cmp >> 32)) atomic_store_explicit(&w[1], uint(val >> 32), memory_order_relaxed);
    else {   // the high half was not cmp's: the slot held another key; put its low half back
        uint mine = uint(val);
        atomic_compare_exchange_weak_explicit(&w[0], &mine, uint(cmp), memory_order_relaxed, memory_order_relaxed);
    }
    return (ulong(hi) << 32) | uint(cmp);
}
'''
def cas64_patch(data):
    w = list(struct.unpack('<%dI' % (len(data) // 4), data)); i = 5; out = w[:5]; types = {}; cas = []
    while i < len(w):
        op = w[i] & 0xffff; k = w[i] >> 16
        if not k: out += w[i:]; break
        ins = w[i:i + k]
        if op == 21: types[ins[1]] = ins[2]                   # OpTypeInt: width
        if op == 17 and ins[1] == 5355: i += k; continue      # OpCapability Int64Atomics: not needed any more
        if op == 230 and types.get(ins[1]) == 64:             # OpAtomicCompareExchange on 64 bits
            # -> reverse_bits((load ^ comparator) ^ value): SPIRV-Cross keeps all three expressions in one it may
            # forward anywhere, and cas64_msl finds it by the bit reverse (no shader of the game has one) and takes
            # it apart. (The load: Aligned 8, as a physical storage buffer access must be.)
            t, r, ptr, val, cmp = ins[1], ins[2], ins[3], ins[7], ins[8]
            ld, x, y = out[3], out[3] + 1, out[3] + 2; out[3] += 3   # (three new ids: the bound grows)
            ins = [(6 << 16) | 61, t, ld, ptr, 2, 8, (5 << 16) | 198, t, x, ld, cmp, (5 << 16) | 198, t, y, x, val,
                   (4 << 16) | 204, t, r, y]
            cas.append(r)
        out += ins; i += k
    return (struct.pack('<%dI' % len(out), *out) if cas else data), cas
def _top_split(e, sep):   # e split at sep outside parentheses and brackets
    parts = []; depth = 0; a = 0; i = 0
    while i < len(e):
        c = e[i]
        if c in '([': depth += 1
        elif c in ')]': depth -= 1
        elif depth == 0 and e.startswith(sep, i): parts.append(e[a:i]); i += len(sep); a = i; continue
        i += 1
    return parts + [e[a:]]
def _unparen(e):
    e = e.strip()
    while e.startswith('(') and e.endswith(')') and len(_top_split(e[1:-1], ')(')) == 1 and _balanced(e[1:-1]): e = e[1:-1].strip()
    return e
def _balanced(e):
    depth = 0
    for c in e:
        depth += c in '(['; depth -= c in ')]'
        if depth < 0: return False
    return depth == 0
# ---------------- minimum / maximum samplers on GPUs without them ----------------
# The engine builds its depth pyramids (occlusion culling, screen-space tracing) through samplers that return the
# minimum or maximum of the texels a linear filter would blend (VK_EXT_sampler_filter_minmax). Metal has them from
# macOS 26 (MTLSamplerDescriptor.reductionMode), but measured on an M4 the setting is ignored and the sampler
# averages; an M5 honours it. minmax_samplers.txt lists, per shader, the bindings the engine gives such a sampler
# (found with RT_RN_MINMAX_TRACE=1, src/render/rn_draw.m): "<hash> <binding> <minimum|maximum>". In those shaders every
# sample through such a sampler gets a second form, the texels read and reduced in the shader, chosen by the
# function constant rn_minmax, which the renderer sets only on a GPU that fails its check (rn_pipeline.m). With it
# off the shader is the one the plain conversion gives.
MINMAX = {}
for _l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'minmax_samplers.txt')):
    _f = _l.split('#')[0].split()
    if len(_f) == 3: MINMAX.setdefault(_f[0], {})[int(_f[1])] = 1 if _f[2] == 'minimum' else 2
# (once per file: a --source batch holds many shaders, and a function constant's index is the file's)
MINMAX_CONSTANT = """constant bool rn_minmax_in [[function_constant(31)]];
constant bool rn_minmax = is_function_constant_defined(rn_minmax_in) && rn_minmax_in;
"""
MINMAX_HELPERS = """
// a linear filter's texels at a level (mip mode nearest: the level is ceil(lod + 0.5) - 1), clamped to the edge, the
// ones with a weight above zero reduced (mode 1: minimum, 2: maximum), as VK_SAMPLER_REDUCTION_MODE_MIN / MAX do
// The filter's weights have 8 fractional bits (measured on an M5: 4096 random samples match its minimum / maximum
// samplers bit for bit with this, not with the float fraction): a fraction under 1/512 leaves the next texel out,
// one that rounds to 1 leaves out this one. a, b: the footprint's first and last texel in each direction.
#define RN_MM_FOOTPRINT \\
    float2 p = uv * float2(size) - 0.5f, q = round(fract(p) * 256.0f) / 256.0f; \\
    int2 i = int2(floor(p)); \\
    int2 a = clamp(select(i, i + 1, q >= 1.0f), int2(0), size - 1), b = clamp(select(i + 1, i, q <= 0.0f), int2(0), size - 1);
template<typename T> static inline vec<T, 4> rn_mm_pick(vec<T, 4> a, vec<T, 4> b, int mode) { return mode == 1 ? min(a, b) : max(a, b); }
static inline uint rn_mm_level(float lod, uint levels) { return uint(clamp(ceil(lod + 0.5f) - 1.0f, 0.0f, float(levels - 1u))); }
template<typename T, access A> static inline vec<T, 4> rn_mm(texture2d<T, A> t, float2 uv, float lod, int mode) {
    uint l = rn_mm_level(lod, t.get_num_mip_levels());
    int2 size = int2(t.get_width(l), t.get_height(l));
    RN_MM_FOOTPRINT
    vec<T, 4> r = t.read(uint2(a), l);
    if (b.x != a.x) r = rn_mm_pick(r, t.read(uint2(b.x, a.y), l), mode);
    if (b.y != a.y) r = rn_mm_pick(r, t.read(uint2(a.x, b.y), l), mode);
    if (b.x != a.x && b.y != a.y) r = rn_mm_pick(r, t.read(uint2(b), l), mode);
    return r;
}
template<typename T, access A> static inline vec<T, 4> rn_mm(texture2d_array<T, A> t, float2 uv, uint layer, float lod, int mode) {
    uint l = rn_mm_level(lod, t.get_num_mip_levels());
    int2 size = int2(t.get_width(l), t.get_height(l));
    RN_MM_FOOTPRINT
    vec<T, 4> r = t.read(uint2(a), layer, l);
    if (b.x != a.x) r = rn_mm_pick(r, t.read(uint2(b.x, a.y), layer, l), mode);
    if (b.y != a.y) r = rn_mm_pick(r, t.read(uint2(a.x, b.y), layer, l), mode);
    if (b.x != a.x && b.y != a.y) r = rn_mm_pick(r, t.read(uint2(b), layer, l), mode);
    return r;
}
"""
def minmax_patch(data, bindings):   # the samplers' variables named rn_mm<mode>_<id>, for minmax_msl to find
    w = list(struct.unpack('<%dI' % (len(data) // 4), data)); i = 5
    dset, bind, names, first_annotation = {}, {}, set(), None
    while i < len(w):
        op, n = w[i] & 0xffff, w[i] >> 16
        if op == 5: names.add((w[i + 1], i, n))   # OpName
        if op == 71:   # OpDecorate
            if first_annotation is None: first_annotation = i
            if w[i + 2] == 34: dset[w[i + 1]] = w[i + 3]
            if w[i + 2] == 33: bind[w[i + 1]] = w[i + 3]
        i += max(n, 1)
    ids = {v: bindings[b] for v, b in bind.items() if dset.get(v) == 0 and b in bindings}
    if not ids or first_annotation is None: return data, {}
    drop = {(at, n) for v, at, n in names if v in ids}
    out = []; i = 5
    while i < len(w):
        n = w[i] >> 16
        if i == first_annotation:
            for v, mode in sorted(ids.items()):
                b = ('rn_mm%d_%d' % (mode, v)).encode() + b'\0'
                b += b'\0' * (-len(b) % 4)
                out += [(2 + len(b) // 4) << 16 | 5, v] + list(struct.unpack('<%dI' % (len(b) // 4), b))
        if (i, n) not in drop: out += w[i:i + n]
        i += max(n, 1)
    return struct.pack('<%dI' % (5 + len(out)), *(w[:5] + out)), ids
_MM_NAME = re.compile(r'\brn_mm([12])_(\d+)\b')
def minmax_msl(msl, ids):   # each sample through a renamed sampler: rn_minmax ? the texels reduced : the sample
    count = [0]; missed = []
    def rewrite(text):
        out = []; i = 0
        while True:
            j = text.find('.sample(', i)
            if j < 0: out.append(text[i:]); break
            k = j + len('.sample('); depth = 1; e = k
            while e < len(text) and depth:
                depth += text[e] in '(['; depth -= text[e] in ')]'; e += 1
            args = [a.strip() for a in _top_split(text[k:e - 1], ',')]
            m = _MM_NAME.search(args[0]) if args else None
            if not m or not re.fullmatch(r'(?:\w+\.)?rn_mm[12]_\d+', args[0]):
                out.append(text[i:k]); i = k; continue
            r = j   # the texture: the expression before ".sample(" (names, members, subscripts)
            while r > 0:
                c = text[r - 1]
                if c.isalnum() or c in '_.': r -= 1
                elif c == ']':
                    d = 0
                    while r > 0:
                        r -= 1; d += text[r] == ']'; d -= text[r] == '['
                        if d == 0: break
                else: break
            tex = text[r:j]; mode = m.group(1); level = args[-1]
            lm = re.fullmatch(r'level\((.*)\)', level, re.S)
            if lm and len(args) == 3: alt = 'rn_mm(%s, %s, %s, %s)' % (tex, args[1], lm.group(1), mode)
            elif lm and len(args) == 4: alt = 'rn_mm(%s, %s, uint(%s), %s, %s)' % (tex, args[1], args[2], lm.group(1), mode)
            elif len(args) == 2: alt = 'rn_mm(%s, %s, %s.calculate_clamped_lod(%s, %s), %s)' % (tex, args[1], tex, args[0], args[1], mode)
            else: missed.append(text[r:e][:80]); out.append(text[i:e]); i = e; continue
            count[0] += 1
            out.append(text[i:r]); out.append('(rn_minmax ? %s : %s)' % (alt, text[r:e])); i = e
        return ''.join(out)
    msl = rewrite(msl)
    msl = _MM_NAME.sub(lambda m: 'm_' + m.group(2), msl)   # the names the manifest reads (m_<id>)
    msl = re.sub(r'(using namespace metal;\n)', lambda m: m.group(1) + MINMAX_CONSTANT + MINMAX_HELPERS, msl, count=1)
    return msl, count[0], missed
def cas64_msl(msl, cas):
    if not cas: return msl, None
    n = 0
    while True:
        m = re.search(r'\breverse_bits\(', msl)
        if not m: break
        j = m.end(); depth = 1
        while j < len(msl) and depth:
            depth += {'(': 1, ')': -1}.get(msl[j], 0); j += 1
        e = msl[m.end():j - 1]
        outer = _top_split(_unparen(e), ' ^ ')
        inner = _top_split(_unparen(outer[0]), ' ^ ') if len(outer) == 2 else []
        if len(inner) != 2: return msl, '64-bit compare-and-swap: unexpected expression %s' % e[:80]
        ptr, cmp, val = _unparen(inner[0]), inner[1].strip(), outer[1].strip()
        lm = re.fullmatch(r'_(\d+)', ptr)   # the load as a temporary of its own: its expression instead
        if lm:
            dm = re.search(r'\n[ \t]*ulong _%s = ([^;]+);' % lm.group(1), msl[:m.start()])
            if not dm: return msl, '64-bit compare-and-swap: load %s not found' % ptr
            ptr = dm.group(1)
        msl = msl[:m.start()] + 'rn_cas64(%s, %s, %s)' % (ptr, cmp, val) + msl[j:]; n += 1
        if lm: msl = msl[:dm.start()] + msl[dm.end():]
    if n != len(cas): return msl, '64-bit compare-and-swap: %d of %d found' % (n, len(cas))
    m = re.search(r'^using namespace metal;\n', msl, re.M)
    return msl[:m.end()] + RN_CAS64 + msl[m.end():], None

# The storage buffers a shader can store to, as (set, binding), from its SPIR-V. The game rarely declares a buffer it
# only reads as such (its 734 MB geometry pool looks writable to most shaders), and the MSL's types only repeat the
# declaration. A buffer counts as written unless everything that touches a pointer into it is known to read.
# Also returned: whether it stores through a pointer that comes from no variable at all (a raw address).
def stored_buffers(data):
    ACCESS = {65, 66, 67, 70, 83}        # access chains, OpCopyObject: a pointer into the same buffer
    READS = {61, 68, 227}                # OpLoad, OpArrayLength, OpAtomicLoad
    NAMES = {5, 6, 15, 16, 71, 72, 332}  # names, entry points, execution modes, decorations
    w = struct.unpack('<%dI' % (len(data) // 4), data)
    where, root, written, raw = {}, {}, set(), False
    i = 5
    while i < len(w):
        op, n = w[i] & 0xffff, w[i] >> 16
        if not n: break
        ids = w[i + 1:i + n]
        if op == 71 and ids[1] in (33, 34): where.setdefault(ids[0], {})[ids[1]] = ids[2]
        elif op in (55, 59): root[ids[1]] = ids[1]   # (a function's parameter: its argument counts as written at the call)
        elif op in ACCESS and ids[2] in root: root[ids[1]] = root[ids[2]]
        elif op not in READS and op not in NAMES:
            # (a literal that happens to equal an id only makes a buffer count as written)
            written |= {root[x] for x in ids if x in root}
            if op == 62 and ids[0] not in root: raw = True
        i += n
    return {(d[34], d[33]) for v, d in where.items() if v in written and 33 in d and 34 in d}, raw

# A texture a kernel both reads and writes (access::read_write), read at a pixel and then written at it
# (computepreparetransparencieslayers moves the scene colour out of the layer it then clears: read, write 0). Metal
# orders a thread's write before its later read only across fence(); without one between the read and the write, the
# write can land before the read has its data, and the read returns the new value. On wet ground whole 8x4 blocks of
# the scene behind the water read 0 and showed black. A fence before each such write. RN_FENCE_READ_WRITE=0: as before.
def fence_read_write(msl):
    if os.environ.get('RN_FENCE_READ_WRITE') == '0' or 'access::read_write' not in msl: return msl
    names = set(re.findall(r'access::read_write> (m_\w+) \[\[', msl))
    if not names or 'void spvImageFence(' not in msl: return msl
    out, read = [], set()
    for line in msl.split('\n'):
        for n in names:
            if re.search(r'\b' + n + r'\.read\(', line): read.add(n)
        m = re.match(r'^(\s*)((?:\w+\.)?(m_\w+))\.write\(', line)
        fence = 'spvImageFence(' + (m.group(2) if m else '') + ');'
        if m and m.group(3) in read and not (out and out[-1].strip() == fence):
            out.append(m.group(1) + fence)   # (the handle is in a const struct: fence() through a copy, as SPIRV-Cross does)
        out.append(line)
        if re.match(r'^[{}]$', line): read = set()   # (a new function)
    return '\n'.join(out)

# Vulkan drops an image store outside the image (texel coordinate validation); Metal leaves it undefined, and on Apple
# GPUs the store can land in whatever memory follows the texture (passes whose grid is rounded up past the image's
# edge, such as the blur 25d16540d3a58f5e, store there). Every image store goes through rn_w, which checks the
# coordinates as Vulkan does. RN_GUARD_WRITES=0: as before.
GUARD_WRITE_HELPERS = """
template<typename T, access A, typename V> static inline void rn_w(texture1d<T, A> t, V v, uint c) { if (c < t.get_width()) t.write(v, c); }
template<typename T, access A, typename V> static inline void rn_w(texture1d_array<T, A> t, V v, uint c, uint s) { if (c < t.get_width() && s < t.get_array_size()) t.write(v, c, s); }
template<typename T, access A, typename V> static inline void rn_w(texture2d<T, A> t, V v, uint2 c) { if (c.x < t.get_width() && c.y < t.get_height()) t.write(v, c); }
template<typename T, access A, typename V> static inline void rn_w(texture2d<T, A> t, V v, uint2 c, uint l) { if (c.x < t.get_width(l) && c.y < t.get_height(l)) t.write(v, c, l); }
template<typename T, access A, typename V> static inline void rn_w(texture2d_array<T, A> t, V v, uint2 c, uint s) { if (c.x < t.get_width() && c.y < t.get_height() && s < t.get_array_size()) t.write(v, c, s); }
template<typename T, access A, typename V> static inline void rn_w(texture2d_array<T, A> t, V v, uint2 c, uint s, uint l) { if (c.x < t.get_width(l) && c.y < t.get_height(l) && s < t.get_array_size()) t.write(v, c, s, l); }
template<typename T, access A, typename V> static inline void rn_w(texture3d<T, A> t, V v, uint3 c) { if (c.x < t.get_width() && c.y < t.get_height() && c.z < t.get_depth()) t.write(v, c); }
template<typename T, access A, typename V> static inline void rn_w(texture3d<T, A> t, V v, uint3 c, uint l) { if (c.x < t.get_width(l) && c.y < t.get_height(l) && c.z < t.get_depth(l)) t.write(v, c, l); }
template<typename T, access A, typename V> static inline void rn_w(texturecube<T, A> t, V v, uint2 c, uint f) { if (c.x < t.get_width() && c.y < t.get_height() && f < 6) t.write(v, c, f); }
template<typename T, access A, typename V> static inline void rn_w(texturecube_array<T, A> t, V v, uint2 c, uint f, uint s) { if (c.x < t.get_width() && c.y < t.get_height() && f < 6 && s < t.get_array_size()) t.write(v, c, f, s); }
template<typename T, access A, typename V> static inline void rn_w(texture_buffer<T, A> t, V v, uint c) { if (c < t.get_width()) t.write(v, c); }
"""
def guard_writes(msl):
    if os.environ.get('RN_GUARD_WRITES') == '0' or not re.search(r'access::(write|read_write)>', msl): return msl
    out, n = [], 0
    for line in msl.split('\n'):
        m = re.match(r'^(\s*)([\w.\[\]]+)\.write\((.*)\);\s*$', line)
        if m and _balanced(m.group(3)):
            out.append('%srn_w(%s, %s);' % (m.group(1), m.group(2), m.group(3))); n += 1
        else: out.append(line)
    if not n: return msl
    return re.sub(r'(using namespace metal;\n)', lambda m: m.group(1) + GUARD_WRITE_HELPERS, '\n'.join(out), count=1)

# The engine's texture tables are one descriptor set: binding 0 the 2D images, 1 the cubes, 2 the volumes, each indexed
# from 0. SPIRV-Cross gives a set one runtime-sized array: a second one ("Overlapping binding") it reads through a cast of
# the first, from the first's own start, so a volume's index found a 2D image (the hair density volumes that darken skin
# under hair: a small 2D texture read as solid hair, and faces came out black). The renderer writes the whole set as one
# run, in binding order (rn_draw.m, encode_set), so a later table begins after the ones before it. The sizes are the
# engine's; rn_descriptor.m checks them against the layouts it creates.
TABLE_BASE = {0: 0, 1: 65536, 2: 65536 + 4096}
def table_bases(msl, binding):
    err = []
    def fix(m):
        this, first = binding.get(m.group(2)), binding.get(m.group(5))
        if first != 0 or this not in TABLE_BASE: err.append('table %s over %s' % (this, first)); return m.group(0)
        return '%s_%s {%s(&%s.m_%s) + %d};' % (m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), TABLE_BASE[this])
    msl = re.sub(r'(spvDescriptorArray<[^;{}]*> )_(\d+) \{(reinterpret_cast<const device spvDescriptor<[^;{}]*>\*>)\(&(\w+)\.m_(\d+)\)\};', fix, msl)
    left = [l for l in msl.split('\n') if 'reinterpret_cast<const device spvDescriptor<' in l and ') + ' not in l]
    return msl, ('texture tables: ' + '; '.join(err or left)[:160]) if err or left else None

def convert(path):
    h = os.path.basename(path)[:-4]
    refl = json.loads(subprocess.run([xc, path, '--reflect'], capture_output=True, text=True, check=True).stdout)
    ep = refl['entryPoints'][0]
    stage = ep['mode']
    rt = stage in RT_STAGES
    if rt:   # ray tracing: the compute rewrite (tools/rt_shaders.py) goes through the rest as a compute shader
        data, rt_stage, _ = rt_shaders.rewrite(open(path, 'rb').read())
        path = os.path.join(tempfile.mkdtemp(), h + '.spv'); open(path, 'wb').write(data)
        refl = json.loads(subprocess.run([xc, path, '--reflect'], capture_output=True, text=True, check=True).stdout)
        ep = refl['entryPoints'][0]; stage = 'comp'
    if stage not in STAGE: return h, None, 'stage %s' % stage
    data, rq_ci, rq_n = rq_patch(open(path, 'rb').read())
    data, cas = cas64_patch(data)
    data, mm_ids = minmax_patch(data, MINMAX[h]) if h in MINMAX else (data, {})
    if rq_n or cas or mm_ids:
        path = os.path.join(tempfile.mkdtemp(), h + '.spv'); open(path, 'wb').write(data)
    fn = 's_' + h
    # MSL 3.1: native texture atomics. Below it SPIRV-Cross emulates an image atomic with a hidden buffer pointer in the
    # argument buffer slot after the image (m_<id>_atomic), which no Vulkan binding fills: the atomic ORs of the view-mask
    # passes (0052a6d89d9efc4b and 60 others) went to whatever address that slot held, the engine's mesh table at the
    # start of the geometry buffer, and its ruined index counts (0xaaaaaabe...) made the flashing, exploding draws in Peru.
    cmd = [xc, path, '--msl', '--msl-version', '30100', '--msl-argument-buffers', '--msl-argument-buffer-tier', '2',
           # Every variable starts at zero. SPIR-V may leave one unset on a path that does not matter (an atomic's result, kept by
           # the first lane alone and broadcast from it); for -std=metal3.1 and later Metal's compiler takes the read of an
           # unset variable as proof that the path cannot happen, and drops the simd_is_first() test before the atomic: each of
           # the 32 lanes counted, the instance lists (897846e53434d6dc) grew 32 times too long and ran over the model states
           # behind them (foliage flashing in Peru, garbage counts read back by the engine, GPU page faults).
           '--force-zero-initialized-variables',
           '--rename-entry-point', ep['name'], fn, stage]
    if rt: cmd += ['--msl-discrete-descriptor-set', '7']
    # id Tech 8's bindless tables are runtime-sized arrays, which MSL only allows in device-space argument buffers
    for k in range(7 if rt else 8): cmd += ['--msl-device-argument-buffer', str(k)]
    if stage == 'vert' and h not in NO_FLIP: cmd.append('--flip-vert-y')   # Vulkan clip space y points down, Metal's up
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: return h, None, r.stderr.strip()[:200]
    # Metal has no doubles: the few shaders that use them (number formatting) run in float
    msl = re.sub(r'\bdouble([234]?)\b', r'float\1', r.stdout)
    var_binding = {}
    for k in ('textures', 'separate_images'):
        for v in refl.get(k, []):
            m = re.search(r'(\d+)$', v['name'])
            if m: var_binding[m.group(1)] = v['binding']
    msl = re.sub(r'^intersection_params spvMakeIntersectionParams\(', 'static inline intersection_params spvMakeIntersectionParams(', msl, flags=re.M)   # (one per shader: no external symbol)
    # every structure the renderer builds holds triangles (rn_rt.m): telling the query so lets the GPU skip the
    # bounding-box and curve paths, as the trace kernel already does (rt_glue.py)
    msl = msl.replace('    intersection_params ip;\n    if ((flags & 1) != 0)', '    intersection_params ip;\n    ip.assume_geometry_type(geometry_type::triangle);\n    if ((flags & 1) != 0)', 1)
    # SPIRV-Cross keeps NoContraction arithmetic exact with helpers marked optnone: unoptimised, never inlined, and
    # 2.4 times the GPU time of the plain expression. Without fast math the compiler may not contract or reorder
    # anything, so the same helpers inlined give the same bits; with relaxed or fast math they stay as they are
    if not RELAXED: msl = msl.replace('[[clang::optnone]] ', 'static inline __attribute__((always_inline)) ')
    msl, rq_err = rq_msl(msl, rq_ci)
    if rq_err: return h, None, 'ray query: ' + rq_err
    msl, cas_err = cas64_msl(msl, cas)
    if cas_err: return h, None, cas_err
    mm_count = 0
    if mm_ids:
        msl, mm_count, mm_missed = minmax_msl(msl, mm_ids)
        if mm_missed: return h, None, 'minmax: a sample form not handled: ' + '; '.join(mm_missed)
        if not mm_count: print('  minmax: %s: no sample through its minimum / maximum sampler' % h, file=sys.stderr)
    # An atomic on one component of a vector in memory (SHaRC's per-channel adds on a uint4): MSL takes no address of
    # a vector component, so the component is addressed as the vector's n-th scalar
    msl = re.sub(r'\(device (atomic_u?int)\*\)&([^,;]+?)\.([xyzw])(?=, )',
                 lambda m: '(device %s*)((device uint*)&%s + %d)' % (m.group(1), m.group(2), 'xyzw'.index(m.group(3))), msl)
    # a ray tracing module runs as a function of the trace kernel, without the entry point's built-ins: its subgroup
    # lane (the hit shaders' ray query code asks for it) reads as lane 0
    if rt: msl = re.sub(r'\bgl_SubgroupInvocationID\b(?! \[\[)', '0u', msl)
    msl = re.sub(r'(\d)lf\b', r'\1f', msl)   # (and their literals)
    # Metal has no shader clock (GL_ARB_shader_clock): id Tech 8's materials read it to time themselves for its
    # profiling views; a clock that stays at 0 costs them nothing
    msl = msl.replace('clock2x32ARB()', 'uint2(0u)').replace('clockARB()', '0ul')
    # A vertex function takes no [[threads_per_simdgroup]] (Indy's MOTOR reads gl_SubgroupSize in a few vertex
    # shaders, for a ballot); Apple GPUs' SIMD-groups are 32 wide, so the parameter becomes that constant
    # A whole struct stored through a coherent (volatile) buffer: Metal has no volatile copy assignment for structs, so
    # that buffer drops volatile (a struct store was never one access anyway).
    structs = set(re.findall(r'^struct (\w+)\n\{', msl, flags=re.M))
    for t, name in set(re.findall(r'volatile device (\w+)\s*[*&]\s*(\w+)', msl)):
        for rhs in re.findall(r'\b%s\)?[^;=\n]*\] = (_\w+);' % re.escape(name), msl):
            if re.search(r'^\s+(%s) %s(?: = \{\})?;' % ('|'.join(map(re.escape, structs)) or '$^', re.escape(rhs)), msl, flags=re.M):
                msl = re.sub(r'volatile (device %s\s*[*&]\s*%s\b)' % (re.escape(t), re.escape(name)), r'\1', msl)
                break
    msl = re.sub(r'^(vertex [^\n]*?), uint gl_SubgroupSize \[\[threads_per_simdgroup\]\]\)\n\{\n',
                 r'\1)\n{\n    const uint gl_SubgroupSize = 32u;\n', msl, flags=re.M)
    # Vulkan's min/max/clamp return the other operand when one is NaN (GLSL.std.450 FMin/FMax/FClamp on every
    # driver id Tech 8 ships for); SPIRV-Cross writes Metal's fast:: ones, which may pass the NaN on. Loops that end on
    # a clamped bound (strandsrasterizesegments, computecloudshadowlut) then never end and hang the GPU
    msl = re.sub(r'\bfast::(min|max|clamp)\(', r'precise::\1(', msl)
    msl, tab_err = table_bases(msl, var_binding)
    if tab_err: return h, None, tab_err
    msl = guard_loops(msl)
    msl = guard_index(msl)
    msl = fence_read_write(msl)
    msl = guard_writes(msl)
    # A vertex at w = -inf is how a shader kills its triangles (watergbuffer: grid cells without water). Apple's
    # clipper doesn't drop those triangles; it clips them into slivers that reach the near plane (the cyan water haze
    # in the e1m1 intro). An all-NaN position makes the GPU cull every primitive that touches the vertex.
    if stage == 'vert':
        msl = re.sub(r'gl_Position = float4\([^;]*as_type<float>\(0xff800000u /\* -inf \*/\)\);',
                     'gl_Position = float4(as_type<float>(0x7fc00000u /* NaN: culls the primitive */));', msl)
    if not rt: open(os.path.join(out, 'msl', h + '.metal'), 'w').write(msl)
    stored, raw = stored_buffers(data)
    # variable id -> (set, binding, kind) from the reflection
    var = {}
    for k, kind in (('ubos', 'b'), ('ssbos', 'b'), ('textures', 't'), ('separate_images', 't'),
                    ('separate_samplers', 's'), ('images', 'w'), ('acceleration_structures', 'b')):
        for v in refl.get(k, []):
            m = re.search(r'(\d+)$', v['name'])
            if m: var[m.group(1)] = (v['set'], v['binding'], kind)
    lines = ['S %s %s' % (h, stage)]
    if raw: lines.append('X ' + h)
    if mm_count: lines.append('M ' + h)
    # argument buffer structs: struct spvDescriptorSetBufferN { <type> m_<id> [[id(k)]]; ... }
    sets = {}
    for m in re.finditer(r'struct spvDescriptorSetBuffer(\d+)\n\{\n(.*?)\n\};', msl, re.S):
        s = int(m.group(1)); off = 0
        for fl in m.group(2).split('\n'):
            if fl.lstrip().startswith('//'): continue   # ("Overlapping binding": a field SPIRV-Cross left out takes no space)
            cm = re.search(r'\b_rn_ci_(\d+) \[\[id\(', fl)   # an acceleration structure's custom index table (rq_msl)
            if cm:
                if cm.group(1) in var: lines.append('F %s %d %d %d 1 c' % (h, var[cm.group(1)][0], var[cm.group(1)][1], off))
                off += 8; continue
            fm = re.search(r'\bm_(\d+)(Smplr)?(?:\s*\[(\d+)\])?\s*\[\[id\((\d+)\)\]\]', fl)
            if not fm:
                if '[[id(' in fl: print('  unparsed argument buffer field:', h, fl.strip(), file=sys.stderr)
                continue
            vid, cnt = fm.group(1), int(fm.group(3) or 1)
            am = re.match(r'\s*(?:const\s+)?array<.*,\s*(\d+)>\s+m_', fl)   # array<texture2d<float>, N> m_x
            if am: cnt = int(am.group(1))
            if vid in var:
                vs, vb, kind = var[vid]
                if fm.group(2): kind = 's'   # the sampler half of a combined image sampler
                elif kind == 't' and ('access::write' in fl or 'access::read_write' in fl): kind = 'w'
                elif kind == 'b' and re.match(r'\s*device\s', fl) and (vs, vb) in stored: kind = 'B'   # a storage buffer the shader writes
                # count 0: a runtime-sized array (the bindless tables); the renderer sizes it from the bound set
                lines.append('F %s %d %d %d %d %s' % (h, vs, vb, off, 0 if 'unsized array hack' in fl else cnt, kind))
            off += 8 * cnt
        sets[s] = off
    # the entry point's buffers
    sig = re.search(r'(?:vertex|fragment|kernel) [^\n]*\b%s\((.*?)\)\n' % fn, msl, re.S)
    if sig:
        for pm in re.finditer(r'spvDescriptorSetBuffer(\d+)& \w+ \[\[buffer\((\d+)\)\]\]', sig.group(1)):
            s = int(pm.group(1)); lines.append('T %s %d %d %d' % (h, s, int(pm.group(2)), sets.get(s, 0)))
    for pc in refl.get('push_constants', []):
        tname = pc['type']
        size = 0
        t = refl.get('types', {}).get(tname)
        if t:
            for mem in t.get('members', []):
                size = max(size, mem.get('offset', 0) + 16)
        pm = re.search(r'constant \w+& %s \[\[buffer\((\d+)\)\]\]' % re.escape('_' + pc['name'].lstrip('_')), sig.group(1)) if sig else None
        if not pm and sig:
            pm = re.search(r'constant %s& \w+ \[\[buffer\((\d+)\)\]\]' % re.escape(tname), sig.group(1))
        if pm: lines.append('P %s %s %d' % (h, pm.group(1), size))
    for a in refl.get('inputs', []) if stage == 'vert' else []:
        if 'location' in a: lines.append('A %s %d' % (h, a['location']))
    for o in refl.get('outputs', []) if stage == 'frag' else []:
        if 'location' in o: lines.append('C %s %d' % (h, o['location']))
    if stage == 'comp' and not rt:
        ws = ep.get('workgroup_size', [1, 1, 1])
        lines.append('W %s %d %d %d' % (h, ws[0], ws[1], ws[2]))
    if rt:
        try: text, params = rt_glue.module_msl(h, msl, rt_stage)
        except Exception as e: return h, None, 'rt glue: %s' % e
        rt_mods[h] = (rt_stage, text, params, set(sets))
    return h, lines, None

def compile_air(h):
    m = os.path.join(out, 'msl', h + '.metal'); a = os.path.join(out, 'air', h + '.air')
    if os.path.exists(a) and os.path.getmtime(a) >= os.path.getmtime(m): return h, None
    # SHADER_LINES=1: line tables, so Metal's shader validation (MTL_SHADER_VALIDATION=1) names the source line of a bad access
    dbg = ['-gline-tables-only'] if os.environ.get('SHADER_LINES') else []
    r = subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-mmacosx-version-min=15.0', '-O2', *MATH, '-w'] + dbg + ['-c', m, '-o', a], capture_output=True, text=True)
    return h, (r.stderr.strip()[:300] if r.returncode else None)

if one:
    h, lines, err = convert(one)
    if err or h in rt_mods: sys.exit('shader %s: %s' % (h, err or 'a ray tracing stage'))
    drop = re.compile(r'^\s*(#include <[a-z_/.]+>|using namespace metal;)\s*$')
    body = '\n'.join(l for l in open(os.path.join(out, 'msl', h + '.metal')).read().split('\n') if not drop.match(l))
    open(os.path.join(out, h + '.metal'), 'w').write(
        '#include <metal_stdlib>\n#include <metal_atomic>\n#include <simd/simd.h>\nusing namespace metal;\nnamespace n%s {\n%s\n}\n' % (h, body))
    open(os.path.join(out, h + '.manifest'), 'w').write('\n'.join(lines) + '\n')
    sys.exit(0)
spv = sorted(glob.glob(os.path.join(src, '*.spv')))
manifest, failed = [], []
with cf.ThreadPoolExecutor(jobs) as ex:
    for h, lines, err in ex.map(convert, spv):
        if err: failed.append((h, err))
        else: manifest += lines
def write_failed():   # every failure, one per line (the summary below shows the first 20)
    open(os.path.join(out, 'failed.txt'), 'w').write(''.join('%s %s\n' % (h, e.replace('\n', ' ')) for h, e in failed))
ok = [l.split()[1] for l in manifest if l.startswith('S ') and l.split()[1] not in rt_mods]
# ray tracing: every module in one file (rt.metal -> air/rt.air), module indices in the manifest
rt_air = None
if rt_mods:
    order = sorted(rt_mods)
    mods = [(h,) + rt_mods[h] for h in order]
    manifest += ['R %s %d %s' % (h, k, rt_mods[h][0]) for k, h in enumerate(order)]
    open(os.path.join(out, 'rt.metal'), 'w').write(rt_glue.generate(mods))
    rt_air = os.path.join(out, 'air', 'rt.air')
    if source: rt_air = None; print('rt.metal: %d ray tracing modules (source)' % len(mods))
    else:
        r = subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-mmacosx-version-min=15.0', '-O2', *MATH, '-w', '-c', os.path.join(out, 'rt.metal'), '-o', rt_air],
                           capture_output=True, text=True)
        if r.returncode:
            print('rt.metal: ' + r.stderr.strip()[:3000]); rt_air = None
            manifest = [l for l in manifest if not l.startswith('R ')]
        else: print('rt.metal: %d ray tracing modules' % len(mods))
if source:
    # Each shader in a namespace of its own (every one defines the same helper types), a few dozen to a file: macOS
    # compiles source a library at a time, and a failure costs one batch, not all of them.
    HEADER = '#include <metal_stdlib>\n#include <metal_atomic>\n#include <simd/simd.h>\nusing namespace metal;\n'
    HEADER += MINMAX_CONSTANT
    DROP = re.compile(r'^\s*(#include <[a-z_/.]+>|using namespace metal;|constant bool rn_minmax(_in)? .*)\s*$')
    bad = {h for h, _ in failed}
    sd = os.path.join(out, 'source'); os.makedirs(sd, exist_ok=True)
    for f in os.listdir(sd):
        if f.endswith('.metal'): os.remove(os.path.join(sd, f))
    names = [h for h in ok if h not in bad]; PER = 40
    for b in range(0, len(names), PER):
        parts = [HEADER]
        for h in names[b:b + PER]:
            body = '\n'.join(l for l in open(os.path.join(out, 'msl', h + '.metal')).read().split('\n') if not DROP.match(l))
            parts.append('namespace n%s {\n%s\n}\n' % (h, body))
        open(os.path.join(sd, 'batch_%03d.metal' % (b // PER)), 'w').write(''.join(parts))
    if rt_mods: open(os.path.join(sd, 'rt.metal'), 'w').write(open(os.path.join(out, 'rt.metal')).read())
    manifest = [l for l in manifest if l.split()[1] not in bad]
    open(os.path.join(sd, 'manifest.txt'), 'w').write('\n'.join(manifest) + '\n')
    write_failed()
    print('%d shaders -> %s (Metal source, %d failed)' % (len(names) + len(rt_mods), sd, len(failed)))
    for h, e in failed[:20]: print('  %s: %s' % (h, e))
    sys.exit(0)
with cf.ThreadPoolExecutor(jobs) as ex:
    for h, err in ex.map(compile_air, ok):
        if err: failed.append((h, 'metal: ' + err))
bad = {h for h, _ in failed}
manifest = [l for l in manifest if l.split()[1] not in bad]
airs = [os.path.join(out, 'air', h + '.air') for h in ok if h not in bad] + ([rt_air] if rt_air else [])
lib = os.path.join(out, 'doom.metallib')
# metallib takes the list through a response file (thousands of shaders); quoted, as paths may have spaces
rsp = os.path.join(out, 'air.rsp'); open(rsp, 'w').write('\n'.join('"%s"' % a for a in airs))
subprocess.run(['xcrun', 'metallib', '@' + rsp, '-o', lib], check=True)
open(os.path.join(out, 'manifest.txt'), 'w').write('\n'.join(manifest) + '\n')
write_failed()
print('%d shaders -> %s (%d failed)' % (len(airs), lib, len(failed)))
for h, e in failed[:20]: print('  %s: %s' % (h, e))
