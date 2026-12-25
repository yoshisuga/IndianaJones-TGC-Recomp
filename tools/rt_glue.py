"""MSL glue for the ray tracing modules (tools/rt_shaders.py rewrites them, tools/shaders.py runs both).

Each module (SPIRV-Cross MSL, entry point s_<hash>) goes into namespace m_<hash> with its entry point as a plain
function entry(RtIn&, its parameters). rt_trace (a Metal intersection_query) runs the hit groups' any hit and
closest hit and the miss shaders through rt_call; one kernel rt_<hash> per raygen."""
import re

RTIN_FIELDS = {'LaunchId', 'LaunchSize', 'WorldRayOrigin', 'WorldRayDirection', 'ObjectRayOrigin', 'ObjectRayDirection',
               'RayTmin', 'RayTmax', 'HitT', 'PrimitiveId', 'InstanceCustomIndex', 'InstanceId', 'InstanceIndex',
               'GeometryIndex', 'HitKind', 'IncomingRayFlags', 'ObjectToWorld', 'WorldToObject'}

def module_msl(h, msl, stage='rgen'):
    """a module's MSL -> (namespace text, entry parameter list)"""
    msl = re.sub(r'^(#include|#pragma|using namespace).*\n', '', msl, flags=re.M)
    # trace stubs get a body that calls ::rt_trace (the payload by reference, writable)
    def stub(m):
        ps = [p.strip() for p in m.group(2).split(',')]
        names = [p.split()[-1].lstrip('&') for p in ps]
        ps[-1] = ps[-1].replace('thread const ', 'thread ')
        return ('void %s(thread RtIn& rtin, RtFnTab rtfns, %s)\n{\n    ::rt_trace(rtin, rtfns, %s, (thread void*)&%s, sizeof(%s));\n}'
                % (m.group(1), ', '.join(ps), ', '.join(names[:10]), names[10], names[10]))
    msl = re.sub(r'void (rt_trace_\d+)\(([^)]*)\)\n\{\n\}', stub, msl)
    msl = re.sub(r'(?<!void )\b(rt_trace_\d+)\((?!thread RtIn)', r'\1(rtin, rtfns, ', msl)
    # the entry point -> entry(RtIn&, its parameters without attributes)
    m = re.search(r'kernel void s_%s\((.*?)\)\n\{' % h, msl, re.S)
    if not m: raise ValueError('no entry point')
    params = [p.strip() for p in re.sub(r'\s*\[\[[^\]]*\]\]', '', m.group(1)).split(',') if p.strip()]
    msl = msl[:m.start()] + 'static inline void entry(thread RtIn& rtin%s%s)\n{' % (', RtFnTab rtfns' if stage == 'rgen' else '', ''.join(', ' + p for p in params)) + msl[m.end():]
    # the Private stand-ins, initialised from the trace
    def init(m):
        ind, t, n = m.group(1), m.group(2), m.group(3)
        if n == 'payload': return '%sthread %s& rt_payload = *(thread %s*)rtin.payload;' % (ind, t, t)
        if n == 'hitattr': return '%s%s rt_hitattr = %s(rtin.bary);' % (ind, t, t)
        if n == 'ignored': return '%sthread bool& rt_ignored = rtin.ignored;' % ind
        if n in RTIN_FIELDS: return '%s%s rt_%s = %s(rtin.%s);' % (ind, t, n, t, n)
        return m.group(0)
    msl = re.sub(r'^(\s+)([\w:<>]+) rt_(\w+)(?: = [^;]*)?;', init, msl, flags=re.M)
    if stage != 'rgen': msl = msl.replace('thread RtIn& rtin', 'thread RtHitIn& rtin')   # hit / miss: no trace state
    return 'namespace m_%s {\n%s\n} // m_%s\n' % (h, msl, h), params

PRELUDE = """#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
using namespace raytracing;
struct RtCtx { ulong raygen, miss, miss_stride, hit, hit_stride; uint size_x, size_y, size_z, ngroup; };   // rn_rt.m's
struct RtSets;
// the hit / miss shaders' interface: the inputs and the payload (12 bytes at most) by value (RtVals)
#define RT_FIELDS \
    uint3 LaunchId, LaunchSize; float3 WorldRayOrigin, WorldRayDirection, ObjectRayOrigin, ObjectRayDirection; \
    float RayTmin, RayTmax, HitT; uint PrimitiveId, InstanceCustomIndex, InstanceId, InstanceIndex, GeometryIndex, HitKind, IncomingRayFlags; \
    float4x3 ObjectToWorld, WorldToObject; \
    float2 bary; bool ignored; uint gl_SubgroupSize, gl_SubgroupInvocationID;
struct RtVals { RT_FIELDS uint4 payload; };
struct RtFnTab {};   // (the hit / miss shaders: rt_dispatch, one copy of each, not inlined per trace)
static void rt_dispatch(int m, thread RtVals& c, ulong rec, ulong sets);
struct RtHitIn { RT_FIELDS thread void* payload; device const RtSets* sets; };
struct RtIn { RT_FIELDS thread void* payload; device const RtSets* sets; constant RtCtx* ctx; device const int4* groups; };
template<typename A, typename B> static inline void rt_copy(thread A& a, thread const B& b) {
    a.LaunchId = b.LaunchId; a.LaunchSize = b.LaunchSize; a.WorldRayOrigin = b.WorldRayOrigin; a.WorldRayDirection = b.WorldRayDirection;
    a.ObjectRayOrigin = b.ObjectRayOrigin; a.ObjectRayDirection = b.ObjectRayDirection; a.RayTmin = b.RayTmin; a.RayTmax = b.RayTmax;
    a.HitT = b.HitT; a.PrimitiveId = b.PrimitiveId; a.InstanceCustomIndex = b.InstanceCustomIndex; a.InstanceId = b.InstanceId;
    a.InstanceIndex = b.InstanceIndex; a.GeometryIndex = b.GeometryIndex; a.HitKind = b.HitKind; a.IncomingRayFlags = b.IncomingRayFlags;
    a.ObjectToWorld = b.ObjectToWorld; a.WorldToObject = b.WorldToObject;
    a.bary = b.bary; a.ignored = b.ignored; a.gl_SubgroupSize = b.gl_SubgroupSize; a.gl_SubgroupInvocationID = b.gl_SubgroupInvocationID;
}
static void rt_trace(thread RtIn& in, RtFnTab fns, acceleration_structure<instancing> as, uint flags, uint mask, uint sbt_off, uint sbt_stride,
                     uint miss, float3 o, float tmin, float3 d, float tmax, thread void* payload, uint size);
"""

TRACE = """
// ---- vkCmdTraceRaysKHR's ray: Vulkan's pipeline rules over a Metal intersection_query ----
// Shader binding table: a record is a 32-byte group handle (rn_rt.m: {magic, group index, ...}) followed by the
// record's data. A group is {closest hit, any hit, general (raygen / miss)} module indices, -1 for none.
static int4 rt_group(thread RtIn& in, ulong rec) {
    device const uint* h = reinterpret_cast<device const uint*>(rec);
    return h[0] == 0x52545049u && h[1] < in.ctx->ngroup ? in.groups[h[1]] : int4(-1);
}
// The hit group record of a triangle: instance's record offset (its Metal user id: rn_rt.m's instance conversion)
// + the trace's offset + the trace's stride * the geometry's index in its BLAS (Vulkan's rule, the offsets 4 bits)
static ulong rt_hit_record(thread RtIn& in, uint user, uint geometry, uint sbt_off, uint sbt_stride) {
    return in.ctx->hit + in.ctx->hit_stride * ulong(user + (sbt_off & 15u) + (sbt_stride & 15u) * geometry);
}
// One shader of a record: its inputs by value, the payload in and out (16 bytes at most; 12 in this engine)
static bool rt_run(int module, thread RtIn& in, ulong rec, thread void* payload, uint size) {
    RtVals c; rt_copy(c, in); c.ignored = false; c.payload = uint4(0);
    thread uint* p = (thread uint*)payload;
    uint n = min((size + 3u) / 4u, 4u);
    for (uint i = 0; i < n; i++) c.payload[i] = p[i];
    rt_dispatch(module, c, rec + 32, reinterpret_cast<ulong>(in.sets));
    for (uint i = 0; i < n; i++) p[i] = c.payload[i];
    return c.ignored;
}
// gl_RayFlags: 1 opaque, 2 no opaque, 4 terminate on first hit, 8 skip closest hit, 16 / 32 cull back / front facing
// triangles, 64 / 128 cull opaque / no opaque
static void rt_trace(thread RtIn& in, RtFnTab fns, acceleration_structure<instancing> as, uint flags, uint mask, uint sbt_off, uint sbt_stride,
                     uint miss, float3 o, float tmin, float3 d, float tmax, thread void* payload, uint size) {
    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    if (flags & 1u) ip.force_opacity(forced_opacity::opaque);
    else if (flags & 2u) ip.force_opacity(forced_opacity::non_opaque);
    if (flags & 16u) ip.set_triangle_cull_mode(triangle_cull_mode::back);
    else if (flags & 32u) ip.set_triangle_cull_mode(triangle_cull_mode::front);
    if (flags & 64u) ip.set_opacity_cull_mode(opacity_cull_mode::opaque);
    else if (flags & 128u) ip.set_opacity_cull_mode(opacity_cull_mode::non_opaque);
    if (flags & 4u) ip.accept_any_intersection(true);
    intersection_query<instancing, triangle_data> q;
    q.reset(ray(o, d, tmin, tmax), as, mask & 0xffu, ip);

    // what every shader of this ray sees
    RtIn h = in;
    h.WorldRayOrigin = o; h.WorldRayDirection = d; h.RayTmin = tmin; h.IncomingRayFlags = flags; h.payload = payload;

    // Candidates are the triangles that are not opaque. A hit group's any hit shader accepts or ignores each (what it
    // wrote to the payload stays either way); a group without one accepts.
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        ulong rec = rt_hit_record(in, q.get_candidate_user_instance_id(), q.get_candidate_geometry_id(), sbt_off, sbt_stride);
        int any = rt_group(in, rec).y;
        if (any >= 0) {
            h.RayTmax = h.HitT = q.get_candidate_triangle_distance();
            h.PrimitiveId = q.get_candidate_primitive_id(); h.GeometryIndex = q.get_candidate_geometry_id();
            h.InstanceId = h.InstanceIndex = q.get_candidate_instance_id();
            h.bary = q.get_candidate_triangle_barycentric_coord();
            h.ObjectToWorld = q.get_candidate_object_to_world_transform(); h.WorldToObject = q.get_candidate_world_to_object_transform();
            h.HitKind = q.is_candidate_triangle_front_facing() ? 0xFEu : 0xFFu;
            if (rt_run(any, h, rec, payload, size)) continue;
        }
        q.commit_triangle_intersection();
        if (flags & 4u) { q.abort(); break; }
    }

    if (q.get_committed_intersection_type() != intersection_type::triangle) {   // nothing hit: the miss shader
        ulong rec = in.ctx->miss + in.ctx->miss_stride * ulong(miss & 0xffffu);
        int m = rt_group(in, rec).z;
        h.RayTmax = h.HitT = tmax;
        if (m >= 0) rt_run(m, h, rec, payload, size);
        return;
    }
    if (flags & 8u) return;
    ulong rec = rt_hit_record(in, q.get_committed_user_instance_id(), q.get_committed_geometry_id(), sbt_off, sbt_stride);
    int closest = rt_group(in, rec).x;
    if (closest < 0) return;
    h.RayTmax = h.HitT = q.get_committed_distance();
    h.PrimitiveId = q.get_committed_primitive_id(); h.GeometryIndex = q.get_committed_geometry_id();
    h.InstanceId = h.InstanceIndex = q.get_committed_instance_id();
    h.bary = q.get_committed_triangle_barycentric_coord();
    h.ObjectToWorld = q.get_committed_object_to_world_transform(); h.WorldToObject = q.get_committed_world_to_object_transform();
    h.HitKind = q.is_committed_triangle_front_facing() ? 0xFEu : 0xFFu;
    rt_run(closest, h, rec, payload, size);
}
"""

KERNEL = """// The raygen record's group (in GPU memory: the CPU can't read it) picks the module. A pipeline is built for one raygen
// (rt_raygen, its module index; -1 or none: all of them in one). The driver reserves a kernel's worst case of private
// memory for every thread the GPU can hold: 2.9 GB for all in one on a 30-core M3 Max, 0.9 GB for one. rt_which tells
// the renderer which raygen a record holds; a pipeline that meets another raygen's record does nothing.
constant int rt_raygen_c [[function_constant(65000)]];
constant int rt_raygen = is_function_constant_defined(rt_raygen_c) ? rt_raygen_c : -1;
kernel void rt_which(constant RtCtx& ctx [[buffer(1)]], device uint* out [[buffer(2)]]) {   // -> the group index + 1, 0: not a record
    device const uint* h = reinterpret_cast<device const uint*>(ctx.raygen);
    *out = h[0] == 0x52545049u && h[1] < ctx.ngroup ? h[1] + 1 : 0u;
}
kernel void rt_main(device const RtSets& sets [[buffer(0)]], constant RtCtx& ctx [[buffer(1)]],
                    device const int4* groups [[buffer(2)]], 
                    uint3 tid [[thread_position_in_grid]],
                    uint simd_size [[threads_per_simdgroup]], uint simd_lane [[thread_index_in_simdgroup]]) {
    if (tid.x >= ctx.size_x || tid.y >= ctx.size_y || tid.z >= ctx.size_z) return;
    RtIn in = {};
    in.LaunchId = tid; in.LaunchSize = uint3(ctx.size_x, ctx.size_y, ctx.size_z);
    in.sets = &sets; in.ctx = &ctx; in.groups = groups;
    in.gl_SubgroupSize = simd_size; in.gl_SubgroupInvocationID = simd_lane;
    ulong rec = ctx.raygen + 32;
    switch (rt_group(in, ctx.raygen).z) {
%(cases)s
    default: break;
    }
}
"""

def call_args(h, k, params):
    out = []
    for p in params:
        m = re.match(r'(?:constant|const device|device) spvDescriptorSetBuffer(\d+)& \w+$', p)   # (device: shaders.py, bindless sets)
        if m: out.append('*in.sets->s%d_%s' % (k, m.group(1))); continue
        m = re.match(r'uint (gl_Subgroup(?:Size|InvocationID))$', p)
        if m: out.append('in.' + m.group(1)); continue
        m = re.match(r'((?:const )?device) (\w+)& rt_record$', p)
        if m: out.append('*reinterpret_cast<%s m_%s::%s*>(rec)' % (m.group(1), h, m.group(2))); continue
        raise ValueError('entry parameter not handled: ' + p)
    return out

def generate(mods):
    """mods: [(hash, stage, namespace text, entry params, sets used)], in module index order -> rt.metal"""
    parts = [PRELUDE] + [m[2] for m in mods]
    # every module's argument buffers, 8 sets a module: member s<k>_<set> (the renderer writes the addresses)
    fields = []
    for k, (h, stage, text, params, sets) in enumerate(mods):
        for s in range(8):
            fields.append('    device m_%s::spvDescriptorSetBuffer%d* s%d_%d;' % (h, s, k, s) if s in sets else '    ulong s%d_%d;' % (k, s))
    parts.append('struct RtSets {\n%s\n};\n' % '\n'.join(fields))
    for k, (h, stage, text, params, sets) in enumerate(mods):
        if stage != 'rgen':
            parts.append('static inline void rt_fn_%d(thread RtVals& c, ulong rec, ulong sets) {\n    if (!sets) return;\n    RtHitIn in; rt_copy(in, c);\n    in.payload = (thread void*)&c.payload; in.sets = reinterpret_cast<device const RtSets*>(sets);\n    m_%s::entry(in%s);\n    c.ignored = in.ignored;\n}\n'
                         % (k, h, ''.join(', ' + a for a in call_args(h, k, params))))
    cases = ['    case %d: rt_fn_%d(c, rec, sets); break;' % (k, k) for k, m in enumerate(mods) if m[1] != 'rgen']
    parts.append('__attribute__((noinline)) static void rt_dispatch(int m, thread RtVals& c, ulong rec, ulong sets) {\n    switch (m) {\n%s\n    default: break;\n    }\n}\n' % '\n'.join(cases))
    parts.append(TRACE)
    rg = ['    case %d: if (rt_raygen < 0 || rt_raygen == %d) m_%s::entry(in, RtFnTab()%s); break;' % (k, k, h, ''.join(', ' + a for a in call_args(h, k, params)))
          for k, (h, stage, text, params, sets) in enumerate(mods) if stage == 'rgen']
    parts.append(KERNEL % {'cases': '\n'.join(rg)})
    return '\n'.join(parts)
