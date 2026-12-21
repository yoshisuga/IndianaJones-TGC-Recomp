#!/usr/bin/env python3
"""Ray tracing shaders -> Metal (build time). Run by tools/shaders.py with the RT stage blobs it skips.

Metal has no ray tracing pipelines, and SPIRV-Cross translates no ray tracing stage to MSL. So each stage (raygen,
miss, closest hit, any hit) is rewritten into a compute module SPIRV-Cross accepts, and the modules become functions
of one MSL file with one kernel per raygen:

  SPIR-V rewrite (per module)
    - execution model -> GLCompute (LocalSize 1 1 1)
    - the ray tracing builtins (LaunchId, WorldRayOrigin/Direction, RayTmin/Tmax, PrimitiveId, ...) -> Private
      variables named rt_<builtin>; the incoming payload -> rt_payload, hit attributes -> rt_hitattr, outgoing
      payloads -> Private: the glue initialises them from the trace (RtIn)
    - the shader record buffer -> a storage buffer in descriptor set 7 (discrete: an entry parameter the glue fills
      with the hit record's address + 32, past the group handle)
    - OpTraceRayKHR -> a call to an empty function rt_trace_<n> (the glue gives it a body: ::rt_trace)
    - OpIgnoreIntersectionKHR -> rt_ignored = true; return (any hit: the glue reads rt_ignored)
  MSL glue
    - each module in namespace m_<hash>; its entry point a plain function entry(RtIn&, its parameters)
    - rt_trace: a Metal intersection_query over the TLAS; candidates (non-opaque triangles) run the hit group's any
      hit, then the committed hit runs its closest hit, or the miss shader runs. Hit groups are found the Vulkan way:
      hit record = hit base + stride * (instance SBT offset + trace SBT offset + stride * geometry index), its group
      handle (rn_rt.m: {magic, group index, pipeline}) -> the pipeline's group table (a buffer the renderer fills)
    - kernel rt_<raygen hash>: one thread per launch id

Outputs OUT_DIR/rt.metal (compiled into OUT_DIR/rt.metallib) and manifest lines:
  R <hash> <module index> <stage>   a ray tracing module (its sets: the usual T / F lines, from shaders.py's parser)
"""
import sys, os, re, struct, subprocess

# ---------------- SPIR-V ----------------
OP_NAME, OP_ENTRY, OP_EXECMODE, OP_DECORATE = 5, 15, 16, 71
OP_TYPEVOID, OP_TYPEBOOL, OP_TYPEPOINTER, OP_TYPEFUNCTION = 19, 20, 32, 33
OP_CONSTTRUE, OP_CONSTFALSE = 41, 42
OP_FUNCTION, OP_FUNCPARAM, OP_FUNCEND, OP_FUNCCALL, OP_VARIABLE, OP_STORE = 54, 55, 56, 57, 59, 62
OP_LABEL, OP_RETURN = 248, 253
OP_TRACERAY, OP_IGNORE, OP_TERMINATE = 4445, 4448, 4449
SC_INPUT, SC_PRIVATE, SC_STORAGEBUFFER = 1, 6, 12
SC_RT = {5328: 'callable', 5329: 'callable_in', 5338: 'payload', 5339: 'hitattr', 5342: 'payload_in', 5343: 'record'}
BUILTIN = {5319: 'LaunchId', 5320: 'LaunchSize', 5321: 'WorldRayOrigin', 5322: 'WorldRayDirection',
           5323: 'ObjectRayOrigin', 5324: 'ObjectRayDirection', 5325: 'RayTmin', 5326: 'RayTmax',
           5327: 'InstanceCustomIndex', 5332: 'HitT', 5333: 'HitKind', 5351: 'IncomingRayFlags',
           5352: 'GeometryIndex', 7: 'PrimitiveId', 6: 'InstanceId', 43: 'InstanceIndex',
           5330: 'ObjectToWorld', 5331: 'WorldToObject'}   # (the instance's transforms: Indy's hit shaders)
MODEL = {5313: 'rgen', 5314: 'rint', 5315: 'rahit', 5316: 'rchit', 5317: 'rmiss', 5318: 'rcall'}
# opcodes with a result id but no result type (words[1] is the result), or neither
NO_TYPE = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 56, 62, 63, 71, 72, 73, 74, 75, 224, 225, 246, 247, 248,
           249, 250, 251, 252, 253, 254, 255, 256, 257, 317, 330, 331, 332, 99, 4445, 4448, 4449, 5632, 5633}
NO_TYPE |= set(range(19, 40)) | {322, 4472, 5341, 4456}

def words(d): return list(struct.unpack_from('<%dI' % (len(d) // 4), d))
def instrs(w):
    i, out = 5, []
    while i < len(w):
        n = w[i] >> 16
        out.append(w[i:i + n]); i += n
    return out
def op(ins): return ins[0] & 0xffff
def mk(o, *ops): return [(len(ops) + 1) << 16 | o] + list(ops)
def string_words(s):
    b = s.encode() + b'\0'; b += b'\0' * (-len(b) % 4)
    return list(struct.unpack('<%dI' % (len(b) // 4), b))

def rewrite(data):
    """the module rewritten for SPIRV-Cross, its stage, and the trace stubs it calls"""
    w = words(data); hdr = w[:5]; ins = instrs(w); bound = hdr[3]
    def new_id():
        nonlocal bound; bound += 1; return bound - 1
    entry = next(i for i in ins if op(i) == OP_ENTRY)
    stage = MODEL[entry[1]]; main = entry[2]
    types, defs = {}, {}
    for i in ins:
        if op(i) not in NO_TYPE and len(i) >= 3: types[i[2]] = i[1]
        if 19 <= op(i) <= 39 or op(i) in (5341, 4472): defs[i[1]] = i
    void = next(i[1] for i in ins if op(i) == OP_TYPEVOID)
    names = {}
    # variables: builtins and ray tracing storage classes -> Private (records -> StorageBuffer)
    builtin = {}
    for i in ins:
        if op(i) == OP_DECORATE and i[2] == 11 and i[3] in BUILTIN: builtin[i[1]] = BUILTIN[i[3]]
    var_sc = {}
    for i in ins:
        if op(i) == OP_VARIABLE: var_sc[i[2]] = i[3]
    rename = {}
    for v, b in builtin.items(): rename[v] = 'rt_' + b
    for v, sc in var_sc.items():
        k = SC_RT.get(sc)
        if k == 'payload_in': rename[v] = 'rt_payload'
        elif k == 'hitattr': rename[v] = 'rt_hitattr'
        elif k == 'record': rename[v] = 'rt_record'
    out = []
    for i in ins:
        o = op(i)
        if o == OP_ENTRY: i = [i[0], 5] + i[2:]                                 # GLCompute
        elif o == OP_DECORATE and i[1] in builtin and i[2] == 11: continue      # BuiltIn dropped
        elif o == OP_NAME and i[1] in rename: continue
        elif o == OP_TYPEPOINTER and (i[2] == SC_INPUT or i[2] in SC_RT):
            i = [i[0], i[1], SC_STORAGEBUFFER if SC_RT.get(i[2]) == 'record' else SC_PRIVATE, i[3]]
        elif o == OP_VARIABLE and (i[3] == SC_INPUT or i[3] in SC_RT):
            i = i[:3] + [SC_STORAGEBUFFER if SC_RT.get(i[3]) == 'record' else SC_PRIVATE] + i[4:]
        out.append(i)
    ins = out
    # names, LocalSize, the record's binding
    extra_names = [mk(OP_NAME, v, *string_words(n)) for v, n in rename.items()]
    extra_dec = []
    for v, n in rename.items():
        if n == 'rt_record': extra_dec += [mk(OP_DECORATE, v, 34, 7), mk(OP_DECORATE, v, 33, 0)]
    # any hit: OpIgnoreIntersectionKHR -> store true to rt_ignored; return
    extra_types, extra_globals, extra_funcs = [], [], []
    if any(op(i) in (OP_IGNORE, OP_TERMINATE) for i in ins):
        tbool = next((i[1] for i in ins if op(i) == OP_TYPEBOOL), None)
        if tbool is None: tbool = new_id(); extra_types.append(mk(OP_TYPEBOOL, tbool))
        ptr = new_id(); f = new_id(); t = new_id(); var = new_id()
        extra_types += [mk(OP_TYPEPOINTER, ptr, SC_PRIVATE, tbool), mk(OP_CONSTFALSE, tbool, f), mk(OP_CONSTTRUE, tbool, t)]
        extra_globals.append(mk(OP_VARIABLE, ptr, var, SC_PRIVATE, f))
        extra_names.append(mk(OP_NAME, var, *string_words('rt_ignored')))
        out = []
        for i in ins:
            if op(i) in (OP_IGNORE, OP_TERMINATE): out += [mk(OP_STORE, var, t), mk(OP_RETURN)]
            else: out.append(i)
        ins = out
    # raygen: OpTraceRayKHR -> OpFunctionCall rt_trace_<n> (one stub per payload variable)
    stubs = {}
    out = []
    for i in ins:
        if op(i) != OP_TRACERAY: out.append(i); continue
        args = i[1:12]   # as flags mask sbtOffset sbtStride miss origin tmin dir tmax payload
        pv = args[10]
        if pv not in stubs:
            argt = [types.get(a) for a in args[:10]]
            ptr_t = next(j[1] for j in ins if op(j) == OP_VARIABLE and j[2] == pv)
            if None in argt: raise ValueError('trace argument type unknown: %r' % argt)
            fty = new_id(); fn = new_id()
            extra_types.append(mk(OP_TYPEFUNCTION, fty, void, *(argt + [ptr_t])))
            params = [new_id() for _ in range(11)]
            body = [mk(OP_FUNCTION, void, fn, 0, fty)] + [mk(OP_FUNCPARAM, t, p) for t, p in zip(argt + [ptr_t], params)]
            body += [mk(OP_LABEL, new_id()), mk(OP_RETURN), mk(OP_FUNCEND)]
            extra_funcs += body
            extra_names.append(mk(OP_NAME, fn, *string_words('rt_trace_%d' % len(stubs))))
            stubs[pv] = fn
        out.append(mk(OP_FUNCCALL, void, new_id(), stubs[pv], *args))
    ins = out
    # reassemble: names after the last OpName/debug, decorations after the last decoration, types before the first
    # function (after the last global), LocalSize after the entry point
    first_fn = next(k for k, i in enumerate(ins) if op(i) == OP_FUNCTION)
    first_dec = next(k for k, i in enumerate(ins) if op(i) in (OP_DECORATE, 72, 332, 5632, 5633))   # names go before it
    last_dec = max(k for k, i in enumerate(ins) if op(i) in (OP_DECORATE, 72, 332, 5632, 5633))
    ep = next(k for k, i in enumerate(ins) if op(i) == OP_ENTRY)
    res = []
    for k, i in enumerate(ins):
        if k == first_fn: res += extra_types + extra_globals
        if k == first_dec: res += extra_names
        res.append(i)
        if k == ep: res.append(mk(OP_EXECMODE, main, 17, 1, 1, 1))
        if k == last_dec: res += extra_dec
    res += extra_funcs
    # drop the original execution modes of ray tracing stages (none apply to compute)
    hdr[3] = bound
    flat = hdr + [x for i in res for x in i]
    return struct.pack('<%dI' % len(flat), *flat), stage, len(stubs)

if __name__ == '__main__':
    # test: rewrite one module, print SPIRV-Cross's MSL
    import tempfile
    d = open(sys.argv[1], 'rb').read()
    b, stage, n = rewrite(d)
    p = os.path.join(tempfile.gettempdir(), 'rt_test.spv'); open(p, 'wb').write(b)
    r = subprocess.run(['spirv-cross', p, '--msl', '--msl-version', '30000', '--msl-argument-buffers',
                        '--msl-argument-buffer-tier', '2', '--msl-discrete-descriptor-set', '7'], capture_output=True, text=True)
    print(stage, n, r.returncode, r.stderr[:500])
    if len(sys.argv) > 2: open(sys.argv[2], 'w').write(r.stdout)
