#!/usr/bin/env python3
"""The report of a recording made with RT_RN_TRACE (src/render/rn_trace.m).

trace.py DIRECTORY [--from S] [--to S] [--window S] [--top N]

Times are seconds since the first present recorded. The whole recording is cut into windows; for each, the real frame
time (from the stretches where nothing was timed), then what the GPU spent it on.

A pass's "own" time divides every instant among the encoders running then, so the column adds up to the time the GPU
had timed work; "span" is from its start to its end, overlaps counted twice.
"""
import argparse
import bisect
import collections
import os

KINDS = {1: "render", 2: "compute", 3: "copy", 4: "structures"}


def load(path):
    frames, buffers, encoders = [], [], []
    for line in open(path, errors="replace"):
        p = line.split()
        try:
            if p[0] == "F":
                frames.append((float(p[2]), int(p[1]), int(p[3])))
            elif p[0] == "C":
                buffers.append((float(p[4]), float(p[5]), float(p[3]), float(p[2]), int(p[6]), int(p[1]), p[7]))
            elif p[0] == "E":
                names = [(n.rsplit("*", 1)[0], int(n.rsplit("*", 1)[1])) for n in p[11:]]
                encoders.append(dict(serial=int(p[1]), order=int(p[2]), kind=int(p[3]), mode=int(p[4]), start=float(p[5]),
                                     vertex=float(p[6]), end=float(p[7]), barriers=int(p[8]), size=(int(p[9]), int(p[10])), names=names))
        except (IndexError, ValueError):
            pass  # the last line of a run that was cut off
    time_structures(buffers, encoders)
    return frames, sorted(buffers), encoders


def time_structures(buffers, encoders):
    """Metal's timestamps don't wait for acceleration structure builds: an encoder of them starts and ends at one
    instant. Their time is the stretch up to what comes next in the command buffer, or to its end."""
    ends = {b[5]: b[1] for b in buffers}
    groups = collections.defaultdict(list)
    for e in encoders:
        groups[e["serial"]].append(e)
    for serial, group in groups.items():
        group.sort(key=lambda e: e["order"])
        for i, e in enumerate(group):
            if e["kind"] != 4 or e["end"] > e["start"]:
                continue
            after = [n["start"] for n in group[i + 1:] if n["start"] >= e["start"]]
            e["end"] = after[0] if after else max(e["start"], ends.get(serial, e["start"]))


def union(spans):
    total, end = 0.0, 0.0
    for a, b in sorted(spans):
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def label(e, tags):
    if e["names"]:
        n = max(e["names"], key=lambda x: x[1])[0]
        more = len(e["names"]) - 1
        size = " %dx%d" % e["size"] if e["size"][0] else ""
        return KINDS[e["kind"]] + size + " " + n + (" +%d" % more if more else "")
    return KINDS.get(e["kind"], "?") + " (no shader: %s)" % {1: "present copy", 2: "present", 4: "zero fill", 5: "engine upload", 6: "image clear"}.get(tags.get(e["serial"]), "ours")


def own_times(encoders):
    """each instant is divided among the encoders running then"""
    events = []
    for i, e in enumerate(encoders):
        events += [(e["start"], 1, i), (e["end"], 0, i)]
    own, running, last = [0.0] * len(encoders), set(), 0.0
    for t, begins, i in sorted(events):
        if running:
            share = (t - last) / len(running)
            for k in running:
                own[k] += share
        (running.add if begins else running.discard)(i)
        last = t
    return own


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--from", dest="start", type=float, default=0)
    ap.add_argument("--to", type=float, default=1e9)
    ap.add_argument("--window", type=float, default=27)
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    frames, buffers, encoders = load(os.path.join(a.directory, "trace.txt"))
    if len(frames) < 2:
        raise SystemExit("no frames recorded")
    zero = frames[0][0]
    tags = {b[5]: b[4] for b in buffers}
    starts = [b[0] for b in buffers]
    lost = sum(1 for e in encoders if e["start"] and not e["end"])
    print("%d frames over %.0f s, %d command buffers, %d timed encoders (%d without an end)" % (len(frames), frames[-1][0] - zero, len(buffers), len(encoders), lost))
    timed = sorted((e for e in encoders if e["start"] and e["end"] > e["start"]), key=lambda e: e["start"])
    tstarts = [e["start"] for e in timed]
    t = max(a.start, 0)
    while t < min(a.to, frames[-1][0] - zero):
        lo, hi = zero + t, zero + min(t + a.window, a.to)
        inside = [f for f in frames if lo <= f[0] < hi]
        if len(inside) < 3:
            t += a.window
            continue
        print("\n==== %.0f - %.0f s, frames %d - %d" % (t, hi - zero, inside[0][1], inside[-1][1]))
        count = [0, 0, 0]
        for mode, what in enumerate(("untouched", "passes timed", "split by shader")):
            gaps = [y[0] - x[0] for x, y in zip(inside, inside[1:]) if x[2] == y[2] == mode]
            if not gaps:
                continue
            count[mode] = len(gaps)
            # the spans of this mode, and what the GPU did in them
            spans, begin = [], None
            for x, y in zip(inside, inside[1:]):
                if x[2] == y[2] == mode:
                    begin = x[0] if begin is None else begin
                    last = y[0]
                elif begin is not None:
                    spans.append((begin, last))
                    begin = None
            if begin is not None:
                spans.append((begin, last))
            busy = sum(union([(b[0], b[1]) for b in buffers[bisect.bisect_left(starts, s):bisect.bisect_left(starts, f)]]) for s, f in spans)
            gaps.sort()
            print("  %-16s %6.2f ms a frame (median %.2f, worst 1%% %.2f); GPU busy %.2f ms" % (
                what, 1e3 * sum(gaps) / len(gaps), 1e3 * gaps[len(gaps) // 2], 1e3 * gaps[int(len(gaps) * .99)], 1e3 * busy / len(gaps)))
        chosen = timed[bisect.bisect_left(tstarts, lo):bisect.bisect_left(tstarts, hi)]
        for mode, what in ((1, "passes"), (2, "shaders")):
            es = [e for e in chosen if e["mode"] == mode]
            if not es or not count[mode]:
                continue
            n = count[mode]
            rows = collections.defaultdict(lambda: [0.0, 0.0, 0, 0, 0.0])
            for e, own in zip(es, own_times(es)):
                r = rows[label(e, tags)]
                r[0] += own
                r[1] += e["end"] - e["start"]
                r[2] += 1
                r[3] += e["barriers"]
                r[4] += max(e["vertex"] - e["start"], 0) if e["vertex"] else 0
            print("  -- %s, ms a frame: %.2f in all" % (what, 1e3 * sum(r[0] for r in rows.values()) / n))
            print("       own    span  vertex  count  barriers")
            for name, r in sorted(rows.items(), key=lambda x: -x[1][0])[:a.top]:
                print("    %6.2f  %6.2f  %6.2f  %5.1f  %8.1f  %s" % (1e3 * r[0] / n, 1e3 * r[1] / n, 1e3 * r[4] / n, r[2] / n, r[3] / n, name[:110]))
        t += a.window


if __name__ == "__main__":
    main()
