"""One recording -> what the app shows: a summary for the logbook list and the replay data.
Runs on a server (build scripts) and in the browser (Pyodide), so it never touches the network or the disk itself:
terrain tiles are handed in through terrain.add_tile() first (see terrain.tiles_needed)."""
import datetime as dt
import numpy as np
import detect
import terrain
import tracks

# the best of every kind of move in one flight, for the records: (field it is ranked by)
RANK = dict(spiral="peak", wingover="swings", roll="swings", pitch="amp", thermal="gain", circle="turns")


def read(kind, data, extra=None):
    """kind: 'fit', 'igc', 'gpx' or 'strava'. data: the file's bytes (for strava: {activity, streams}). -> samples or None."""
    if kind == "fit":
        return detect.load(bytes(data))
    if kind == "igc":
        return tracks.igc(bytes(data))
    if kind == "gpx":
        return tracks.gpx(bytes(data))
    if kind == "strava":
        return tracks.strava(data["activity"], data["streams"])
    raise ValueError("unknown kind " + kind)


def is_flight(s):
    return s is not None and s["z"][0] - s["z"][-1] > 50      # not a ride up the mountain


W8 = {"circle": .25, "pitch": .5}      # in the logbook picture plain circling and pitching count for less than tricks


def _picture(s, moves, N):
    """The small still of a flight for the logbook list, worked out once here so the list only has to draw it.
    The track is seen in 3D from whichever of nine camera angles (eight sides and straight down) tangles it least,
    framed on one move or on two moves flown one after the other; two tricks in one picture score higher, places where
    the track crosses or overlaps itself lower. -> dict(p=[[x, y], ...] in tenths of a pixel of a 76 x 50 picture,
    s=[[first, last, kind(, 1 if only shown outside student mode)], ...] as indices into p)."""
    W, H, M = 76, 50, 3
    x, y, z = np.asarray(s["x"], float), np.asarray(s["y"], float), np.asarray(s["z"], float) - float(s["z"][0])
    segs = sorted((int(m["a"]), int(min(m["b"], N - 1)), m["kind"], bool(m.get("sh"))) for m in moves)
    main = [g for g in segs if not g[3]]
    cands = [[g] for g in main] + [[g, h] for g, h in zip(main, main[1:]) if h[0] - g[1] < 45]
    views = [(i * np.pi / 4, .45) for i in range(8)] + [(0.0, np.pi / 2)]

    def proj(v, lo, hi):
        c, sn, ce, se = np.cos(v[0]), np.sin(v[0]), np.cos(v[1]), np.sin(v[1])
        xs, ys, zs = x[lo:hi + 1], y[lo:hi + 1], z[lo:hi + 1]
        return xs * c - ys * sn, -(zs * ce + (xs * sn + ys * c) * se)

    def frame(X, Y, a, b):
        x0, x1, y0, y1 = X[a:b + 1].min(), X[a:b + 1].max(), Y[a:b + 1].min(), Y[a:b + 1].max()
        w, h = max(x1 - x0, 60) * 1.08, max(y1 - y0, 40) * 1.08
        return (x0 + x1) / 2, (y0 + y1) / 2, min((W - 2 * M) / w, (H - 2 * M) / h)

    best = None
    for c in cands:
        i0, i1 = c[0][0], c[-1][1]
        tricks = sum(1 for g in c if g[2] not in W8)
        value = sum((g[1] - g[0]) * W8.get(g[2], 1) for g in c) * (1.8 if tricks >= 2 else 1)
        lo, hi = max(0, i0 - 25), min(N - 1, i1 + 25)
        for v in views:
            X, Y = proj(v, lo, hi)
            cx, cy, k = frame(X, Y, i0 - lo, i1 - lo)
            px, py = W / 2 + (X - cx) * k, H / 2 + (Y - cy) * k
            # clutter: walk the track through the picture in 2-pixel steps; a step that lands where an earlier,
            # not neighbouring, part of the track already was is an overlap
            arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))))
            at = np.arange(0, arc[-1], 2.0)
            qx, qy = np.interp(at, arc, px), np.interp(at, arc, py)
            t = np.nonzero((qx >= 0) & (qx < W) & (qy >= 0) & (qy < H))[0]
            steps = len(t)
            if steps > 1:
                cell = (qx[t] // 2).astype(int) * 64 + (qy[t] // 2).astype(int)
                o = np.lexsort((t, cell))                    # by cell, then in flying order
                same = cell[o][1:] == cell[o][:-1]
                hits = int(np.sum(same & (np.diff(t[o]) > 4)))
            else:
                hits = 0
            clutter = hits / steps if steps else 0
            score = value * (1 - clutter) ** 2
            if best is None or score > best[0]:
                best = (score, v, i0, i1)
    if best:
        _, v, i0, i1 = best
        lo, hi = max(0, i0 - 60), min(N - 1, i1 + 60)          # some track before and after, running out of the picture
        X, Y = proj(v, lo, hi)
        cx, cy, k = frame(X, Y, i0 - lo, i1 - lo)
    else:                                                    # no moves: the whole flight from above
        lo, hi, v = 0, N - 1, views[-1]
        X, Y = proj(v, lo, hi)
        x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
        cx, cy, k = (x0 + x1) / 2, (y0 + y1) / 2, min((W - 2 * M) / max(1, x1 - x0), (H - 2 * M) / max(1, y1 - y0))
    px, py = W / 2 + (X - cx) * k, H / 2 + (Y - cy) * k
    # at most ~160 points: thin the stretch evenly, keeping where each move starts and ends
    keep = set(range(0, len(px), max(1, -(-len(px) // 160)))) | {len(px) - 1}
    for a, b, *_ in segs:
        if b >= lo and a <= hi:
            keep.update((max(a, lo) - lo, min(b, hi) - lo))
    keep = sorted(keep)
    import bisect
    pts = [[int(round(px[i] * 10)), int(round(py[i] * 10))] for i in keep]
    out = []
    for a, b, kind, sh in segs:
        if b < lo or a > hi:
            continue
        g = [bisect.bisect_left(keep, max(a, lo) - lo), bisect.bisect_left(keep, min(b, hi) - lo), kind]
        if sh:
            g.append(1)
        out.append(g)
    return dict(p=pts, s=out)


def summarize(s, utc_offset_h, fid):
    """-> (summary, replay). utc_offset_h: hours to add to UTC for the local take-off time."""
    moves = detect.detect(s)
    z, gs = s["z"], s["gs"]
    N = len(z)
    t_utc = s["start_utc"] + dt.timedelta(seconds=s["t_off"])
    takeoff = t_utc + dt.timedelta(hours=utc_offset_h)
    i4 = max(range(N - 4), key=lambda i: z[i] - z[i + 4])
    sink4 = (z[i4] - z[i4 + 4]) / 4
    counts, scounts, best, ex = {}, {}, {}, []
    for m in moves:
        k = m["kind"]
        if not m.get("sh"):
            scounts[k] = scounts.get(k, 0) + 1                 # student mode: exam exercises instead of what they overlap
        if k in detect.EXERCISE:
            ex.append(dict(k=k, a=m["a"], dur=m["dur"], off=m["off"], dir=m["dir"], lost=m["lost"]))
            continue
        counts[k] = counts.get(k, 0) + 1
        if k not in best or m[RANK[k]] > best[k]["v"]:
            best[k] = dict(v=m[RANK[k]], a=m["a"])
        if k == "spiral" and m["dur"] > best.get("spiral_long", {}).get("v", 0):
            best["spiral_long"] = dict(v=m["dur"], lost=m["lost"], a=m["a"])
    best["sink"] = dict(v=round(float(sink4), 1), a=int(i4))
    dist = float(np.hypot(np.diff(s["x"]), np.diff(s["y"])).sum())
    dz = np.diff(np.convolve(np.pad(z, 2, mode="edge"), np.ones(5) / 5, "valid"))
    hr = s["hr"]
    has_hr = bool(np.isfinite(hr).sum() > 0.5 * N)
    summary = dict(date=takeoff.strftime("%Y-%m-%d"), time=takeoff.strftime("%H:%M"), dur=N - 1,
        launch=int(round(float(z[0]))), land=int(round(float(z[-1]))), max_alt=int(round(float(z.max()))),
        drop=int(round(float(z[0] - z[-1]))), dist=int(round(dist)),
        gain=int(round(float(dz[dz > 0].sum()))), loss=int(round(float(-dz[dz < 0].sum()))),
        max_sink=round(float(sink4), 1), top_speed=int(round(float(np.nanmax(gs)) * 3.6)), moves=counts,
        prof=[int(round(float(z[int(i)]))) for i in np.linspace(0, N - 1, 40)],
        pic=_picture(s, moves, N),
        hr_max=int(np.nanmax(hr)) if has_hr else None, hr_avg=int(round(float(np.nanmean(hr)))) if has_hr else None,
        t0=int(t_utc.replace(tzinfo=dt.timezone.utc).timestamp() * 1000),
        lat0=round(s["lat0"], 5), lon0=round(s["lon0"], 5), lat1=round(s["lat1"], 5), lon1=round(s["lon1"], 5), best=best,
        smoves=scounts, ex=ex, dv=detect.VERSION)
    replay = dict(id=fid, x=[int(round(v)) for v in s["x"]], y=[int(round(v)) for v in s["y"]],
                  z=[round(float(v), 1) for v in z], gs=[int(round(float(v) * 3.6)) for v in gs], moves=moves)
    if has_hr:
        replay["hr"] = [int(round(float(v))) if np.isfinite(v) else None for v in hr]
    try:
        tr = terrain.packed(s)
        replay["terrain"] = {k: tr[k] for k in ("x0", "y0", "cell", "n", "h", "lo", "hi")}
        replay["g"] = tr["g"]
        replay["agl0"] = int(round(float(z[0]) - terrain.unpack(tr["g"])[0]))
    except Exception:
        pass                                                   # no terrain: the replay works without it
    return summary, replay
