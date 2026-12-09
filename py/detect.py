"""Read a Garmin FIT flight recording and detect manoeuvres from 1 Hz GPS + barometric altitude.

Kinds: spiral, wingover, roll, pitch, thermal, circle.
There is no gyro/accelerometer in the file, so everything is inferred from track direction and vario.
"""
import math
import numpy as np
import fitparse
import fitparse.processors

G = 9.81


def _interp(grid, t, v):
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return np.full(len(grid), np.nan)
    return np.interp(grid, t[ok], v[ok])


def _smooth(a, n=3):
    return np.convolve(a, np.ones(n) / n, "same")


class _Lenient(fitparse.processors.FitFileDataProcessor):
    """Some watches write a time of day past midnight (hour >= 24), which makes fitparse stop reading the
    whole file. That field is never used here, so wrap it round instead of failing."""
    def process_type_localtime_into_day(self, field_data):
        if field_data.value is not None:
            field_data.value = field_data.value % 86400
        super().process_type_localtime_into_day(field_data)


def fit_file(src):
    return fitparse.FitFile(src, data_processor=_Lenient())


def load(path):
    """-> dict of 1 Hz arrays for the airborne part of a FIT recording, or None if there is no flight in it.
    path may also be the file's bytes or an open file."""
    import io
    src = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else (path if hasattr(path, "read") else str(path))
    R = []
    for m in fit_file(src).get_messages("record"):
        d = {x.name: x.value for x in m}
        if d.get("position_lat") is None or d.get("timestamp") is None:
            continue
        R.append(d)
    if len(R) < 60:
        return None
    t0 = R[0]["timestamp"]
    tt = np.array([(r["timestamp"] - t0).total_seconds() for r in R])

    def col(key, scale=1.0):
        return np.array([np.nan if r.get(key) is None else r[key] * scale for r in R], float)

    return from_samples(t0, tt, col("position_lat", 180 / 2**31), col("position_long", 180 / 2**31),
                        col("enhanced_altitude"), col("BarometricAltitude"), col("heart_rate"), col("enhanced_speed"))


def from_samples(t0, tt, lat_s, lon_s, alt_s, baro_s=None, hr_s=None, speed_s=None):
    """Any recording as arrays over time (seconds since t0, a naive UTC datetime): latitude, longitude, altitude (m),
    and when there are any, pressure altitude, heart rate and speed (m/s). NaN where a value is missing.
    -> 1 Hz arrays of the airborne part, or None if there is no flight in it."""
    tt = np.asarray(tt, float)
    n = len(tt)
    nan = np.full(n, np.nan)
    baro_s = nan if baro_s is None else np.asarray(baro_s, float)
    hr_s = nan if hr_s is None else np.asarray(hr_s, float)
    speed_s = nan if speed_s is None else np.asarray(speed_s, float)
    if n < 60:
        return None
    keep = np.concatenate([[True], np.diff(tt) > 0])
    tt = tt[keep]
    grid = np.arange(0, int(tt[-1]) + 1, dtype=float)
    lat = _interp(grid, tt, np.asarray(lat_s, float)[keep])
    lon = _interp(grid, tt, np.asarray(lon_s, float)[keep])
    enh = _interp(grid, tt, np.asarray(alt_s, float)[keep])
    baro = baro_s[keep]
    if (~np.isnan(baro)).sum() > 0.8 * len(baro):
        baro = _interp(grid, tt, baro)
        alt = baro + np.nanmedian(enh - baro)  # baro dynamics, Garmin's calibrated level
    else:
        alt = enh
    hr = _interp(grid, tt, hr_s[keep])
    x = (lon - lon[0]) * 111320 * math.cos(math.radians(lat[0]))
    y = (lat - lat[0]) * 110540
    gs = _interp(grid, tt, speed_s[keep])
    gps_v = np.hypot(np.gradient(x), np.gradient(y))
    gs = np.where(np.isnan(gs), gps_v, gs)

    # airborne window: after the last standstill before the highest point, until speed drops for good
    fast = gs > 3.5
    idx = np.where(fast)[0]
    if len(idx) < 30:
        return None
    b = int(idx[-1])
    run20 = np.convolve(fast.astype(int), np.ones(20, int), "valid") == 20
    starts = np.where(run20)[0]
    if len(starts) == 0:
        return None
    top = int(np.nanargmax(alt[: b + 1]))
    still = np.convolve((gs < 2.0).astype(int), np.ones(20, int), "valid") == 20
    before = np.where(still[: max(1, top)])[0]
    lo = int(before[-1]) + 20 if len(before) else 0
    cand = starts[starts >= lo]
    a = int(cand[0]) if len(cand) else int(starts[0])
    if b - a < 45:
        return None
    sl = slice(a, b + 1)
    return dict(
        start_utc=t0, t_off=a, lat0=float(lat[a]), lon0=float(lon[a]), lat1=float(lat[b]), lon1=float(lon[b]),
        x=x[sl] - x[a], y=y[sl] - y[a], z=alt[sl], gs=gs[sl], hr=hr[sl],
    )


def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    return out


def _dir_runs(sign, lo, hi, gap=2):
    """Same-direction turning runs inside [lo, hi]; a gap is bridged unless the other direction appears in it."""
    out = []
    for sg in (1, -1):
        for a, b in _runs(sign[lo:hi + 1] == sg):
            a += lo; b += lo
            if out and out[-1][2] == sg and a - out[-1][1] <= gap + 1 and not (sign[out[-1][1] + 1:a] == -sg).any():
                out[-1][1] = b
            else:
                out.append([a, b, sg])
    out.sort()
    return out


def detect(s):
    """-> list of dict(kind, a, b, ...) with a/b in seconds from takeoff, sorted by time."""
    x, y, z, gs = s["x"], s["y"], s["z"], s["gs"]
    N = len(z)
    hd = np.unwrap(np.arctan2(np.gradient(x), np.gradient(y)))
    tr = np.degrees(np.gradient(hd))
    tr[gs < 2.5] = 0  # GPS direction is noise when nearly parked
    tr3 = _smooth(tr)
    trs = np.convolve(tr, [0.25, 0.5, 0.25], "same")  # light smoothing keeps 4-5 s oscillations
    vz = np.gradient(z)
    vz3 = _smooth(vz)
    sink3 = -vz3
    sink4 = np.array([(z[i] - z[min(i + 4, N - 1)]) / 4 for i in range(N)])
    agl = z - z[-1]  # height above the landing, the only ground reference we have
    used = np.zeros(N, bool)
    moves = []

    def stats(a, b):
        return dict(a=int(a), b=int(b), dur=int(b - a), lost=int(round(z[a] - z[b])),
                    gs_max=int(round(gs[a:b + 1].max() * 3.6)), alt=int(round(z[a])))

    def add_spiral(a, b, peak, turns, sg):
        vh = float(gs[a:b + 1].mean())
        moves.append(dict(kind="spiral", dir="right" if sg > 0 else "left", peak=round(peak, 1),
                          turns=round(float(turns), 1), v_total=int(round(math.hypot(vh, peak) * 3.6)), **stats(a, b)))
        used[a:b + 1] = True

    # --- spirals: sustained high sink while turning one way -------------------------------------------
    sign = np.where(np.abs(trs) > 10, np.sign(trs), 0)
    merged = []
    for a, b in _runs(sink3 > 5):
        if merged and a - merged[-1][1] <= 2:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    for a, b in merged:
        while a > 0 and sink3[a - 1] > 3:
            a -= 1
        while b < N - 1 and sink3[b + 1] > 3:
            b += 1
        if b - a < 4 or used[a:b + 1].any():   # too short, or the same spiral reached again from a second burst of sink
            continue
        peak = float(sink4[a:max(a + 1, b - 3)].max())
        travel = float(np.abs(tr[a:b + 1]).sum())
        if peak >= 9 and travel >= 300 and z[a] - z[b] >= 25:
            # steep: at ~4 s per turn the 1 Hz track direction aliases, so trust the sink and the entry direction
            entry = tr3[max(0, a - 2):a + 4].sum()
            add_spiral(a, b, peak, travel / 360, 1 if entry > 0 else -1)
            continue
        best = None
        for ra, rb, sg in _dir_runs(sign, a, b):
            net = abs(tr[ra:rb + 1].sum())
            if best is None or net > best[0]:
                best = (net, ra, rb, sg)
        if best and best[0] >= 250:
            net, ra, rb, sg = best
            pk = float(sink4[ra:max(ra + 1, rb - 3)].max()) if rb - ra >= 4 else float(sink3[ra:rb + 1].max())
            if pk >= 5.5 and z[ra] - z[rb] >= 20:
                add_spiral(ra, rb, pk, net / 360, sg)

    # --- left-right-left sets: wingovers (big swings) or rolling (small swings) ---------------------------
    sign_free = sign.copy()
    sign_free[used] = 0
    mr = _dir_runs(sign_free, 0, N - 1, gap=1)
    for r in mr:
        r.append(float(abs(tr[r[0]:r[1] + 1].sum())))  # heading change of the run, degrees
    groups, cur = [], []
    for r in mr:
        ok = 15 <= r[3] <= 320 and r[1] - r[0] <= 9
        if ok and cur and r[2] != cur[-1][2] and r[0] - cur[-1][1] <= 3:
            cur.append(r)
        else:
            if len(cur) >= 3:
                groups.append(cur)
            cur = [r] if ok else []
    if len(cur) >= 3:
        groups.append(cur)
    for g in groups:
        a, b = g[0][0], g[-1][1]
        if agl[a] < 120:  # S-turns on the landing approach
            continue
        swing = float(np.median([r[3] for r in g]))
        period = 2 * (g[-1][0] - g[0][0]) / (len(g) - 1)
        base = dict(swings=len(g), swing_deg=int(round(swing)), swing_max=int(round(max(r[3] for r in g))),
                    period=round(period, 1), vz_min=round(float(vz[a:b + 1].min()), 1),
                    vz_max=round(float(vz[a:b + 1].max()), 1), **stats(a, b))
        # Both are left-right swings. A wingover also trades speed for height on every swing, so the vario
        # pumps hard (strong sink at the bottom, near zero or climbing at the top). Swings without that energy
        # are rolling, however far the heading moves.
        energy = base["vz_max"] - base["vz_min"]
        if swing >= 70 and period <= 11 and energy >= 5:
            moves.append(dict(kind="wingover", **base))
        elif (swing >= 70 and period <= 11) or (15 <= swing < 70 and len(g) >= 4 and period <= 8):
            moves.append(dict(kind="roll", **base))
        else:
            continue
        used[a:b + 1] = True

    # --- circling: a full turn or more one way, without spiral sink ----------------------------------------
    sign2 = np.where(np.abs(tr3) > 6, np.sign(tr3), 0)
    sign2[used] = 0
    for a, b, sg in _dir_runs(sign2, 0, N - 1, gap=3):
        net = abs(tr[a:b + 1].sum())
        if net < 340 or agl[a] < 60 or net / max(1, b - a) < 10:
            continue
        moves.append(dict(kind="circle", dir="right" if sg > 0 else "left", turns=round(float(net / 360), 1),
                          climb=round(float((z[b] - z[a]) / max(1, b - a)), 1), **stats(a, b)))
        used[a:b + 1] = True

    # --- thermals: circling that clearly climbs; passes close together (re-centring, changing direction) merge ----
    circles = sorted((m for m in moves if m["kind"] == "circle"), key=lambda m: m["a"])
    climbs = [m for m in circles if z[m["b"]] - z[m["a"]] >= 20 and m["climb"] >= 0.3]
    groups = []
    for m in climbs:
        if groups and m["a"] - groups[-1][-1]["b"] <= 20:
            groups[-1].append(m)
        else:
            groups.append([m])
    for g in groups:
        a, b = g[0]["a"], g[-1]["b"]
        w = min(10, b - a)
        best = max(max((z[i + w] - z[i]) / w for i in range(a, b - w + 1)), (z[b] - z[a]) / max(1, b - a))
        dirs = {m["dir"] for m in g}
        for m in g:
            moves.remove(m)
        moves.append(dict(kind="thermal", dir=dirs.pop() if len(dirs) == 1 else "both",
                          turns=round(sum(m["turns"] for m in g), 1), gain=int(round(z[b] - z[a])),
                          climb=round(float((z[b] - z[a]) / max(1, b - a)), 1), best=round(float(best), 1), **stats(a, b)))
        used[a:b + 1] = True

    # --- pitching: regular vario swings while flying straight ---------------------------------------------
    ext = [i for i in range(1, N - 1) if not used[i] and (
        (vz[i] > vz[i - 1] and vz[i] >= vz[i + 1]) or (vz[i] < vz[i - 1] and vz[i] <= vz[i + 1]))]
    chain = []

    def flush():
        if len(chain) >= 4:
            a, b = chain[0], chain[-1]
            if agl[a] >= 120 and np.abs(tr3[a:b + 1]).mean() < 8 and abs(tr[a:b + 1].sum()) < 60:
                amp = float(np.median(np.abs(np.diff(vz[chain]))))
                moves.append(dict(kind="pitch", swings=len(chain) - 1, amp=round(amp, 1),
                                  period=round(2 * (b - a) / (len(chain) - 1), 1),
                                  vz_min=round(float(vz[a:b + 1].min()), 1), vz_max=round(float(vz[a:b + 1].max()), 1),
                                  **stats(a, b)))
                used[a:b + 1] = True

    for i in ext:
        if chain and 2 <= i - chain[-1] <= 4 and abs(vz[i] - vz[chain[-1]]) >= 3:
            chain.append(i)
        else:
            flush()
            chain = [i]
    flush()

    moves.extend(exercises(tr, trs, tr3, z, agl, stats, moves))
    moves.sort(key=lambda m: m["a"])
    return moves


VERSION = 7   # raise when detect() or the summary changes, so stored flights are analysed again (v1.js DETECT_VERSION)
# 3: the summary carries the track's shape (path); 4: and where each move is on it (segs), for the logbook list;
# 5: every second inside the moves, so the list can zoom in on them; 6: with heights;
# 7: instead of the shape, the finished picture (pic), chosen once here so the list only draws it
EXERCISE = ("turns", "eight")


def exercises(tr, trs, tr3, z, agl, stats, found):
    """The turn exercises of the SHV exam, shown only in student mode:
    turns: two full turns one way, from straight flight back to the same heading;
    eight: a full turn one way, straight into a full turn the other way, back to the same heading.
    They are found next to the other moves (a student's 360s are also circles or a spiral); other moves they overlap
    get sh=True, so student mode can hide them. Their time is only measured here, never judged."""
    N = len(z)
    sign = np.where(np.abs(trs) > 8, np.sign(trs), 0)
    runs = []
    for a, b, sg in _dir_runs(sign, 0, N - 1, gap=2):
        runs.append([a, b, sg, float(tr[a:b + 1].sum())])

    def straight(i, j):                        # flying straight over seconds i..j
        i, j = max(0, i), min(N - 1, j)
        return j - i >= 2 and float(np.abs(tr3[i:j + 1]).mean()) < 7

    def ex(kind, a, b, turned, off, sg):
        # high enough; sinking like a turn does (circling that holds height is working lift); a real turn rate; back near the heading
        if agl[a] < 60 or (z[a] - z[b]) / max(1, b - a) < 1.3 or turned / max(1, b - a) < 12 or off > 90:
            return None
        return dict(kind=kind, dir="right" if sg > 0 else "left", off=int(round(off)), **stats(a, b))

    out = []
    for i, (a, b, sg, net) in enumerate(runs):
        if 630 <= abs(net) <= 810 and straight(a - 4, a - 1) and straight(b + 1, b + 4):
            m = ex("turns", a, b, abs(net), abs(abs(net) - 720), sg)
            if m:
                out.append(m)
        if i + 1 < len(runs):
            a2, b2, sg2, net2 = runs[i + 1]
            if sg2 == -sg and a2 - b <= 3 and 270 <= abs(net) <= 450 and 270 <= abs(net2) <= 450 \
                    and straight(a - 4, a - 1) and straight(b2 + 1, b2 + 4):
                m = ex("eight", a, b2, abs(net) + abs(net2), abs(net + net2), sg)
                if m:
                    out.append(m)
    for m in found:
        if any(m["a"] <= e["b"] and e["a"] <= m["b"] for e in out):
            m["sh"] = True
    return out
