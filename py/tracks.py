"""Recordings other than Garmin FIT files, turned into the same 1 Hz flight arrays as detect.load():

    igc(bytes)                    the standard format of paragliding varios and flight apps (XCTrack, Skytraxx, Flymaster…)
    gpx(bytes)                    GPS exchange format, what most apps and watches can export (Strava, Suunto, Coros, phones…)
    strava(activity, streams)     an activity fetched from Strava's API with its streams (time, latlng, altitude, …)

Both return None when there is no flight in the recording."""
import datetime as dt
import xml.etree.ElementTree as ET
import numpy as np
import detect


def igc(data):
    text = data.decode("latin-1") if isinstance(data, (bytes, bytearray)) else data
    day, t, lat, lon, gps, baro = None, [], [], [], [], []
    last, add = None, 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("HFDTE"):                       # HFDTE010725 or HFDTEDATE:010725,01
            digits = "".join(c for c in line[5:] if c.isdigit())[:6]
            if len(digits) == 6:
                d, m, y = int(digits[:2]), int(digits[2:4]), int(digits[4:6])
                day = dt.datetime(2000 + y if y < 80 else 1900 + y, m, d)
        elif line.startswith("B") and len(line) >= 35:
            try:
                sec = int(line[1:3]) * 3600 + int(line[3:5]) * 60 + int(line[5:7])
                la = int(line[7:9]) + int(line[9:14]) / 60000
                if line[14] == "S": la = -la
                lo = int(line[15:18]) + int(line[18:23]) / 60000
                if line[23] == "W": lo = -lo
                pa, ga = int(line[25:30]), int(line[30:35])
            except ValueError:
                continue
            if last is not None and sec + add < last - 43200:  # past midnight UTC
                add += 86400
            last = sec + add
            t.append(sec + add); lat.append(la); lon.append(lo)
            gps.append(ga if ga != 0 else np.nan); baro.append(pa if pa != 0 else np.nan)
    if day is None or len(t) < 60:
        return None
    t = np.array(t, float)
    t0 = day + dt.timedelta(seconds=float(t[0]))
    gps, baro = np.array(gps, float), np.array(baro, float)
    alt = gps if np.isfinite(gps).sum() > 0.5 * len(gps) else baro
    if not np.isfinite(alt).any():
        return None
    return detect.from_samples(t0, t - t[0], lat, lon, alt, baro if np.isfinite(baro).sum() > 0.8 * len(baro) else None)


def _when(text):
    """ISO 8601 time as written in GPX files -> naive UTC datetime (None if unreadable)."""
    try:
        v = dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return v.astimezone(dt.timezone.utc).replace(tzinfo=None) if v.tzinfo else v


def gpx(data):
    """Track points with time and elevation; heart rate from Garmin's TrackPointExtension when present.
    Routes and waypoints carry no times, so they are ignored. Points of all track segments are joined."""
    try:
        root = ET.fromstring(bytes(data) if isinstance(data, (bytes, bytearray, memoryview)) else data.encode())
    except ET.ParseError:
        return None
    name = lambda el: el.tag.rsplit("}", 1)[-1]
    when, lat, lon, ele, hr = [], [], [], [], []
    for pt in root.iter():
        if name(pt) != "trkpt":
            continue
        t = e = h = None
        for c in pt.iter():
            n = name(c)
            if n == "time" and t is None: t = _when(c.text or "")
            elif n == "ele" and e is None: e = c.text
            elif n in ("hr", "heartrate") and h is None: h = c.text
        try:
            la, lo = float(pt.get("lat")), float(pt.get("lon"))
        except (TypeError, ValueError):
            continue
        if t is None:
            continue
        try:
            ev = float(e) if e not in (None, "") else np.nan
            hv = float(h) if h not in (None, "") else np.nan
        except ValueError:
            continue
        when.append(t); lat.append(la); lon.append(lo); ele.append(ev); hr.append(hv)
    if len(when) < 60:
        return None
    order = np.argsort(np.array([w.timestamp() for w in when]), kind="stable")
    t0 = when[order[0]]
    tt = np.array([(when[i] - t0).total_seconds() for i in order])
    ele = np.array(ele, float)[order]
    if np.isfinite(ele).sum() < 0.5 * len(ele):
        return None                                         # no heights, nothing to replay
    hr = np.array(hr, float)[order]
    return detect.from_samples(t0, tt, np.array(lat)[order], np.array(lon)[order], ele, None,
                               hr if np.isfinite(hr).any() else None)


def strava(activity, streams):
    """activity: Strava's activity summary (start_date is UTC). streams: keyed by type, each {"data": [...]}."""
    get = lambda k: (streams.get(k) or {}).get("data")
    t, ll, alt = get("time"), get("latlng"), get("altitude")
    if not t or not ll or not alt or len(t) < 60:
        return None
    t0 = dt.datetime.fromisoformat(activity["start_date"].replace("Z", "+00:00")).replace(tzinfo=None)
    ll = np.array(ll, float)
    hr, v = get("heartrate"), get("velocity_smooth")
    return detect.from_samples(t0, np.array(t, float), ll[:, 0], ll[:, 1], np.array(alt, float), None,
                               None if hr is None else np.array(hr, float), None if v is None else np.array(v, float))
