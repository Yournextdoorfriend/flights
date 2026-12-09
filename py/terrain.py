"""Terrain under a flight, from free elevation tiles (Mapzen "Terrain Tiles" on AWS Open Data, about 30 m detail
in the Alps, no key needed). For each flight: a small height grid around the track, and the ground height under
every second of the track. Results are cached in raw/terrain/<id>.json so each flight is fetched once."""
import base64, io, json, math, pathlib, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / "raw" / "terrain"
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
N = 80                      # grid cells per side
_tiles = {}


_wanted = None              # when a set: only note which tiles are needed (the browser fetches them itself)


def add_tile(z, x, y, png):
    """A tile's PNG bytes, fetched elsewhere (in the browser), decoded into heights."""
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"), dtype=np.float64)
    _tiles[(z, x, y)] = a[:, :, 0] * 256 + a[:, :, 1] + a[:, :, 2] / 256 - 32768


def tiles_needed(s):
    """[(z, x, y), …] that build(s) will read and that are not loaded yet."""
    global _wanted
    _wanted = set()
    try:
        build(s)
    finally:
        need, _wanted = sorted(_wanted), None
    return need


def _tile(z, x, y):
    if (z, x, y) not in _tiles:
        if _wanted is not None:
            _wanted.add((z, x, y)); return np.zeros((256, 256))
        from PIL import Image
        req = urllib.request.Request(URL.format(z=z, x=x, y=y), headers={"User-Agent": "flight-replays"})
        raw = urllib.request.urlopen(req, timeout=40).read()
        add_tile(z, x, y, raw)
    return _tiles[(z, x, y)]


def _sample(lat, lon, z):
    """Bilinear ground height (m above sea level) at arrays of lat/lon."""
    n = 2 ** z
    fx = (np.asarray(lon) + 180) / 360 * n * 256 - 0.5
    fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n * 256 - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    out = np.zeros(fx.shape)
    for dx in (0, 1):
        for dy in (0, 1):
            px, py = x0 + dx, y0 + dy
            w = (1 - np.abs(fx - px)) * (1 - np.abs(fy - py))
            h = np.zeros(fx.shape)
            for tx, ty in {(int(a), int(b)) for a, b in zip((px // 256).ravel(), (py // 256).ravel())}:
                m = (px // 256 == tx) & (py // 256 == ty)
                h[m] = _tile(z, tx, ty)[py[m] % 256, px[m] % 256]
            out += w * h
    return out


def build(s):
    """s: the dict from detect.load(). -> dict with the grid and the ground under the track."""
    x, y, z = s["x"], s["y"], s["z"]
    k = 111320 * math.cos(math.radians(s["lat0"]))
    to_lat = lambda yy: s["lat0"] + np.asarray(yy) / 110540
    to_lon = lambda xx: s["lon0"] + np.asarray(xx) / k
    span = max(x.max() - x.min(), y.max() - y.min())
    pad = max(600.0, 0.3 * span)
    cx, cy, half = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2, span / 2 + pad      # square, north up
    cell = 2 * half / N
    zoom = int(max(9, min(14, math.floor(math.log2(156543.03 * math.cos(math.radians(s["lat0"])) / (cell * 0.6))))))
    gx = cx - half + cell * np.arange(N + 1)
    gy = cy - half + cell * np.arange(N + 1)
    X, Y = np.meshgrid(gx, gy)                                     # row = south -> north
    h = _sample(to_lat(Y), to_lon(X), zoom)
    g = _sample(to_lat(y), to_lon(x), zoom)
    # The watch's altitude and the map's heights do not share a reference, so the landing is put on the ground.
    # A pressure altimeter also stretches or squeezes height differences with air temperature (about 4 % per
    # 10 degrees away from the standard atmosphere), so when the track starts on the ground too, the terrain is
    # scaled to fit both ends. The watch's own numbers are left as they are.
    z_land, g_land = float(np.median(z[-5:])), float(np.median(g[-5:]))
    z_start, g_start = float(np.median(z[:3])), float(np.median(g[:3]))
    off, k = z_land - g_land, 1.0
    if abs(z_start - (g_start + off)) <= 90 and g_start - g_land > 100:
        k = min(1.1, max(0.9, (z_start - z_land) / (g_start - g_land)))
    fit = lambda a: np.round(z_land + (a - g_land) * k).astype(int)
    return dict(x0=round(float(gx[0]), 1), y0=round(float(gy[0]), 1), cell=round(float(cell), 2), n=N + 1, zoom=zoom,
                off=round(off, 1), k=round(k, 4), h=fit(h), g=fit(g))


def pack(a):
    """ints -> base64 of little-endian int16 deltas (small, and decodes in a few lines of JavaScript)."""
    flat = np.asarray(a).ravel().astype(np.int64)
    d = np.diff(flat, prepend=0)
    return base64.b64encode(np.clip(d, -32768, 32767).astype("<i2").tobytes()).decode()


def unpack(b64):
    return np.cumsum(np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(np.int64))


def packed(s):
    """Terrain for one flight, ready to embed in the flight's JSON (no cache)."""
    t = build(s)
    return dict(x0=t["x0"], y0=t["y0"], cell=t["cell"], n=t["n"], zoom=t["zoom"], off=t["off"], k=t["k"],
                h=pack(t["h"]), g=pack(t["g"]), lo=int(t["h"].min()), hi=int(t["h"].max()))


def for_flight(fid, s):
    """Cached terrain for one flight, ready to embed in the flight's JSON."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{fid}.json"
    if f.exists():
        return json.loads(f.read_text())
    t = build(s)
    out = dict(x0=t["x0"], y0=t["y0"], cell=t["cell"], n=t["n"], zoom=t["zoom"], off=t["off"], k=t["k"],
               h=pack(t["h"]), g=pack(t["g"]), lo=int(t["h"].min()), hi=int(t["h"].max()))
    f.write_text(json.dumps(out, separators=(",", ":")))
    return out
