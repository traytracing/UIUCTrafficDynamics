"""Small geometry helpers shared by the network builder and the simulator.

All coordinates are local metres (x east, y north) from an equirectangular
projection around the centre of Campustown. Over 2 km the distortion is < 0.1%.
"""
import math
import numpy as np

LAT0, LON0 = 40.1095, -88.2340
KX = 111320.0 * math.cos(math.radians(LAT0))
KY = 110950.0

# Simulation boundary: Neil St (W) .. Goodwin Ave (E), Gregory Dr (S) .. University Ave (N)
BBOX = (-88.2448, 40.1022, -88.2232, 40.1168)


def proj(lon, lat):
    return ((lon - LON0) * KX, (lat - LAT0) * KY)


def unproj(x, y):
    return (x / KX + LON0, y / KY + LAT0)


def inside(lon, lat, b=BBOX):
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


def polyline_length(pts):
    p = np.asarray(pts, float)
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def cumlen(pts):
    p = np.asarray(pts, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def point_at(pts, s):
    """Point and unit tangent at arc length s along a polyline."""
    p = np.asarray(pts, float)
    c = cumlen(p)
    s = min(max(s, 0.0), c[-1])
    i = int(np.searchsorted(c, s, side="right") - 1)
    i = min(i, len(p) - 2)
    seg = c[i + 1] - c[i]
    t = 0.0 if seg == 0 else (s - c[i]) / seg
    q = p[i] + t * (p[i + 1] - p[i])
    d = p[i + 1] - p[i]
    n = np.hypot(*d) or 1.0
    return q, d / n


def project_point(pts, q):
    """Arc length of the closest point on polyline to q, and the distance."""
    p = np.asarray(pts, float)
    c = cumlen(p)
    best = (1e18, 0.0)
    for i in range(len(p) - 1):
        a, b = p[i], p[i + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((q - a) @ ab) / L2))
        r = a + t * ab
        dist = float(np.hypot(*(q - r)))
        if dist < best[0]:
            best = (dist, c[i] + t * math.sqrt(L2))
    return best[1], best[0]


def bearing(pts, at_end):
    """Heading (radians, CCW from east) of the polyline at its start or end."""
    p = np.asarray(pts, float)
    c = cumlen(p)
    L = c[-1]
    look = min(15.0, L)
    if at_end:
        a, _ = point_at(p, L - look)
        b = p[-1]
    else:
        a = p[0]
        b, _ = point_at(p, look)
    return math.atan2(b[1] - a[1], b[0] - a[0])


def turn_angle(h_in, h_out):
    d = math.degrees(h_out - h_in)
    while d <= -180:
        d += 360
    while d > 180:
        d -= 360
    return d


def turn_type(h_in, h_out):
    d = turn_angle(h_in, h_out)
    if abs(d) > 150:
        return "U"
    if d > 35:
        return "L"
    if d < -35:
        return "R"
    return "T"
