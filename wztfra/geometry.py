"""Oriented footprints, weighted clearance and continuous buffer entry."""

import math

import numpy as np


def rectangle(s, d, length, width, heading):
    corners = np.array(
        [
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
        ]
    )
    c, sn = math.cos(heading), math.sin(heading)
    return corners @ np.array([[c, sn], [-sn, c]]) + [s, d]


def axes(h):
    c, s = np.cos(h), np.sin(h)
    return np.array([[c, s], [-s, c]])


def swept_entry(p1, v1, h1, l1, w1, p2, v2, h2, l2, w2, margin=0.0, horizon=3.0):
    """Vectorized pairwise SAT; p2 shape(N,2), others shape(N,).

    Zero-width second rectangle is a finite segment, not an infinite boundary.
    Return inf if disjoint over [0,H], otherwise first touching time including 0.
    Four axes are sufficient for rectangle/rectangle or rectangle/segment SAT.
    """
    p2 = np.asarray(p2, float).reshape(-1, 2)
    n = len(p2)
    v2 = np.broadcast_to(np.asarray(v2, float), (n, 2))
    h2, l2, w2 = [np.broadcast_to(np.asarray(x, float), (n,)) for x in (h2, l2, w2)]
    e1 = axes(h1)
    c, s = np.cos(h2), np.sin(h2)
    e2 = np.stack([np.stack([c, s], axis=1), np.stack([-s, c], axis=1)], axis=1)
    aa = np.concatenate([np.broadcast_to(e1, (n, 2, 2)), e2], axis=1)
    rr = p2 - np.asarray(p1)
    vv = v2 - np.asarray(v1)
    z = np.einsum("ni,nki->nk", rr, aa)
    dz = np.einsum("ni,nki->nk", vv, aa)
    r1 = np.abs(aa @ e1.T) @ np.array([l1 / 2, w1 / 2])
    proj = np.abs(np.einsum("nki,nji->nkj", aa, e2))
    rad = (
        r1 + proj[:, :, 0] * l2[:, None] / 2 + proj[:, :, 1] * w2[:, None] / 2 + margin
    )
    moving = np.abs(dz) > 1e-12
    div = np.where(moving, dz, 1.0)
    t1 = (-rad - z) / div
    t2 = (rad - z) / div
    lo = np.where(moving, np.minimum(t1, t2), -np.inf)
    hi = np.where(moving, np.maximum(t1, t2), np.inf)
    lo = np.where(~moving & (np.abs(z) > rad + 1e-10), np.inf, lo)
    start = np.maximum(0.0, lo.max(axis=1))
    end = np.minimum(horizon, hi.min(axis=1))
    return np.where(start <= end + 1e-10, start, np.inf)


def virtual(local, delta, length, width, closed):
    lx, ly = length / 2, width / 2
    best = None
    if max(p[0] for p in local) < -lx - 1e-10:
        return None
    edges = list(zip(local[:-1], local[1:]))
    if closed:
        edges.append((local[-1], local[0]))
    if len(local) == 1:
        edges = [(local[0], local[0])]
    for a, b in edges:
        ax, ay = a
        dx, dy = b[0] - ax, b[1] - ay
        cuts = [0.0, 1.0]
        if abs(dx) > 1e-12:
            cuts += [(-lx - ax) / dx, (lx - ax) / dx]
        if abs(dy) > 1e-12:
            cuts += [(-ly - ay) / dy, (ly - ay) / dy]
        cuts = sorted(set(t for t in cuts if 0 <= t <= 1))
        for left, right in zip(cuts[:-1], cuts[1:]):
            mx, my = ax + (left + right) * 0.5 * dx, ay + (left + right) * 0.5 * dy
            if mx < -lx - 1e-10:
                continue
            sx, sy = float(abs(mx) > lx), float(abs(my) > ly)
            ox = (math.copysign(lx, mx) if mx else 0) * sx
            oy = (math.copysign(ly, my) if my else 0) * sy
            aa, ab = delta * (sx * ax - ox), sy * ay - oy
            ba, bb = delta * sx * dx, sy * dy
            norm = ba * ba + bb * bb
            t = (
                max(left, min(right, -(aa * ba + ab * bb) / norm))
                if norm > 1e-20
                else left
            )
            rx, ry = ax + t * dx, ay + t * dy
            cx = math.copysign(max(abs(rx) - lx, 0), rx)
            cy = math.copysign(max(abs(ry) - ly, 0), ry)
            dist = (delta * cx) ** 2 + cy * cy
            if best is None or dist < best[0]:
                best = (dist, (rx, ry), (cx, cy))
    return None if best is None else best[1:]


def legacy_scores(target, contour, object_speed, object_heading, object_center=None):
    v = max(float(target["speed"]), 0.1)
    delta = 0.01476 + 0.8 / v
    h = target["heading"]
    c, s = math.cos(h), math.sin(h)
    local = [
        (
            (float(p[0]) - target["s"]) * c + (float(p[1]) - target["d"]) * s,
            -(float(p[0]) - target["s"]) * s + (float(p[1]) - target["d"]) * c,
        )
        for p in contour
    ]
    vx, vy = target["speed"] * c, target["speed"] * s
    ovx, ovy = (
        object_speed * math.cos(object_heading),
        object_speed * math.sin(object_heading),
    )
    eta = 1 if target["vehicle_type"] == "car" else 0.935 * v**0.07269
    scores = {}
    diagnostics = {}
    for body in (False, True):
        point = virtual(
            local,
            delta,
            target["length"] if body else 0,
            target["width"] if body else 0,
            len(contour) == 4,
        )
        names = ["body_only", "improved"] if body else ["original", "vector_only"]
        if point is None:
            scores.update({name: 0.0 for name in names})
            continue
        raw, clear = point
        distance = max(math.hypot(clear[1], delta * clear[0]), 0.01)
        e = eta * delta * v / distance
        cosphi = max(0.0, delta * clear[0] / distance)
        scalar = math.exp(
            max(-50, min(50, 0.125 * (target["speed"] - object_speed) * cosphi))
        )
        if object_center is None:
            rx, ry = c * raw[0] - s * raw[1], s * raw[0] + c * raw[1]
        else:
            rx, ry = object_center[0] - target["s"], object_center[1] - target["d"]
        closing = -(rx * (ovx - vx) + ry * (ovy - vy)) / max(math.hypot(rx, ry), 0.01)
        vector = math.exp(max(-50, min(50, 0.125 * closing)))
        scores[names[0]] = e * scalar
        scores[names[1]] = e * vector
        diagnostics[names[1]] = closing
    return scores, diagnostics


def euclidean_separation(local, length, width, closed):
    """Exact segment-to-axis-aligned-body separation, with no rear clipping.

    The returned vector points from the nearest body point to the contour.
    A convex solid polygon containing the body centre is treated as overlap.
    Nonconvex filled polygons are outside this correction's validation scope.
    """
    lx, ly = length / 2.0, width / 2.0
    edges = list(zip(local[:-1], local[1:]))
    if closed:
        edges.append((local[-1], local[0]))
    if len(local) == 1:
        edges = [(local[0], local[0])]
    if closed:
        crosses = [a[0] * b[1] - a[1] * b[0] for a, b in edges]
        if all(x >= -1e-10 for x in crosses) or all(x <= 1e-10 for x in crosses):
            return (0.0, 0.0)
    best = None
    for a, b in edges:
        ax, ay = a
        dx, dy = b[0] - ax, b[1] - ay
        cuts = [0.0, 1.0]
        if abs(dx) > 1e-12:
            cuts += [(-lx - ax) / dx, (lx - ax) / dx]
        if abs(dy) > 1e-12:
            cuts += [(-ly - ay) / dy, (ly - ay) / dy]
        cuts = sorted(set(t for t in cuts if 0 <= t <= 1))
        for left, right in zip(cuts[:-1], cuts[1:]):
            mx, my = ax + (left + right) * 0.5 * dx, ay + (left + right) * 0.5 * dy
            sx, sy = float(abs(mx) > lx), float(abs(my) > ly)
            ox = (math.copysign(lx, mx) if mx else 0) * sx
            oy = (math.copysign(ly, my) if my else 0) * sy
            aa, ab = sx * ax - ox, sy * ay - oy
            ba, bb = sx * dx, sy * dy
            norm = ba * ba + bb * bb
            t = (
                max(left, min(right, -(aa * ba + ab * bb) / norm))
                if norm > 1e-20
                else left
            )
            rx, ry = ax + t * dx, ay + t * dy
            cx = math.copysign(max(abs(rx) - lx, 0), rx)
            cy = math.copysign(max(abs(ry) - ly, 0), ry)
            dist = cx * cx + cy * cy
            if best is None or dist < best[0]:
                best = (dist, (cx, cy))
    return best[1]


def pair_scores(target, contour, object_speed, object_heading, object_center=None):
    scores, diagnostics = legacy_scores(
        target, contour, object_speed, object_heading, object_center
    )
    # All vehicle calls supply the object centre. Preserve that branch exactly.
    if object_center is not None:
        return scores, diagnostics
    if not math.isclose(float(object_speed), 0.0, abs_tol=1e-12):
        raise ValueError("Centre-free contour is a static facility, speed must be zero")
    v = max(float(target["speed"]), 0.1)
    delta = 0.01476 + 0.8 / v
    h = target["heading"]
    c, s = math.cos(h), math.sin(h)
    local = [
        (
            (float(p[0]) - target["s"]) * c + (float(p[1]) - target["d"]) * s,
            -(float(p[0]) - target["s"]) * s + (float(p[1]) - target["d"]) * c,
        )
        for p in contour
    ]
    eta = 1.0 if target["vehicle_type"] == "car" else 0.935 * v**0.07269
    for body, name in [(False, "vector_only"), (True, "improved")]:
        point = virtual(
            local,
            delta,
            target["length"] if body else 0.0,
            target["width"] if body else 0.0,
            len(contour) == 4,
        )
        if point is None:
            diagnostics[name] = None
            continue
        raw, clear = point
        # Anisotropic selection is retained only for field intensity. Use an
        # independent Euclidean closest pair for the physical closing direction.
        separation = euclidean_separation(
            local,
            target["length"] if body else 0.0,
            target["width"] if body else 0.0,
            len(contour) == 4,
        )
        norm = math.hypot(*separation)
        rx, ry = (
            c * separation[0] - s * separation[1],
            s * separation[0] + c * separation[1],
        )
        vx, vy = target["speed"] * c, target["speed"] * s
        closing = (rx * vx + ry * vy) / norm if norm > 1e-10 else 0.0
        distance = max(math.hypot(delta * clear[0], clear[1]), 0.01)
        intensity = eta * delta * v / distance
        scores[name] = intensity * math.exp(max(-50.0, min(50.0, 0.125 * closing)))
        diagnostics[name] = closing
        diagnostics[name + "_contact_or_overlap"] = norm <= 1e-10
    diagnostics["version"] = VERSION
    return scores, diagnostics


VERSION = "GMTRF-facility-euclidean-separation-v2.1"
