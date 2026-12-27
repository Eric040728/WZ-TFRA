"""Evaluate objects in the front/side domain. All distances are in metres."""

import math

import numpy as np

from .geometry import VERSION, pair_scores, rectangle, swept_entry


def facility_braking_reserve(speed, entry_s, available_deceleration, reaction_s):
    """Apply to straight-line buffer entry against a stationary facility."""
    if entry_s is None or not math.isfinite(entry_s) or not 0 <= entry_s <= 3:
        return None
    if not all(map(math.isfinite, (speed, available_deceleration, reaction_s))):
        raise ValueError("Braking inputs must be finite")
    if speed <= 0:
        return None
    if available_deceleration <= 0 or reaction_s < 0:
        raise ValueError("Invalid effective deceleration or reaction time")
    available = speed * entry_s
    required = speed * reaction_s + speed**2 / (2 * available_deceleration)
    return dict(
        available_distance_m=available,
        stopping_distance_m=required,
        reserve_m=available - required,
        buffer_entry_s=entry_s,
    )


def velocity(a):
    return [
        a.get("vx", a["speed"] * math.cos(a["heading"])),
        a.get("vy", a["speed"] * math.sin(a["heading"])),
    ]


def maxima(target, objects, horizon=3.0, margin=0.5, prune=True, braking=None):
    """Optional braking settings use measured deceleration and reaction_s."""
    outputs = {}
    evaluated = 0
    reserve = None
    for kind in ["vehicle", "facility"]:
        obs = [
            o
            for o in objects
            if o["kind"] == kind
            and o.get("vehicle_id", o.get("id")) != target.get("vehicle_id")
        ]
        best = {
            name: dict(value=0.0, object_id=None, entry_s=None)
            for name in ["proximity", "temporal", "wcrf_reimplementation"]
        }
        if obs:
            pos = np.array([[o["s"], o["d"]] for o in obs])
            head = np.array([o["heading"] for o in obs])
            length = np.array([o["length"] for o in obs])
            width = np.array([o["width"] for o in obs])
            speed = np.array([o["speed"] for o in obs])
            entries = swept_entry(
                [target["s"], target["d"]],
                velocity(target),
                target["heading"],
                target["length"],
                target["width"],
                pos,
                [velocity(o) for o in obs],
                head,
                length,
                width,
                margin=margin,
                horizon=horizon,
            )
            v = max(target["speed"], 0.1)
            delta = 0.01476 + 0.8 / v
            eta = 1.0 if target["vehicle_type"] == "car" else 0.935 * v**0.07269
            gap = np.maximum(
                np.linalg.norm(pos - [target["s"], target["d"]], axis=1)
                - math.hypot(target["length"], target["width"]) / 2
                - np.hypot(length, width) / 2,
                0,
            )
            # |radial relative speed| <= speed_target + speed_object.
            bound = (
                eta
                * delta
                * v
                / np.maximum(0.01, min(delta, 1) * gap)
                * np.exp(np.minimum(50, 0.125 * (target["speed"] + speed)))
            )
            bound = bound * (1 + 1e-10) + 1e-12
            relative = pos - [target["s"], target["d"]]
            forward = relative @ np.array(
                [math.cos(target["heading"]), math.sin(target["heading"])]
            )
            support = (
                np.abs(np.cos(head - target["heading"])) * length / 2
                + np.abs(np.sin(head - target["heading"])) * width / 2
            )
            # Same rear exclusion as virtual(): the whole contour is behind
            # the rear body boundary. All inherited field channels then equal 0.
            behind = forward + support < -target["length"] / 2 - 1e-9
            bound = np.where(behind, 0.0, bound)
            if braking is not None and kind == "facility":
                vx, vy = velocity(target)
                heading = target["heading"]
                longitudinal = vx * math.cos(heading) + vy * math.sin(heading)
                lateral = -vx * math.sin(heading) + vy * math.cos(heading)
                # Use the straight-line model only when travel aligns with the body.
                if longitudinal > 0 and abs(lateral) <= 0.1 * longitudinal:
                    for j in np.flatnonzero(np.isfinite(entries) & ~behind):
                        candidate = facility_braking_reserve(
                            longitudinal,
                            float(entries[j]),
                            braking["available_deceleration"],
                            braking["reaction_s"],
                        )
                        if candidate is not None and (
                            reserve is None
                            or candidate["reserve_m"] < reserve["reserve_m"]
                        ):
                            reserve = dict(candidate, object_id=obs[j].get("id"))
            for j in np.argsort(-bound):
                temporal_bound = (
                    bound[j] * math.exp(-entries[j] / horizon)
                    if np.isfinite(entries[j])
                    else 0.0
                )
                if (
                    prune
                    and bound[j] <= best["proximity"]["value"]
                    and bound[j] <= best["wcrf_reimplementation"]["value"]
                    and temporal_bound <= best["temporal"]["value"]
                ):
                    continue
                o = obs[j]
                contour = rectangle(
                    o["s"], o["d"], o["length"], o["width"], o["heading"]
                )
                if o["width"] == 0:
                    contour = contour[[0, 1]]
                values, _ = pair_scores(
                    target,
                    contour,
                    o["speed"],
                    o["heading"],
                    [o["s"], o["d"]] if kind == "vehicle" else None,
                )
                p = float(values["improved"])
                entry = float(entries[j])
                t = p * math.exp(-entry / horizon) if math.isfinite(entry) else 0.0
                scores = {
                    "proximity": p,
                    "temporal": t,
                    "wcrf_reimplementation": float(values["original"]),
                }
                evaluated += 1
                for name, value in scores.items():
                    if value > best[name]["value"]:
                        best[name] = dict(
                            value=value,
                            object_id=o.get("vehicle_id", o.get("id")),
                            entry_s=entry if math.isfinite(entry) else None,
                        )
        outputs[kind] = best
    result = {
        name: max((outputs[k][name] for k in outputs), key=lambda x: x["value"])
        for name in ["proximity", "temporal", "wcrf_reimplementation"]
    }
    if braking is not None:
        result["facility_braking_reserve"] = reserve
    return dict(
        **result,
        by_kind=outputs,
        pairs_evaluated=evaluated,
        objects_considered=len(objects),
        model_version=VERSION,
    )


def evaluate(target, objects, brake_curve, reaction_s=1.0):
    """Use the speed-to-deceleration curve for the selected vehicle and surface."""
    curve = np.asarray(brake_curve, float)
    if (
        curve.ndim != 2
        or curve.shape[1] != 2
        or not len(curve)
        or not np.isfinite(curve).all()
        or np.any(curve[:, 1] <= 0)
        or np.any(np.diff(curve[:, 0]) <= 0)
    ):
        raise ValueError(
            "Expected increasing speeds with positive effective decelerations"
        )
    if any(
        o["kind"] == "facility" and any(o.get(k, 0) != 0 for k in ("speed", "vx", "vy"))
        for o in objects
    ):
        raise ValueError("Facilities must be stationary")
    decel = float(np.interp(target["speed"], curve[:, 0], curve[:, 1]))
    result = maxima(
        target,
        objects,
        braking={"available_deceleration": decel, "reaction_s": reaction_s},
    )
    record = result["facility_braking_reserve"]
    result["deficit_m"] = None if record is None else max(0.0, -record["reserve_m"])
    return result
