"""Convert ordered CARLA-style snapshots to first directional passage counts."""

import math


def first_crossings(samples, gates, duration_s):
    """Rows contain time in seconds, vehicle ID, direction and longitudinal position."""
    if duration_s < 0:
        raise ValueError("Negative duration")
    counts = {d: [0] * int(duration_s // 300) for d in gates}
    last = {}
    seen = set()
    for time, vehicle, d, x in samples:
        if (
            d not in ("E", "W")
            or d not in gates
            or not all(map(math.isfinite, [time, x]))
            or time < 0
        ):
            raise ValueError("Invalid trajectory")
        key = (d, vehicle)
        if key in last and key not in seen:
            t0, x0 = last[key]
            dt = time - t0
            if dt <= 0:
                raise ValueError("Snapshots must be ordered per vehicle")
            sign = 1 if d == "E" else -1
            gate = gates[d]
            if 0.0001 <= dt <= 0.21 and sign * (x0 - gate) < 0 <= sign * (x - gate):
                crossing = t0 + dt * (gate - x0) / (x - x0)
                index = int(crossing // 300)
                if index < len(counts[d]):
                    counts[d][index] += 1
                seen.add(key)
        last[key] = (time, x)
    return counts
