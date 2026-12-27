"""Offline example. All input values are fictional."""

from datetime import datetime

import numpy as np

from wztfra import crossings, forecast, notices, risk

CLAUSE = "第一阶段主线K9+100至K9+700，2030年5月8日08:05至08:35，东向中间及外侧车道封闭，东向开放一条车道，西向开放三条车道，限速20 km/h"
NOTICE = "养护期间请提前规划路线。" + CLAUSE + "。晚间另行安排匝道养护。"
ISSUE = datetime(2030, 5, 8, 8, 5)
RELEASE = datetime(2030, 5, 7, 12)


def car():
    return dict(
        vehicle_id="ego",
        kind="vehicle",
        vehicle_type="car",
        s=0.0,
        d=0.0,
        speed=10.0,
        heading=0.0,
        length=4.0,
        width=2.0,
    )


def barrier():
    return dict(
        id="barrier",
        kind="facility",
        s=18.0,
        d=0.0,
        speed=0.0,
        heading=0.0,
        length=1.0,
        width=4.0,
    )


def main():
    tracks = [
        (12.0, "demo1", "E", 99.0),
        (12.2, "demo1", "E", 101.0),
        (15.0, "demo2", "W", 1.0),
        (15.2, "demo2", "W", -1.0),
    ]
    print(
        "Synthetic first crossings:",
        crossings.first_crossings(tracks, {"E": 100.0, "W": 0.0}, 300),
    )
    # Matched runs share the pre-closure history. Only training pairs define deltas.
    x, y, pairs = [], [], []
    for n in [12, 40]:
        h = forecast.history([n - 3], [n], [n - 1], 0)
        opened = np.array([n - 1, n, n, n + 1, n, n - 1])
        restricted = opened - (3 if n < 30 else 9)
        x.extend([h, h])
        y.extend([opened, restricted])
        pairs.append((300, "low" if n < 30 else "high", opened, restricted))
    model = forecast.Ridge.fit(x, y)
    record = forecast.history([33], [36], [35], 0)
    base = model.predict([record])[0]
    # The offline demo supplies the selected sentence. To query a local model,
    # replace CLAUSE below with notices.select_site(NOTICE).
    signs = notices.schedule(notices.parse_site(NOTICE, CLAUSE), RELEASE, ISSUE, "E")
    prediction = forecast.adjust(base, signs, [36], forecast.paired_deltas(pairs))
    print("Synthetic cumulative counts (5, 15, 30 min)")
    print("  Numerical:", forecast.cumulative(base).round(2))
    print("  With notice:", forecast.cumulative(prediction).round(2))
    # Independent geometry example. These decelerations are invented.
    for surface, a in [("A", 8.0), ("B", 4.0)]:
        result = risk.evaluate(car(), [barrier()], [(5, a), (15, a)])
        print(
            "Example surface",
            surface,
            "entry (s):",
            result["temporal"]["entry_s"],
            "deficit (m):",
            result["deficit_m"],
        )


if __name__ == "__main__":
    main()
