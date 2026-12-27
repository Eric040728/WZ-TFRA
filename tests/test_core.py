import unittest
from datetime import timedelta

import numpy as np

from demo import CLAUSE, ISSUE, NOTICE, RELEASE, barrier, car
from wztfra import crossings, risk
from wztfra import forecast as f
from wztfra import notices as n


class CoreTest(unittest.TestCase):
    def test_first_pass_only(self):
        records = [
            (1, "a", "E", -1),
            (1.1, "a", "E", 1),
            (1.2, "a", "E", -1),
            (1.3, "a", "E", 1),
            (299.9, "b", "W", 1),
            (300.1, "b", "W", -1),
            (1, "c", "W", 1),
            (2, "c", "W", -1),
        ]
        self.assertEqual(
            crossings.first_crossings(records, {"E": 0, "W": 0}, 600),
            {"E": [1, 0], "W": [0, 1]},
        )

    def test_missing_weather(self):
        x = f.history([4], [8], [6], None)
        self.assertEqual(x[3].tolist(), [0, 2])
        self.assertEqual(x[-1].tolist(), [0, 0])
        self.assertEqual(f.history([4], [8], [6], 0)[-1].tolist(), [1, 1])

    def test_phase_boundary(self):
        fields = n.parse_site(NOTICE, CLAUSE)
        np.testing.assert_array_equal(
            n.schedule(fields, RELEASE, ISSUE - timedelta(minutes=5), "E"),
            [0, -1, -1, -1, -1, -1],
        )
        self.assertFalse(n.schedule(fields, RELEASE, ISSUE, "W").any())
        self.assertFalse(n.schedule({}, RELEASE, ISSUE, "E").any())
        np.testing.assert_array_equal(
            n.schedule(dict(fields, east_lanes=3), RELEASE, ISSUE, "E"), np.ones(6)
        )

    def test_future_and_unsupported_evidence(self):
        with self.assertRaises(ValueError):
            n.schedule({}, ISSUE + timedelta(minutes=1), ISSUE, "E")
        with self.assertRaises(ValueError):
            n.parse_site(NOTICE, "fabricated evidence")

    def test_intercept(self):
        x = f.history([2], [5], [4], 0)
        model = f.Ridge.fit([x, x], [[6] * 6, [8] * 6], 10)
        np.testing.assert_allclose(model.predict([x]), [[7] * 6])
        self.assertAlmostEqual(f.mae([[7] * 6], [[7] * 6]), 0)

    def test_corrections(self):
        lookup = f.paired_deltas([(300, "high", [12] * 6, [4] * 6)])
        q = f.adjust([2] * 6, [-1, 0, 1, -1, 0, 1], [30], lookup)
        np.testing.assert_array_equal(q, [0, 2, 6, 0, 2, 6])
        np.testing.assert_array_equal(f.cumulative(q), [0, 8, 16])
        np.testing.assert_array_equal(f.adjust([2] * 6, [0] * 6, [1], {}), [2] * 6)

    def test_parallel(self):
        res = risk.evaluate(
            car(), [dict(barrier(), s=0, d=4, length=25, width=1)], [(10, 5)]
        )
        self.assertGreater(res["proximity"]["value"], 0)
        self.assertEqual(res["temporal"]["value"], 0)
        self.assertIsNone(res["deficit_m"])

    def test_stopping_deficit(self):
        a = risk.evaluate(car(), [barrier()], [(10, 8)])
        b = risk.evaluate(car(), [barrier()], [(10, 4)])
        self.assertAlmostEqual(a["temporal"]["entry_s"], 1.5)
        self.assertAlmostEqual(a["deficit_m"], 1.25)
        self.assertAlmostEqual(b["deficit_m"], 7.5)
        self.assertEqual(a["temporal"], b["temporal"])

    def test_nonforward_exclusion(self):
        res = risk.evaluate(
            dict(car(), vx=10, vy=1.2), [dict(barrier(), width=8)], [(10, 5)]
        )
        self.assertGreater(res["temporal"]["value"], 0)
        self.assertIsNone(res["deficit_m"])

    def test_exact_maxima(self):
        obstacles = [dict(barrier(), id=str(i), s=18 + i) for i in range(10)]
        a, b = [risk.maxima(car(), obstacles, prune=v) for v in (True, False)]
        self.assertEqual(a["by_kind"], b["by_kind"])
        self.assertEqual(a["temporal"]["object_id"], "0")


if __name__ == "__main__":
    unittest.main()
