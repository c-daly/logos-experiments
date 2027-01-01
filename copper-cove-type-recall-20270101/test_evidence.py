"""Regression checks on the portable evidence and the collision control."""

import json
import unittest
from collections import Counter
from pathlib import Path
from statistics import median

from identity import alternative


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


class Evidence(unittest.TestCase):
    def test_collision_control_is_order_independent_and_local(self):
        rows = [dict(uuid="a", name=name) for name in ("evening one", "evening two")]
        names = {"a": "evening one"}
        self.assertEqual(alternative(rows, names, "recorded")["evening two"], "a")
        for order in [rows, rows[::-1]]:
            mapping = alternative(order, names, "collision")
            self.assertEqual(mapping["evening one"], "a")
            self.assertNotEqual(mapping["evening two"], "a")
        self.assertEqual(alternative(rows[1:], names, "collision")["evening two"], "a")
        self.assertEqual(
            alternative(rows[:1] * 2, names, "collision"), {"evening one": "a"}
        )

    def test_identity_and_absent_night(self):
        d = load("identity")
        self.assertEqual(
            d["counts"]["reused"], d["counts"]["same_label"] + len(d["cases"])
        )
        arms = d["bell"]["results"]
        self.assertEqual(arms["recorded"]["conflicts"], ["night two"])
        self.assertEqual(arms["recorded"]["missing"], ["night three"])
        self.assertEqual(len(arms["split_only"]["exact"]), 4)
        self.assertEqual(arms["split_only"], arms["collision"])
        self.assertTrue(all(v["absent_control"] for v in arms.values()))
        self.assertEqual(
            sum(
                c["proposed"] == "night three" and c["stored"] == "night two"
                for c in d["cases"]
            ),
            3,
        )
        # A one-proposal collision screen still misses the later spelling.
        self.assertTrue(
            any(
                c["proposed"] == "three second"
                and c["decision"]["collision"] == "reuse"
                for c in d["cases"]
            )
        )

    def test_native_graph_positive_and_negative_controls(self):
        native = load("graph")["native"]
        self.assertEqual(len(set(native["context_hashes"].values())), 1)
        typed = native["decisions"]["typed"]
        self.assertEqual(typed["bell IS_A"]["answers"], ["signal"])
        self.assertEqual(typed["red IS_A"]["answers"], ["color"])
        self.assertEqual(
            native["decisions"]["broad"]["bell IS_A"]["answers"], ["entity"]
        )
        self.assertNotEqual(
            native["decisions"]["shuffled"]["bell IS_A"]["answers"], ["signal"]
        )
        for check in ("bell RINGS_AT", "bell SILENT_AT", "bell NO_SUCH_RELATION"):
            self.assertEqual(typed[check]["decision"], "AbstainAct")
            self.assertEqual(typed[check], native["decisions"]["broad"][check])
        self.assertIn(["night two", "imagined"], typed["bell RINGS_AT"]["records"])

    def test_no_anchor_shortcut_and_recompute_scores(self):
        sets = load("cases")["peer_sets"]
        g = load("graph")
        for key in ("peers", "disjoint"):
            cases = g[key]["cases"]
            self.assertEqual(len(cases), 38)
            for row in cases:
                self.assertIn(row["anchor"], sets[row["category"]])
                self.assertNotIn(row["anchor"], row["choices"].values())
                if key == "peers":
                    self.assertEqual(row["pool"]["all"], 357)
                for arm, v in row["choices"].items():
                    expected = (
                        "abstain"
                        if v is None
                        else "hit"
                        if v in sets[row["category"]]
                        else "miss"
                    )
                    self.assertEqual(row["score"][arm], expected)
                    if key == "disjoint" and v:
                        self.assertFalse(
                            set(row["anchor"].split()).intersection(v.split())
                        )
            for arm, counts in g[key]["counts"].items():
                self.assertEqual(Counter(r["score"][arm] for r in cases), counts)

    def test_generation_and_visibility(self):
        data = load("exposure")
        self.assertEqual(len(data["turns"]), 80)
        for key in ("am", "graph"):
            lags = [r["turn"] - r[key] for r in data["turns"] if r[key] is not None]
            self.assertEqual(len(lags), 79)
            self.assertEqual(median(lags), data["stats"][key]["median_lag_turns"])
        first, second = data["turns"][57:59]
        self.assertEqual((first["am"], first["graph"]), (46, 28))
        self.assertTrue(first["prepared"]["historical_note"])
        self.assertFalse(first["prepared"]["current_note"])
        self.assertTrue(second["prepared"]["current_note"])
        self.assertFalse(first["prepared"]["context_contains_outcome_edges"])

    def test_ranked_quotes(self):
        d = load("replay")
        before, after = d["original"]["speech"], d["typed"]["speech"]
        self.assertEqual(len(before), 17)
        for label in before:
            for key in ("conversation_order", "quotes", "direct", "target_ranks"):
                self.assertEqual(before[label][key], after[label][key])
        for label, _, targets in load("cases")["prompts"]:
            if targets:
                self.assertEqual(
                    after[label]["direct"],
                    any(["user", t] in after[label]["quotes"] for t in targets),
                )
        self.assertTrue(after["exact18"]["direct"])
        self.assertTrue(all(t < 58 for _, t in after["original58"]["quotes"]))
        self.assertFalse(after["original58"]["direct"])
        self.assertTrue(d["maintenance_control"]["recovered"])
        self.assertFalse(d["maintenance_control"]["same_conversation"])

    def test_binding_eligibility(self):
        d = load("replay")
        original = d["original"]["bindings"]
        updated = d["typed"]["bindings"]
        self.assertEqual(len(original), 358)
        self.assertEqual(original.keys(), updated.keys())
        self.assertEqual(sum(len(v["outer"]) for v in original.values()), 709)
        self.assertEqual(sum(len(v["outer"]) for v in updated.values()), 875)
        bell = next(r for r in updated.values() if r["name"] == "bell")
        self.assertIn(d["maintenance_control"]["sequence"], bell["outer"])
        self.assertNotIn(d["maintenance_control"]["sequence"], bell["eligible"])
        for key, row in original.items():
            self.assertEqual(
                row["outer"], [n for n in updated[key]["outer"] if n <= 906]
            )
            self.assertEqual(row["eligible"], updated[key]["eligible"])
            self.assertTrue(all(n <= 906 for n in updated[key]["eligible"]))

    def test_source_budget_and_controls(self):
        d = load("sources")
        for case in [*d["main"].values(), *d["category"].values()]:
            for result in case.values():
                self.assertLessEqual(len(result["quotes"]), 3)
        for label in ("basalt", "saxophone"):
            self.assertTrue(all(not v["quotes"] for v in d["category"][label].values()))
        self.assertTrue(d["category"]["beverage"]["typed"]["direct"])
        self.assertFalse(d["category"]["signal"]["typed"]["direct"])
        self.assertTrue(
            all(t < 58 for v in d["original58"].values() for _, t in v["quotes"])
        )


if __name__ == "__main__":
    unittest.main()
