"""Audit recorded identity choices and replay edge resolution, without graph writes."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

LOCAL = Path(".local")
# Narrow, retrospective labels only. Other pairs remain unjudged.
DIFFERENT = {
    ("night three", "night two"),
    ("night seven", "night eight"),
    ("3 second", "2 second"),
    ("three second", "2 second"),
    ("2", "1"),
    ("2", "3"),
    ("current evening", "previous evening"),
    ("mara mother", "mara"),
    ("lighthouse", "lighthouse keeper"),
    ("rowan", "rowan notebook"),
    ("cove radio", "cove"),
    ("gull", "gull call"),
    ("fish on the brass bell", "brass bell"),
}
ALIASES = {
    ("gull calls", "gull call"),
    ("bell ringing", "ringing of the bell"),
    ("brass bell from copper cove", "brass bell"),
    ("mountain village", "remote mountain village"),
}


def payload(state, i):
    raw = (LOCAL / f"{i}.bin").read_bytes()
    j = state["events"][i - 1]
    assert sha256(raw).hexdigest() == j["payload_digest"]
    ex = json.loads(json.loads(raw)["experience"])
    assert ex["event_id"] == j["event_id"]
    return ex["content"]["payload"]


def alternative(rows, names, policy):
    """Return local placeholder IDs for unresolved identities. No access to gold labels."""
    mentions = defaultdict(set)
    for r in rows:
        mentions[r["uuid"]].add(r["name"])
    out = {}
    for r in rows:
        u, name = r["uuid"], r["name"]
        mismatch = name != names[u]
        if mismatch and (
            policy == "names" or (policy == "collision" and len(mentions[u]) > 1)
        ):
            out[name] = "unresolved/" + name
        else:
            out[name] = u
    return out


def audit(state, names, turns, cutoff):
    events = {j["event_id"]: j for j in state["events"]}
    proposals = defaultdict(list)
    for row in state["decisions"]:
        proposals[row["event"]].append(row)
    counts = Counter()
    data = []
    for event, rows in proposals.items():
        actual = alternative(rows, names, "recorded")
        outputs = {
            method: alternative(rows, names, method)
            for method in ("names", "collision")
        }
        for row in rows:
            if row["action"] != "reuse":
                continue
            u, name = row["uuid"], row["name"]
            assert actual[name] == u
            counts["reused"] += 1
            if name == names[u]:
                counts["same_label"] += 1
                assert all(m[name] == u for m in outputs.values())
                continue
            pair = (name, names[u])
            grade = (
                "distinct"
                if pair in DIFFERENT
                else "alias"
                if pair in ALIASES
                else "unrated"
            )
            j = events[event]
            lookup = row["inspection"]
            assert lookup["cutoff"] == cutoff and lookup["distance"] < cutoff
            data.append(
                dict(
                    turn=turns[j["request_id"]],
                    role=j["role"],
                    proposed=name,
                    stored=names[u],
                    distance=lookup["distance"],
                    label=grade,
                    decision={
                        method: "defer" if m[name] != u else "reuse"
                        for method, m in outputs.items()
                    },
                )
            )
    return dict(
        counts=dict(counts),
        cases=sorted(data, key=lambda r: (r["turn"], r["role"], r["proposed"])),
    )


def trace(state, names, dialogue):
    from sophia.ingestion.proposal_processor import ProposalProcessor

    original = payload(state, 184)["text"]
    proposal = payload(state, 194)
    assert (
        original == proposal["raw_text"]
        and original.strip() == dialogue[18]["reply"].strip()
    )
    assert (
        "Both say yes. The bell is silent." in original
        and "The bell rings twice." in original
    )
    rows = [r for r in state["decisions"] if r["event"] == proposal["proposal_id"]]
    assert len(rows) == len(proposal["proposed_nodes"]) == 7
    for row in rows:
        assert (
            row["name"]
            == proposal["proposed_nodes"][int(row["step"].split(":")[1])]["name"]
        )
    processor = ProposalProcessor.__new__(ProposalProcessor)
    actual = {
        e["proposal_processing_step"]: e
        for e in state["edges"]
        if e.get("experience_event_id") == proposal["proposal_id"]
    }
    proposed = [
        (i, e)
        for i, e in enumerate(proposal["proposed_edges"])
        if e["relation"] in ("RINGS_AT", "SILENT_AT")
    ]
    assert len(proposed) == 4
    expected = {
        "night one": "RINGS_AT",
        "night two": "SILENT_AT",
        "night three": "RINGS_AT",
        "night four": "SILENT_AT",
        "night thirty": None,
    }
    arms = {}
    for policy in ("recorded", "names", "collision", "split_only"):
        mapping = alternative(rows, names, policy)
        if policy == "split_only":
            mapping["night three"] = "unresolved/night three"

        def run(edges):
            found = defaultdict(set)
            for i, e in edges:
                decision = processor._resolve_edge(e, mapping, strict=False)
                if policy == "recorded":
                    stored = actual[f"edge:{i}"]
                    assert all(
                        stored[k] == decision[k]
                        for k in ("source", "target", "relation")
                    )
                    assert stored["confidence"] == e["confidence"]
                u = decision["target"]
                key = names.get(u, u.removeprefix("unresolved/"))
                found[key].add(decision["relation"])
            return {k: sorted(v) for k, v in found.items()}

        outcomes = run(proposed)
        assert outcomes == run(reversed(proposed))
        arms[policy] = dict(
            by_night=outcomes,
            exact=[k for k, v in expected.items() if v and outcomes.get(k) == [v]],
            conflicts=[k for k, vals in outcomes.items() if len(vals) > 1],
            missing=[k for k, v in expected.items() if v and k not in outcomes],
            absent_control="night thirty" not in outcomes,
        )
    return dict(
        source_turn=19,
        proposal_sequence=194,
        proposed=[[i, e["target_name"], e["relation"]] for i, e in proposed],
        results=arms,
    )


def main():
    from sophia.ingestion.proposal_processor import ENTITY_MATCH_THRESHOLD

    state = json.loads((LOCAL / "state.json").read_text())
    dialogue = [
        json.loads(line)
        for line in Path("../../sophia/logs/copper-cove-3147/dialogue.jsonl")
        .read_text()
        .splitlines()
    ]
    turns = {j["turn"][0].split("request_id=")[1]: i for i, j in enumerate(dialogue, 1)}
    names = {n["uuid"]: n["name"] for n in state["nodes"]}
    report = audit(state, names, turns, ENTITY_MATCH_THRESHOLD)
    report["bell"] = trace(state, names, dialogue)
    Path("identity.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        report["counts"],
        Counter((c["label"], c["decision"]["collision"]) for c in report["cases"]),
    )
    print(report["bell"]["results"])


if __name__ == "__main__":
    main()
