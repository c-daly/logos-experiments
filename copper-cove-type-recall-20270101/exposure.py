"""Trace generation IDs in all retained provider contexts, then check two prompt bodies."""

import json
from datetime import datetime
from pathlib import Path
from statistics import median
from logos_events.language import user_generation

LOCAL = Path(".local")


def inspect(state, dialogue):
    turns = {j["turn"][0].split("request_id=")[1]: i for i, j in enumerate(dialogue, 1)}
    mapped = {}
    for j in state["events"]:
        if j["experience_kind"] == "observation" and j["role"] == "user":
            g = user_generation(
                j["conversation_id"],
                j["request_id"],
                datetime.fromisoformat(j["occurred_at"]),
            )
            mapped[g[:-2]] = turns[j["request_id"]]
    assert len(mapped) == len(turns) == 80
    rows = []
    for j, raw in zip(state["events"], state["receipts"], strict=True):
        if j["role"] != "system" or j["experience_kind"] != "context":
            continue
        rec = json.loads(raw)
        info = json.loads(rec["provenance"])
        assert (
            rec["event_id"] == j["event_id"]
            and info["header"]["request_id"] == j["request_id"]
        )
        metadata = {k: v for path, k, v in info["omitted"] if path == ["payload"]}
        turn = turns[j["request_id"]]
        row = dict(turn=turn)
        for label, key in [
            ("am", "am_context_generation"),
            ("graph", "context_generation"),
        ]:
            g = metadata.get(key)
            if g is None:
                row[label] = None
                continue
            assert g[-2:] in ("00", "01")
            source = mapped[g[:-2]]
            assert source <= turn
            row[label] = source
        if turn in (58, 59):
            event = json.loads((LOCAL / f"context-{j['sequence']}.json").read_text())
            assert event["event_id"] == j["event_id"]
            p = event["content"]["payload"]
            assert (
                p["provider_request_prepared"]
                and p["messages"][-1]["content"] == dialogue[turn - 1]["prompt"]
            )
            for key in ("context_generation", "am_context_generation"):
                assert metadata[key] == p[key]
            text = p["context_message"]["content"]
            assert p["messages"][-2]["content"] == text
            quotes = [
                json.loads(line)
                for line in text.splitlines()
                if line.startswith('{"source": "hermes", "role"')
            ]
            visible = []
            for q in quotes:
                matches = [
                    i
                    for i, r in enumerate(dialogue, 1)
                    if r["prompt" if q["role"] == "user" else "reply"].strip()
                    == q["text"].strip()
                ]
                assert len(matches) == 1 and matches[0] < turn
                visible.append([q["role"], matches[0]])
            row["prepared"] = dict(
                historical_note=any(
                    m["role"] == "user" and m["content"] == dialogue[17]["prompt"]
                    for m in p["messages"][:-2]
                ),
                current_note="Night two, both say yes. Silence."
                in p["messages"][-1]["content"],
                context_contains_night_two="night two" in text.lower(),
                context_contains_outcome_edges=any(
                    k in text for k in ("RINGS_AT", "SILENT_AT")
                ),
                recollections=visible,
                language_decision=p["language_decision_status"],
                messages=len(p["messages"]),
                model=p["model"],
            )
        rows.append(row)
    rows.sort(key=lambda r: r["turn"])
    assert [r["turn"] for r in rows] == list(range(1, 81))
    stats = {}
    for k in ("am", "graph"):
        lags = [r["turn"] - r[k] for r in rows if r[k] is not None]
        stats[k] = dict(
            available=len(lags),
            same_turn=lags.count(0),
            median_lag_turns=median(lags),
            max_lag_turns=max(lags),
            absent=80 - len(lags),
        )
    return dict(stats=stats, turns=rows)


if __name__ == "__main__":
    dialogue = [
        json.loads(line)
        for line in Path("../../sophia/logs/copper-cove-3147/dialogue.jsonl")
        .read_text()
        .splitlines()
    ]
    result = inspect(json.loads((LOCAL / "state.json").read_text()), dialogue)
    print(result["stats"], result["turns"][57:59])
    Path("exposure.json").write_text(json.dumps(result, indent=1) + "\n")
