"""Exploratory quote access with sparse matching and optional parent names."""

import json
import re
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
import numpy as np
from graph import Graph, LOCAL


def words(text):
    return re.findall(r"\w+", text.casefold())


def candidates(dialogue, state, graph):
    events = {j["event_id"]: j for j in state["events"]}
    mentions = defaultdict(set)
    for decision in state["decisions"]:
        j = events[decision["event"]]
        assert j["experience_kind"] == "proposal"
        mentions[j["request_id"], j["role"]].add(decision["uuid"])
    for turn, r in enumerate(dialogue, 1):
        request = r["turn"][0].split("request_id=")[1]
        for role, field in [("user", "prompt"), ("assistant", "reply")]:
            tokens = words(r[field])
            ids = mentions[request, role]
            extra = {
                "words": set(),
                "pairs": set(),
                "hint": set(),
                "typed": set(),
                "shuffled": set(),
            }
            for u in ids:
                if graph.hints[u]:
                    extra["hint"].add(graph.hints[u].casefold())
                if u in graph.specific:
                    for key in ("typed", "shuffled"):
                        extra[key].add(graph.name(getattr(graph, key)[u]).casefold())
            yield [role, turn], set(tokens), set(pairwise(tokens)), extra


def rank(query, corpus, arm):
    tokens = words(query)
    scores = []
    for ref, doc, pairs, extra in corpus:
        score = len(set(tokens) & (doc | extra[arm]))
        if score:
            adjacent = len(set(pairwise(tokens)) & pairs) if arm != "words" else 0
            scores.append(((adjacent, score), ref))
    return [ref for _, ref in sorted(scores, key=lambda p: p[0], reverse=True)[:3]]


def evaluate(query, corpus, targets, arms):
    out = {}
    for arm in arms:
        quotes = rank(query, corpus, arm)
        hit = any(role == "user" and turn in targets for role, turn in quotes)
        out[arm] = dict(quotes=quotes, direct=hit if targets else None)
    return out


def main():
    state = json.loads((LOCAL / "state.json").read_text())
    dialogue = [
        json.loads(line)
        for line in Path("../../sophia/logs/copper-cove-3147/dialogue.jsonl")
        .read_text()
        .splitlines()
    ]
    graph = Graph(state, np.load(LOCAL / "vectors.npy"))
    corpus = list(candidates(dialogue, state, graph))
    assert len(corpus) == 160
    arms = ["words", "pairs", "hint", "typed", "shuffled"]
    queries = json.loads(Path("cases.json").read_text())["prompts"]
    main = {
        name: evaluate(question, corpus, targets, arms)
        for name, question, targets in queries
        if targets is not None
    }
    categories = {
        "beverage": [75],
        "pathway": [11],
        "color": [11, 25, 33, 39],
        "quantity": [51],
        "signal": [33, 34, 35],
        "basalt": [],
        "saxophone": [],
    }
    category = {
        word: evaluate(word, corpus, targets, arms)
        for word, targets in categories.items()
    }
    historical = evaluate(
        dialogue[57]["prompt"], corpus[:114], [18], ["words", "pairs"]
    )
    result = dict(main=main, category=category, original58=historical)
    Path("sources.json").write_text(json.dumps(result, indent=1) + "\n")
    for group in (main, category):
        print({k: sum(bool(row[k]["direct"]) for row in group.values()) for k in arms})
        for name, row in group.items():
            print(
                name,
                [k for k, item in row.items() if item["direct"]],
                row["typed"]["quotes"],
            )
    print(historical)


if __name__ == "__main__":
    main()
