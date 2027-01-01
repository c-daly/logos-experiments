"""Run fixed-input graph readers and a separate one-neighbor diagnostic."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sophia.cognition.directed_relation_selection import DirectedRelationSelector
from sophia.cognition.experience import AdmissionReceipt, EncodedExperience, vector_rows
from sophia.cognition.tensors import content_digest
from sophia.ingestion.proposal_processor import ProposalProcessor

LOCAL = Path(".local")
REALMS = ("entity", "concept", "process")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Graph:
    def __init__(self, state, vectors):
        self.state = state
        self.nodes = {n["uuid"]: n for n in state["nodes"]}
        self.ids = state["ids"]
        self.index = {u: i for i, u in enumerate(self.ids)}
        self.named = {self.name(u): u for u in self.ids}
        assert len(self.named) == len(self.ids) == 358
        self.roots = {
            n["name"]: u
            for u, n in self.nodes.items()
            if n["type"] == "type_definition" and n["name"] in REALMS
        }
        self.broad = {u: self.roots[self.nodes[u]["type"]] for u in self.ids}
        self.typed = {u: state["parents"][u] for u in self.ids}
        self.specific = {
            u for u, p in self.typed.items() if p not in self.roots.values()
        }
        assert len(self.specific) == 126
        self.shuffled = dict(self.typed)
        rng = random.Random(20270101)
        for root in sorted(self.roots.values()):
            items = sorted(u for u in self.specific if self.broad[u] == root)
            parents = [self.typed[u] for u in items]
            rng.shuffle(parents)
            self.shuffled.update(zip(items, parents))
        assert Counter(self.typed.values()) == Counter(self.shuffled.values())
        self.vectors = vectors
        self.edges = state["edges"]
        self.hints = {
            u: self.nodes[u]["properties"].get("hermes_type_hint") for u in self.ids
        }

    def name(self, u):
        return self.nodes[u]["name"]

    def search_similar(self, node_type, query_embedding, top_k):
        if node_type != "Entity":
            return []
        d = np.sum(
            (self.vectors - np.asarray(query_embedding, dtype=np.float32)) ** 2, axis=1
        )
        return [
            dict(uuid=self.ids[i], score=float(d[i]))
            for i in np.argsort(d, kind="stable")[:top_k]
        ]

    def get_nodes_batch(self, ids):
        return [self.nodes[u] for u in ids]

    def query(self, anchor, relation, direction):
        assert direction == "outgoing"

        def endpoint(u):
            return dict(uuid=u, name=self.name(u), labels=["Node"])

        rows = []
        for edge in self.edges:
            if edge["source"] != anchor or edge["relation"] != relation:
                continue
            e = edge.copy()
            if relation == "IS_A":
                e["target"] = self.current[anchor]
            rows.append(
                dict(
                    anchor=anchor,
                    properties=e,
                    sources=[endpoint(anchor)],
                    targets=[endpoint(e["target"])],
                )
            )
        return rows or [dict(anchor=anchor, properties=None, sources=[], targets=[])]

    def prior(self, event):
        j = next(e for e in self.state["events"] if e["event_id"] == event)
        i = j["sequence"]
        data = (LOCAL / f"{i}.bin").read_bytes()
        assert hashlib.sha256(data).hexdigest() == j["payload_digest"]
        receipt = AdmissionReceipt.model_validate_json(self.state["receipts"][i - 1])
        encoded = EncodedExperience.from_bytes(data)
        assert encoded.experience.event_id == event == receipt.event_id
        assert encoded.experience.source_digest() == receipt.source_digest
        assert encoded.verified_provenance() == receipt.provenance
        assert (
            content_digest(vector_rows(encoded.material))
            == receipt.material_members_digest
        )
        return encoded.experience, receipt

    def native(self, cases, basis):
        # No constructor side effects, no database or journal writes. Only read/decide.
        processor = ProposalProcessor.__new__(ProposalProcessor)
        processor._hcg = processor._milvus = self
        reader = DirectedRelationSelector.__new__(DirectedRelationSelector)
        reader._query = self.query
        reader._read = self.prior
        contexts = {}
        decisions = {}
        for label, parents in [
            ("typed", self.typed),
            ("broad", self.broad),
            ("shuffled", self.shuffled),
        ]:
            self.current = parents
            contexts[label] = {}
            for u, v in zip(self.ids, self.vectors, strict=True):
                ctx = processor._initial_context(
                    {"document_embedding": {"embedding": v.tolist()}}, strict=True
                )
                assert len(ctx["relevant_context"]) == 5
                assert ctx["relevant_context"][0]["node_uuid"] == u
                contexts[label][u] = digest(ctx)
            decisions[label] = {}
            for name, predicate in cases:
                snapshot = reader._capture(
                    self.named[name],
                    predicate,
                    "outgoing",
                    "60619ede-3b26-4219-ab09-39b75b0d8a52",
                    "replay",
                    "replay",
                    basis,
                )
                act = reader._outcome(snapshot, basis).act
                decisions[label][name + " " + predicate] = dict(
                    status=snapshot.status,
                    records=[[r.object.label, r.disposition] for r in snapshot.records],
                    decision=type(act).__name__,
                    reason=getattr(act, "reason", None),
                    answers=[c.object.label for c in getattr(act, "claims", ())],
                )
        return dict(
            context_hashes={a: digest(d) for a, d in contexts.items()},
            changed={
                a: [self.name(u) for u in self.ids if d[u] != contexts["typed"][u]]
                for a, d in contexts.items()
            },
            decisions=decisions,
        )

    def predict(self, u, exclude_overlap):
        # Never pass category, answers or the prompt wording here.
        words = set(re.findall(r"\w+", self.name(u)))
        common = {
            v: len(words.intersection(re.findall(r"\w+", self.name(v))))
            for v in self.ids
        }
        pool = [
            v for v in self.ids if v != u and (not exclude_overlap or not common[v])
        ]
        d = np.sum((self.vectors - self.vectors[self.index[u]]) ** 2, axis=1)
        pool.sort(key=lambda v: (d[self.index[v]], v))
        lexical = min(pool, key=lambda v: (-common[v], v))
        answers = dict(vector=pool[0], lexical=lexical if common[lexical] else None)
        sizes = {"all": len(pool)}
        for label, parents in [
            ("hint", self.hints),
            ("typed", self.typed),
            ("shuffled", self.shuffled),
        ]:
            group = [
                v
                for v in pool
                if parents[v] == parents[u]
                and (bool(parents[u]) if label == "hint" else u in self.specific)
            ]
            sizes[label] = len(group)
            answers[label] = group[0] if group else None
            answers[label + "_fallback"] = group[0] if group else pool[0]
        return dict(
            pool=sizes,
            choices={k: self.name(v) if v else None for k, v in answers.items()},
        )

    def peers(self, sets, exclude_overlap):
        cases = []
        for category, answers in sets.items():
            for name in answers:
                u = self.named[name]
                row = self.predict(u, exclude_overlap)
                row.update(
                    anchor=name,
                    category=category,
                    hint=self.hints[u],
                    parent=self.name(self.typed[u]),
                )
                row["score"] = {
                    k: "abstain" if v is None else "hit" if v in answers else "miss"
                    for k, v in row["choices"].items()
                }
                cases.append(row)
        return dict(
            cases=cases,
            counts={
                key: dict(Counter(r["score"][key] for r in cases))
                for key in cases[0]["score"]
            },
        )


def main():
    state = json.loads((LOCAL / "state.json").read_text())
    graph = Graph(state, np.load(LOCAL / "vectors.npy"))
    cases = json.loads(Path("cases.json").read_text())
    basis = AdmissionReceipt.model_validate_json(state["receipts"][-1])
    report = dict(
        native=graph.native(cases["evidence_checks"], basis),
        peers=graph.peers(cases["peer_sets"], False),
        disjoint=graph.peers(cases["peer_sets"], True),
    )
    Path("graph.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["native"]["context_hashes"], report["native"]["decisions"]["typed"])
    print(report["peers"]["counts"], report["disjoint"]["counts"])


if __name__ == "__main__":
    main()
