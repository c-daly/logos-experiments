"""Read the quiescent recovered life. Never start an application or claim a lease."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from neo4j import GraphDatabase, READ_ACCESS
from pymilvus import Collection, connections, utility
from sophia.cognition.experience_store import read_chunks
from sophia.hcg_client import HCGClient
from sophia.ingestion.proposal_processing_store import _decode

LIFE = "copper-cove-3147"
CACHE = Path(".local")
SOURCE = Path("../../sophia/logs")


def check(session):
    r = session.run(
        "MATCH (n:SophiaMemoryLife {life_id:$life}) RETURN n.admitted_sequence, n.completed_sequence",
        life=LIFE,
    ).single(strict=True)
    assert tuple(r.values()) == (1062, 1062)


def collect(session):
    check(session)
    raw = session.run("MATCH (n:Node) RETURN properties(n) ORDER BY n.uuid").value()
    edges = [n for n in raw if n.get("relation")]
    assert len(edges) == 813
    topology = session.run(
        "MATCH (s:Node)<-[:FROM]-(e:Node)-[:TO]->(t:Node) WHERE e.relation IS NOT NULL "
        "RETURN e.uuid AS id,s.uuid AS src,t.uuid AS dst"
    ).data()
    assert sorted((e["uuid"], e["source"], e["target"]) for e in edges) == sorted(
        (r["id"], r["src"], r["dst"]) for r in topology
    )
    ids = [n["uuid"] for n in raw if not n.get("relation")]
    client = HCGClient.__new__(HCGClient)
    client._execute_read = lambda q, p: session.run(q, p).data()
    nodes = client.get_nodes_batch(ids)
    parents = client.get_unique_is_a_parents(ids)
    source = json.loads((SOURCE / "copper-cove-3167/verified-edges.json").read_text())
    assert len(source) == 358 and all(parents[r["id"]] == r["target"] for r in source)
    events = session.run(
        "MATCH (j:SophiaExperienceJournal {life_id:$life}) RETURN properties(j) ORDER BY j.sequence",
        life=LIFE,
    ).value()
    assert [j["sequence"] for j in events] == list(range(1, 1063))
    assert all(j["role"] == "graph_maintenance" for j in events[906:])
    rows = session.run(
        "MATCH (c:SophiaMemoryChunk {life_id:$life,kind:'receipt'}) "
        "WHERE c.record_key STARTS WITH 'journal:' RETURN c.record_key,c.position,c.data",
        life=LIFE,
    )
    receipts = {}
    for key, pos, data in rows:
        i = int(key.split(":")[1])
        assert pos == 0 and i not in receipts
        assert hashlib.sha256(data).hexdigest() == events[i - 1]["receipt_digest"]
        receipts[i] = data.decode()
    assert len(receipts) == len(events)
    # Inspect the stored proposal and the source utterance separately from the reader.
    requests = {events[i - 1]["request_id"] for i in (163, 184, 205)}
    for j in events[:906]:
        if j["request_id"] not in requests or j["role"] not in (
            "user",
            "assistant",
            "graph_annotation",
        ):
            continue
        i = j["sequence"]
        payload = session.execute_read(
            lambda tx: read_chunks(tx, LIFE, f"journal:{i}", "payload", j)
        )
        (CACHE / f"{i}.bin").write_bytes(payload)
    for j in events[906:]:
        i = j["sequence"]
        payload = session.execute_read(
            lambda tx: read_chunks(tx, LIFE, f"journal:{i}", "payload", j)
        )
        (CACHE / f"{i}.bin").write_bytes(payload)
    check(session)
    decisions = session.run(
        "MATCH (p:SophiaProposalStep {life_id:$life}) WHERE p.step STARTS WITH 'node:' "
        "RETURN p.processing_id,p.step,p.value,p.digest ORDER BY p.processing_id,p.step",
        life=LIFE,
    )
    resolved = []
    for process, step, value, digest in decisions:
        d = _decode(value, digest)
        if d.get("action") not in {"create", "reuse", "skip"}:
            continue
        resolved.append(
            dict(
                event=process,
                step=step,
                **{k: d.get(k) for k in ("name", "uuid", "action", "inspection")},
            )
        )
    return dict(
        nodes=nodes,
        parents=parents,
        edges=edges,
        events=events,
        decisions=resolved,
        receipts=[receipts[i] for i in sorted(receipts)],
    )


def main():
    CACHE.mkdir(mode=0o700, exist_ok=True)
    with GraphDatabase.driver(
        "bolt://127.0.0.1:51667", auth=("neo4j", os.environ["NEO4J_PASSWORD"])
    ) as db:
        with db.session(default_access_mode=READ_ACCESS) as s:
            state = collect(s)
    print("Graph and journal verified")
    connections.connect(alias="recovery", host="127.0.0.1", port=51668, timeout=10)
    name = "hcg_entity_embeddings"
    assert utility.load_state(name, using="recovery").name == "Loaded"
    c = Collection(name, using="recovery")
    result = c.query(
        expr='uuid != ""',
        output_fields=["uuid", "embedding_model", "embedding"],
        consistency_level="Strong",
        timeout=60,
    )
    rows = sorted(
        [
            dict(
                uuid=r["uuid"],
                model=r["embedding_model"],
                embedding=np.asarray(r["embedding"], dtype=np.float32).tolist(),
            )
            for r in result
        ],
        key=lambda r: r["uuid"],
    )
    baseline = json.loads((SOURCE / LIFE / "types/clone.json").read_text())
    assert len(rows) == 358
    assert (
        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        == baseline["vector_digest"]
    )
    state["ids"] = [r["uuid"] for r in rows]
    np.save(
        CACHE / "vectors.npy",
        np.asarray([r["embedding"] for r in rows], dtype=np.float32),
    )
    (CACHE / "state.json").write_text(json.dumps(state, default=str))
    print("Original embeddings verified", len(rows))


if __name__ == "__main__":
    main()
