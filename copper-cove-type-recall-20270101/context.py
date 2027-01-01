"""Read recorded prompt assembly to distinguish availability from use."""

import json
import os
from pathlib import Path
from neo4j import GraphDatabase, READ_ACCESS
from sophia.cognition.experience_store import read_chunks

LOCAL = Path(".local")


def capture():
    state = json.loads((LOCAL / "state.json").read_text())
    with GraphDatabase.driver(
        "bolt://127.0.0.1:51667", auth=("neo4j", os.environ["NEO4J_PASSWORD"])
    ) as graph:
        with graph.session(default_access_mode=READ_ACCESS) as s:
            for seq in (529, 540):
                j = state["events"][seq - 1]
                assert (
                    j["sequence"] == seq
                    and j["role"] == "system"
                    and j["experience_kind"] == "context"
                )
                data = s.execute_read(
                    lambda tx: read_chunks(
                        tx, j["life_id"], f"journal:{seq}", "payload", j
                    )
                )
                event = json.loads(json.loads(data)["experience"])
                assert (
                    event["event_id"] == j["event_id"]
                    and event["request_id"] == j["request_id"]
                )
                (LOCAL / f"context-{seq}.json").write_text(json.dumps(event))


if __name__ == "__main__":
    capture()
