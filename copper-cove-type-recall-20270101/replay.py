"""Offline only. Reconstruct exact retained occurrences and call Sophia's readers."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

import torch
from cliste.core import Memory
from sophia.cognition.continuing_memory import (
    ContinuingMemory,
    ASSOCIATION_RECALL_MINIMUM,
)
from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceEncoder,
    ExperienceDecoder,
    RecalledOccurrence,
    vector_rows,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import JournalEntry
from sophia.cognition.graph_bindings import resolved_cue
from sophia.cognition.tensors import content_digest
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator

LOCAL = Path(".local")
CHECKPOINT = Path("../../apollo/.context/recovery/shutdown-3147/memory.pt")
LIFE = "copper-cove-3147"
DIALOGUE = Path("../../sophia/logs") / LIFE / "dialogue.jsonl"
CONVERSATION = "60619ede-3b26-4219-ab09-39b75b0d8a52"


class Offline(ContinuingMemory):
    """No store, lease, thread, service or app. The uncommitted query is read-only."""

    def __init__(self, directory):
        self._life_id = LIFE
        self._lock = RLock()
        self._closed = self._dirty = False
        self._memory = Memory(dim=WIDTH)
        # Replace only the empty allocation. Keep dense storage reclaimable by the OS.
        storage = self._memory._storage.dense
        assert len(storage) == 0
        storage.buf = torch.from_file(
            str(Path(directory) / "rows"),
            shared=True,
            size=100000 * WIDTH,
            dtype=storage.dtype,
        ).reshape(-1, WIDTH)
        self._receipts = {}
        self.query = None

    @property
    def available(self):
        return True

    def _renew_lease(self):
        pass

    def readback(self, receipt):
        if self.query is not None and receipt is self.query.receipt:
            return self.query
        return super().readback(receipt)

    def remember(self, receipt):
        assert receipt.sequence * 2 == len(self._memory)
        assert receipt.whole_digest not in self._receipts
        self._receipts[receipt.whole_digest] = receipt
        self.readback(receipt)  # checks identities, time, material and all cues

    def original(self, state):
        with CHECKPOINT.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == (
                "8bf016ededd78c47538543603aceea538ba49bf31ddd928b3ee1b286419b9237"
            )
        saved = torch.load(
            CHECKPOINT, weights_only=True, map_location="cpu", mmap=True
        )["state"]
        assert len(saved["links"]) == 1812 and saved["dim"] == WIDTH
        for i, slots in enumerate(saved["links"].values(), 1):
            self._memory.observe(saved["vectors"][list(slots)], ticks=int(i % 2 == 0))
            if i % 2 == 0:
                j = state["events"][i // 2 - 1]
                self.remember(
                    self._read_receipt(
                        i // 2, j["event_id"], state["receipts"][i // 2 - 1].encode()
                    )
                )
            if i % 400 == 0:
                print("checked", i // 2)

    def maintenance(self, state):
        for j in state["events"][906:]:
            i = j["sequence"]
            raw = (LOCAL / f"{i}.bin").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == j["payload_digest"]
            entry = JournalEntry(
                i, j["event_id"], raw, state["receipts"][i - 1].encode()
            )
            self.remember(self._replay(self._memory, entry))

    def ask(self, text, sequence):
        request = str(uuid5(NAMESPACE_URL, "copper-replay:" + text))
        observation = Experience(
            life_id=LIFE,
            event_id=request,
            request_id=request,
            conversation_id=CONVERSATION,
            source="hermes",
            kind="observation",
            role="user",
            occurred_at=datetime(2027, 1, 1, 16, tzinfo=UTC),
            content_json=json.dumps({"payload": {"text": text}}),
        )
        encoded = ExperienceEncoder().encode(observation)
        template = next(iter(self._receipts.values()))
        # Only sequence, life, and cues enter the native reader for the new observation.
        receipt = template.model_copy(
            update=dict(
                sequence=sequence, event_id=request, occurred_at=observation.occurred_at
            )
        )
        self.query = RecalledOccurrence(
            receipt, vector_rows(encoded.material), vector_rows(encoded.cues)
        )
        return observation, receipt


def spoken(memory, state, dialogue, phase):
    service = ExperienceCoordinator(memory, ExperienceEncoder(), ExperienceDecoder())
    delivery = ConversationDeliveryCoordinator.__new__(ConversationDeliveryCoordinator)
    delivery._experiences = service
    turns = {r["turn"][0].split("request_id=")[1]: i for i, r in enumerate(dialogue, 1)}
    events = state["events"]
    prompts = json.loads(Path("cases.json").read_text())["prompts"]
    prompts += [
        ["exact18", dialogue[17]["prompt"], [18]],
        ["original58", dialogue[57]["prompt"], [18]],
    ]
    out = {}
    for label, text, targets in prompts:
        if label == "original58":
            receipt = next(
                r
                for r in memory._receipts.values()
                if events[r.sequence - 1]["role"] == "user"
                and events[r.sequence - 1]["experience_kind"] == "observation"
                and turns[events[r.sequence - 1]["request_id"]] == 58
            )
            observation = service.readback(receipt).experience
            assert observation.utterance().strip() == text.strip()
        else:
            observation, receipt = memory.ask(text, len(memory._receipts) + 1)
        ranking = memory.associate(receipt)
        same = service.associate(receipt, conversation_id=CONVERSATION)
        result = delivery._recollection(observation, receipt, same)
        quotes = []
        for quote in result["evidence"]:
            turn = turns[events[quote["sequence"] - 1]["request_id"]]
            role = quote["role"]
            original = dialogue[turn - 1]["prompt" if role == "user" else "reply"]
            assert not quote["truncated"] and quote["text"].strip() == original.strip()
            quotes.append([role, turn])
        expected = [["user", i] for i in targets or []]
        seq = [r.sequence for r in ranking]
        out[label] = dict(
            all_count=len(seq),
            maintenance_hits=sum(i > 906 for i in seq),
            overall_order=content_digest(torch.tensor(seq, dtype=torch.int64)),
            conversation_order=content_digest(
                torch.tensor([r.sequence for r in same], dtype=torch.int64)
            ),
            quotes=quotes,
            direct=any(q in expected for q in quotes) if expected else None,
            target_ranks={
                str(turn): next(
                    (
                        i
                        for i, r in enumerate(same, 1)
                        if events[r.sequence - 1]["experience_kind"] == "observation"
                        and turns[events[r.sequence - 1]["request_id"]] == turn
                    ),
                    None,
                )
                for turn in targets or []
            },
        )
        print(phase, label, quotes, out[label]["target_ranks"])
    return out


def bindings(memory, state, phase):
    nodes = {n["uuid"]: n for n in state["nodes"]}
    ids = state["ids"]
    by_seq = state["events"]
    rows = {}
    for start in range(0, len(ids), 16):
        batch = ids[start : start + 16]
        cues = torch.stack([resolved_cue(nodes[k], k)[2] for k in batch])[:, None, :]
        recalled = memory._memory.recall_many(
            cues, experiences=True, minimum=ASSOCIATION_RECALL_MINIMUM
        )
        for k, answers in zip(batch, recalled, strict=True):
            receipts = [memory._receipts.get(content_digest(a)) for a in answers]
            seq = [r.sequence for r in receipts if r]
            eligible = [
                r.sequence
                for r in receipts
                if r
                and r.in_conversation(CONVERSATION)
                and by_seq[r.sequence - 1]["role"] == "graph_bound_annotation"
            ]
            rows[k] = dict(name=nodes[k]["name"], outer=seq, eligible=eligible)
            if nodes[k]["name"] in ("bell", "red", "sol", "signal", "juice"):
                native = memory.recall(resolved_cue(nodes[k], k)[2][None])
                assert [a.receipt.sequence for a in native] == seq
    print(phase, "binding probes", len(rows))
    return rows


def main():
    torch.set_num_threads(1)
    state = json.loads((LOCAL / "state.json").read_text())
    dialogue = [json.loads(x) for x in DIALOGUE.read_text().splitlines()]
    report = {}
    with TemporaryDirectory(dir=LOCAL) as directory:
        memory = Offline(directory)
        for phase, load in [
            ("original", memory.original),
            ("typed", memory.maintenance),
        ]:
            load(state)
            print("verified", len(memory._receipts))
            report[phase] = dict(
                speech=spoken(memory, state, dialogue, phase),
                bindings=bindings(memory, state, phase),
            )
            (LOCAL / "replay.json").write_text(json.dumps(report))
        # Positive control: retrieve a maintenance record by all of its own literal cues.
        edge = next(
            e
            for e in state["edges"]
            if e["relation"] == "IS_A"
            and report["typed"]["bindings"].get(e["source"], {}).get("name") == "bell"
        )
        eid = str(uuid5(NAMESPACE_URL, "sophia:maintenance:" + edge["uuid"]))
        prior = next(r for r in memory._receipts.values() if r.event_id == eid)
        occurrence = memory.readback(prior)
        retrieved = memory.recall(occurrence.cues)
        report["maintenance_control"] = dict(
            sequence=prior.sequence,
            cues=len(occurrence.cues),
            recovered=any(r.receipt == prior for r in retrieved),
            same_conversation=prior.in_conversation(CONVERSATION),
        )
    Path("replay.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
