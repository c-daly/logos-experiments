# Do the learned types help Copper Cove recall?

[Interactive report](report.html) · [Protocol](protocol.md) · [Cases](cases.json)

Sophia could retrieve a learned parent when explicitly asked for the
`IS_A` relation. Ordinary context and speech recall showed no gain in the
tested paths. A separate reader did use the groups to find related items
and their sources. The strongest lead for the bell was an earlier identity
error, followed by a separate failure to use available evidence.

This retrospective replay used a single previously inspected 80-turn
fictional dialogue. Its turns, questions, groups and anchors share evidence.
Counts describe this case. No new model answers were generated.

## What happened to the bell

The original account on turns 17 and 18 gives ringing, silence, ringing,
silence. The assistant's turn 19 narrative and Hermes proposal agreed on
all four outcomes. The proposal's zero-based edges 9 and 10 were
`SILENT_AT night two` and `RINGS_AT night three`. Sophia's recorded node
decisions gave both names the same UUID, in both proposals on turn 18
and again on turn 19. Squared L2 distances of 0.3814–0.3816 passed the
0.50 reuse threshold. Both resulting assertions scored 0.9.

| Replay of the four proposed edges | Exact nights | Conflict | Missing |
| --- | ---: | --- | --- |
| Stored decisions | 2/4 | Two | Three |
| Separate only night three | 4/4 | None | None |
| Keep different names separate | 4/4 | None | None |
| Separate different names competing for one ID in a proposal | 4/4 | None | None |

These are [edge resolution results](identity.json) using temporary local
identities. Reversing edge order preserved the results. Night thirty stayed
absent. This isolates the collision in this proposal. It says nothing about
an end-to-end repair to existing memories.

Of 392 reuses, 351 had identical names and 41 differed. Identical names
alone do not prove identity. A retrospective check labeled 19 of the
41 clearly distinct and four plausible aliases, leaving 18 unrated.
The same-proposal check would defer 14, including ten distinct and four
unrated. It preserved the four labeled aliases but missed nine distinct
cases, including Mara and her mother. Preserving every distinct name
would also split the four aliases. A future test should keep ambiguous
mentions separable, use repeated evidence for identity, and measure
false splits on new stories with genuine aliases.

## What reached the original reply

The [generation audit](exposure.json) links retained context generations
to their originating requests. The opening turn had no previous context.
On the other 79, median lag was five turns for associative memory and
18 for graph context, with maxima of 15 and 38. These are distances
between requests, not elapsed processing times. A context can legitimately
refer to an older request.

The saved provider request on turn 58 contained the correct turn 18 note
in its history. Its graph context came from turn 28 and its associative
context from turn 46, quoting turns 5, 9 and 36. Neither contradictory
edge appeared in the inserted context. The explicit language decision
path was disabled. The reply reversed prediction and observation.
Turn 59 supplied the note again in the current question, with the same
three recalled quotes, and got the labels right. This contrast cannot
identify which part of the new prompt helped. It rules out a missing
history entry and direct quotation of the two graph edges as explanations
of the original error.

## What the existing readers can use

* [Associative memory](replay.json). The type changes were retrievable.
  Single-node probes for the 358 original items returned 709 outer
  matches before maintenance and 875 afterward. The additional 166
  matches covered 139 distinct maintenance events across 127 queries.
  The bell alone went from 29 to 30, gaining its placement at sequence
  958. A positive control recalled that event from its six cues. It
  belongs to a maintenance conversation and has the maintenance role.
  Applying the current conversation and graph-annotation conditions left
  exactly the same 709 matches in the same order. Counts include repeated
  retrieval across probes. The test used Cliste batched recall with
  checks against Sophia's single-query path, then applied eligibility
  before further graph validation. It does not cover every joint cue.
* [Graph](graph.json). For each of 358 stored embeddings, run Sophia's
  proposal context assembly over the fixed original table. Exact squared
  L2 substitutes for the live approximate search. The broad, learned and
  shuffled conditions returned identical contexts across all 358 probes.
  Embeddings, nodes, original hints and prompt inputs were held fixed.
  The context path reads matching node properties without traversing
  parent links.
* With an already grounded anchor and predicate, Sophia's directed
  selector returned `bell → signal` and `red → color` with learned parents,
  `entity` for both in the broad case and `person` and `quantity` after
  reassignment. It reports a retained relationship, including erroneous
  ones. The assistant-derived bell records were excluded as imagined.
  `SILENT_AT` had no eligible support. `RINGS_AT` had two eligible
  targets, dusk and silence, and the selector abstained. The latter target
  came from a separate extraction of a forecast and an outcome on turn 22.
  A deliberately absent predicate also yielded abstention.
* [Speech](replay.json). Across 15 fresh probes, an exact wording control
  and a replay of turn 58 with its original time cutoff, all three quoted
  turns stayed the same before and after maintenance. Fourteen of the
  15 fresh questions matched at least one maintenance event before the
  conversation filter. The top three
  included the requested original speaker evidence on 3/8 sourced
  questions. None of three night-two paraphrases reached the note or its
  correction. One did retrieve the assistant's accurate paraphrase from
  turn 18. Repeating the original note exactly retrieved it first. Both
  absent-topic questions still returned incidental quotes. These are
  unverified recollections, not decisions to assert those quotes as facts.
* In the historical turn 58 replay the original note ranked 92nd, with
  three assistant replies at the top. This tests the ranking had delivery
  caught up. The provider actually received earlier context as detailed above.

Hermes can also use the catalog as optional extraction hints. The replay
holds extraction fixed and does not measure future vocabulary changes,
spontaneous intent selection, new model responses or long-term learning.

## Could another reader benefit?

In the [peer comparison](graph.json), each reader gets the anchor and one
guess among 357 other original items. Each test set defines particular
acceptable names. Alternative associations can be meaningful even when
scored as misses. Parent or hint restrictions fall back to the nearest
embedding when there is no peer, except in the strict arm.

| Ranking | Hits out of 38 | With word overlap excluded |
| --- | ---: | ---: |
| Nearest embedding | 14 | 14 |
| Learned parent, strict | 17 | 17 |
| Learned parent with fallback | 20 | 21 |
| Shuffled parent with fallback | 7 | 8 |
| Original Hermes hint with fallback | 28 | 28 |

The learned fallback improved seven anchors and lost one relative to
embeddings. For example, Jo retrieved Sol instead of “hum.” “Second boat”
retrieved “another port” because its learned parent was location. Twelve
anchors lacked any specific peer. Among 25 anchors with at least two
such candidates, learned groups yielded 17 hits and hints 18. The breadth
of the original hints matters. They are supplied semantic information.

A [separate source reader](sources.json) added parent names to the words
indexed for each utterance. It found the designated original utterance
on four of five handpicked single-word category cues, compared with two
for original hints, one for shuffled memberships and zero for literal
matching. “Beverage” retrieved the juice request and “pathway” the stones.
“Signal” missed the selected codebook evidence. Neither absent single-word
cue returned an utterance. On the eight sourced questions every sparse
variant scored 3/8, the same as Sophia. These controls were added after
inspection and do not establish transfer.

## Reproduction and boundaries

The portable checks read the recorded case results without a running stack.

```sh
python3 -m unittest -v test_evidence
python3 report.py
```

Full replay uses a private local snapshot. The original journal, messages,
dense rows and credentials are excluded from version control. Source
revisions were Sophia 0bf76a9, Hermes c9b1f6e and Foundry da8e181.
The replay used Python 3.12.14, logos-foundry 0.7.7, cliste-core and
cliste-codecs 0.3.1, Torch 2.8.0+cpu, NumPy 1.26.4, Neo4j driver 6.0.3
and pymilvus 2.5.18. From this directory in the isolated sibling layout,
with the read credentials already in the environment, run the following.

```sh
umask 077
mkdir -p .local
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OTEL_SDK_DISABLED=true PYTHON_DOTENV_DISABLED=true
py=../../sophia/.venv/bin/python
"$py" capture.py
"$py" context.py
for task in exposure graph identity sources replay report
do
    "$py" "$task.py"
done
```

Only the capture and context scripts read the local recovered services.
Capture checks graph topology, all current placements, original embedding
digest, journal sequence and receipt digests. Replay checks the private
906-entry shutdown checkpoint and reconstructs each occurrence from the
retained rows. It appends the 156 verified maintenance entries in offline
memory, validating vectors, clocks and receipts. A disk-backed allocation
bounds resident memory. It never claims a live lease. The synthetic
questions provide a fresh sequence and actual text cues without appending
them. The graph adapter supplies the confirmed endpoints to Sophia's
capture and outcome functions, checking source material against retained
receipts where provenance is required. It bypasses intent detection and
journal writes. An initial graph harness omitted its prior-record reader
and stopped before scoring. The corrected run reads verified source
events. No graph, Cliste, Hermes or Sophia source changes were needed.
