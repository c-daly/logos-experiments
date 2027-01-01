# Copper Cove replay protocol, 1 January 2027

Exploratory, one previously inspected dialogue. Both source wording and the
learned groups were visible during case design. No fit, holdout, probability
estimate, new model, chat, model-generated judgment or transfer claim.
The source is the 906-event shutdown checkpoint with 156 subsequent maintenance
events from the recovered life. Use Sophia 0bf76a9 and its installed Cliste.
Fix cases in cases.json before comparing reader outputs. Keep each failure.
Run each deterministic arm once, rerunning only to check or repair the apparatus.

* Replay text associations on both prefixes independently using the same fresh
  question as the last observation. Compare full rankings, same-conversation
  rankings and actually quoted turns. Score direct original speaker evidence
  in returned quotes (user turn numbers in cases.json), never mere mention or
  an assistant paraphrase. Empty lists indicate absent evidence. Null means
  descriptive only. Check an exact phrase as a positive control. Separately
  hide all later turns for a replay of the actual question at turn 58.
* Use one resolved binding at a time for graph recall. Compare eligible
  same-conversation annotation sets before and after. Inspect raw maintenance
  hits. Use actual maintenance cues as positive controls if needed. This
  does not simulate every multi-binding query or proposal.
* Compare Sophia proposal context with identical entity queries over the
  frozen embedding table under broad, learned and reassigned edges. Use
  exact squared L2 and UUID tie order. Include the query item for this check.
  Compare the entire evidence returned. Test the directed graph reader's
  disposition and outcome on requested predicates, with fixed conversation
  and a fresh request. No generated speech is scored.
* Test an explicit alternative reader separate from Sophia. For every member
  of each supplied set predict a different member of that set, using only
  the anchor ID. Do not give the reader the category, answer list, group size,
  or grader. Search all other 357 originals, one answer. Compare nearest
  embedding, most shared name tokens, and nearest direct specific sibling,
  with and without falling back to nearest embedding. Shuffle direct parent
  IDs among specifically placed items within the same original realm
  (Python Random 20270101, sorted IDs), retaining group sizes and coverage.
  Stable ties by UUID. Count exact set hits, wrong names and abstentions.
  Retain results without shared-token matches as a shortcut check. These
  deliberately narrow sets are probes of particular uses. Other valid
  associations outside the chosen set still count as misses.
* For the bell compare incompatible records with their origin, the
  time-ordered speech, the returned quotes and graph decisions. Contrast
  direct first-person reports with an incorrect reconstruction, later
  correction and absent nights. Do not count a tied graph score as truth.
  Improvement requires better access to the specified evidence or a
  changed justified selection. Storage, reader access and answers differ.

## Exploratory controls added during inspection

Before running the peer comparison, include nearest neighbor sharing the
original Hermes hint. Compare strict and fallback variants to direct
siblings under the same budget. Use shared word exclusion before ranking
in the second pass. Keep prompt order, UUID ties and seed fixed.

After seeing the turn 19 proposal and node decisions, trace the four
outcomes with the recorded resolution, a blind name-preserving replay,
and a single intervention separating the merged endpoint. Check both
directions of edge order. Check all recorded reuses for exact name matches
and different names, including different labels co-mentioned within one
proposal. Compare unconditional reuse to abstaining on distinct labels
and to abstaining on conflicting co-mentions. These are counterfactuals
over recorded candidates, not a retrained resolver. Inspect false splits
as well as bad merges. No threshold tuning or population claims.

The live exposure audit reads the stored generation references for all
80 prepared contexts and the actual messages at turns 58 and 59. Generation
lag measures which request produced the context, in turns. It is neither
processing time nor a measure of whether content was relevant.

After inspecting the first speech replay, add a cheaper retrieval control.
Rank all 160 original utterances by the number of distinct overlapping
words, then repeat prioritizing overlapping adjacent word pairs. Break
ties in conversation order and return up to three quotes with some
overlap. No stopword filtering, supervision, embeddings or source
preference. Add one token per direct specific type attached to an
utterance's resolved mentions, or per original hint, comparing shuffled
parents too. Do not insert tokens into word pairs. These alternatives
are standalone source readers, not Sophia. Repeat with the original
question at turn 58 restricted to earlier utterances (lexical controls
only, since the completed hierarchy was unavailable then).

Score the eight existing sourced questions unchanged. Separately inspect
single-word category cues for access to source detail. Use 'beverage'
for the original juice request (75), 'pathway' for the path of stones
(11), 'color' for a named color (11, 25, 33, 39), 'quantity' for the clock
offset (51), and 'signal' for the village warnings or code (33–35).
These are deliberately underspecified. A retrieved turn is evidence
availability only. Include two absent topics ('basalt' and 'saxophone').
Retain wrong hits on both absent full questions and absent single cues.
