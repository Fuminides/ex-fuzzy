# ferl

Status: complete (2026-12-13). 27 findings, FERL-01 to FERL-27. Sections are in order of expected impact; the IDs
are the order in which the findings were written and are kept stable, so they do not run in sequence.

All four files were read in full. Everything measured was run through `speedup/bgpy` with the scripts in
`speedup/profiles/ferl_*.py`. The efficiency cores were shared with the other auditors: wall time of the same run
moved by up to 3x, so shares and CPU-time ratios are given, all "efficiency cores, provisional".

Where a fit spends its time (shares of fit time, inclusive timers of `profiles/ferl_profile.py`):

| Setting | Data | Where the time goes |
| --- | --- | --- |
| fixed/cci | synthetic 4000 x 150, 2 classes, 24 nodes | `_node_cci_checks` 99.1%: 300 node scans for 24 nodes (every node is rescanned at every iteration), 70,336 candidates. Per candidate: `compute_fuzzy_purity` 33.2%, vote argmax 23.8%, `_class_probabilities` 16.9%, `_split_cci` 15.9% (of it `_macro_f1` 7.6%), majority 5.7%. The three tree predictions per iteration: 1% |
| fixed/cci | MIC, 905 x 128, 8 classes, 26 iterations | scans 99.5% (351 scans, 117,036 candidates): purity 26.4%, class distribution 25.6%, votes 22.2%, `_split_cci` 15.2%, majority 4.3%. 42.1% of the candidates have total membership 0 |
| fixed/cci | hiva_agnostic, 2050 x 1617, 3 classes, default configuration, first 75 s | scans 96%: 3,105 candidates per node scan; `np.sum` 21.3% (13.8 calls per candidate), `np.unique` 13.0%, vote argmax 21.3%, class distribution 13.2%; the scan's own Python loop 4.3% |
| learned/cci | synthetic 20,000 x 30, 7 nodes | `_learned_cci_candidates` 99.2%; the bootstrap of the ramp width is about 95% of the fit: `_learned_best_cut` 48.1% (3,750 of its 3,900 calls are bootstrap replicates; the mergesort alone is 18%), `Generator.choice(p=)` 32.4%, the gathers `xfm[idx]`, `ym[idx]` and `np.ones` about 15%. Scoring the two ramp directions: under 5% |
| learned/cci | MIC, 905 x 128 | `_learned_best_cut` 47.6%, `choice` 27.9%, scoring about 8% |
| learned/cci | hiva_agnostic, first 70 s (still in the root scan) | `choice` 38.8%, `_learned_best_cut` 38.3%, partitions and the unused membership table 2.9% |
| fixed/gini | hiva_agnostic, 60 iterations | `_node_purity_checks` 94.8% (119 scans for 60 splits; 284 us per feature per scan at n = 2050), `construct_partitions` 2.7%, `_split_node` 0.9% |
| fixed/gini | synthetic 20,000 x 20, 52 nodes | `_node_purity_checks` 50.8%, dead `predict_with_path` 45.6% |
| fixed/gini | synthetic 60,000 x 40 (split sampling on), 43 iterations | dead `predict_with_path` on all rows 52.1%, `_node_purity_checks` 40.2% (of it 19% re-evaluating memberships of the sample) |

The two questions of the assignment:
- **learned/cci, 250 s on APSFailure.** About 95% is the bootstrap of the ramp width: per node, per feature, 25
  replicates, each a weighted draw (a binary search of n uniforms in a cdf rebuilt per call), two fancy gathers, a
  mergesort and cumulative sums over the node's rows. The rows of a tree level add up to n or more, so every level
  costs about `170 x 26` sorts of 40,533 values. FERL-04 removes the sort and the gathers exactly; FERL-05 and
  FERL-06 go further.
- **fixed/cci on wide data.** The fit is `O(iterations x nodes x d x terms)` candidate evaluations because every
  node is rescanned at every iteration, with about 25 NumPy calls per candidate, half or more of which recompute
  values that never change for a node (purity, class distribution, majority: 51-56% of the fit). FERL-02, FERL-03
  and FERL-25 remove this exactly: on MIC 30.8 s -> 5.0-6.3 s CPU (efficiency cores, provisional) with the identical tree.

Which remaining loops need a compiled kernel, and which NumPy fixes: NumPy is enough for FERL-01, 02, 03, 04, 07, 09,
10, 11, 13, 14, 15, 25 and 27. A compiled kernel is needed only for (1) mapping the bootstrap's uniforms to rows
without a binary search per draw (FERL-05), (2) one fused pass per candidate over the node's rows that returns the
count changes without the `(rows, K)` temporary (FERL-20), and (3) class sums in NumPy's pairwise order without the
gather (FERL-20, risky).

## ex_fuzzy/ferl.py (3369 lines)

Checked: all six categories. Read in full: every function of the file, among them `_weighted_gini_index`,
`_cci_from_codes`, `compute_fuzzy_purity`, `_learned_best_cut`, `LearnedRampSet`, `fit`, `_build_root`,
`_node_purity_checks`, `_get_best_node_split`, `_build_cci_context`, `_split_cci`, `_candidate_vote_codes`,
`_node_cci_checks`, `_learned_cci_candidates`, `_get_best_node_split_cci`, `_split_node`, `_split_node_learned`,
`_expand_multiway`, `_build_tree`, `_majority_class`, `_class_probabilities`, `_get_best_possible_coverage`, `predict`,
`predict_proba`, `node_activation_matrix`, `predict_ds`, `_predict_all_nodes`, `_predict_proba_all_nodes`, the leaf
helpers and the pruning functions. Also read, for the claims below: `fuzzy_sets.trapezoidal_membership`,
`_fitness._macro_f1`, `rule_import.import_ferl`, `_evidence.combine_evidence` (what it does with `firing`).

Hot paths: per iteration of `_build_tree`, three whole-tree predictions (two of them unused) and one split search. The
search is, for fixed/cci, every node x every legal (feature, fuzzy set) with about 12 passes over the n rows each; for
learned/cci, the two new nodes x every feature x 26 sorts of the node's rows; for fixed/gini, the two changed nodes x
every feature with about 5 passes over terms x n.

### FERL-02: fixed/cci recomputes, for every node at every iteration, candidate values that never change
- Where: ferl.py:1088-1139 `_node_cci_checks` (1093 product, 1096 coverage, 1100 majority, 1105 class distribution,
  1114 purity), reached for every node from ferl.py:1303-1308 `_get_best_node_split_cci`
- Now: a candidate (node, feature, fuzzy set) has four values that depend only on the node's stored membership, which
  is fixed once the node exists: coverage, majority class, class distribution and Gini purity. Only its CCI depends on
  the tree's current votes. All five are recomputed for all nodes at every iteration: `O(iterations x nodes x d x
  terms)` candidates, each with `np.unique(y)`, `2K` boolean masks over y and 12-14 `np.sum` calls.
- Change: keep, per node, the four static values of each scanned candidate (a dict or four arrays over the flat
  candidate index; `K + 3` numbers per candidate). A later scan of the node reads them and computes only the product
  `membership x existing`, the vote argmax and the CCI. Not when splits are sampled (`sample_indices is not None`): the
  sample changes per iteration. `tree_rules <= 3` only sets the starting `best_cci`, so the selection loop runs
  unchanged over the cached values.
- Class: bit-identical. The cached numbers are the ones the same code would recompute from the same arrays.
- Evidence: measured. `bgpy ferl_cci_static_cache.py MIC 20 3 14 0 <variant>` (variant 0 = library, 1 = this finding
  with FERL-25's shortcut for the votes): 30.8 s -> 9.0 s CPU (3.4x, efficiency cores, provisional), same hash of tree
  and `predict_proba`; 7,427 of 117,036 candidate evaluations needed the static values (6.3%). On
  `synth:2000:60:3 12 3 14 0`: 9.6 / 8.4 s -> 4.2 / 6.0 s CPU (two runs each), same hash, 1,486 of 20,056 (7%).
- Matters when: every fixed/cci fit with more than a few nodes; the default `exfuzzy-ferl` configuration and all
  `fixed/cci` configurations of its search. The saving grows with the number of iterations.
- Effort / risk: M; the cache must go with the node (pruning, refit) and be bypassed under sampling.
- Verify: tree + `predict_proba` hashes of variant 0 against the new code on the 38 tasks' default configuration; time
  a 60-rule fixed/cci fit on `splice` and `MIC`.

### FERL-04: learned/cci bootstraps every feature of every node with 25 sorts; an exact count form needs none
- Where: ferl.py:1229-1238 `_learned_cci_candidates` (1232 `self._rng.choice(n_eff, n_eff, p=pwm)`, 1233
  `_learned_best_cut(xfm[idx], ym[idx], np.ones(n_eff), 1.0, float(n_eff))`), ferl.py:336-339 `_learned_best_cut`
- Now: per node, per feature with a valid cut, `learned_n_boot` (25) replicates. Each: `choice` validates `p`, builds
  its cdf and binary-searches n_eff uniforms; two fancy gathers (`xfm[idx]`, the `(n_eff, K)` one-hot `ym[idx]`); an
  `np.ones`; a mergesort argsort; `x[order]`, `y_oh[order] * w[order, None]`, two cumulative sums. Cost per node
  `d x 25 x O(n_eff log n_eff)`.
- Change: three exact steps.
  (a) Build `cdf = pwm.cumsum(); cdf /= cdf[-1]` once per node and draw with
  `idx = cdf.searchsorted(self._rng.random(n_eff), side='right')`: the same indices and the same generator state as
  `choice(n_eff, n_eff, p=pwm)`, without `d x 25` validations and cumulative sums.
  (b) Once per (node, feature), from the argsort the node's own cut already needs: `run_id` = rank of each row's value
  among the distinct values, `cell = run_id * K + y_code`. Per replicate: `counts = np.bincount(cell[idx],
  minlength=m * K).reshape(m, K)`, drop the values with no row, cumulative class counts over the remaining distinct
  values, then the same gain formula and argmax as `_learned_best_cut`; threshold = midpoint of the two neighbouring
  present values. No sort and no gather of x or of the one-hot matrix; for a feature with m distinct values the work
  after the bincount is `O(m K)` (a binary column: two rows).
  (c) The node's own argsort per feature can come from one argsort per feature per fit, filtered to the node's rows
  (a stable sort of a subset is the stably sorted whole filtered to it); worth it only for large nodes.
- Class: bit-identical. (a): `Generator.choice` with `p` and replacement does exactly this. (b): the resample has unit
  weights, so every cumulative class count and `Wl` is an integer, exact in any order; the candidates are the same
  distinct-value boundaries in the same ascending order, and the gain formula sees the same floats, so the same first
  maximum and the same midpoint.
- Evidence: measured. `bgpy ferl_bootstrap_exact.py`: (a) 100/100 draws equal, with the same next random number; (b)
  6,480/6,480 thresholds equal (`==`, 802 of them "no cut") over continuous, binary, few-valued, tied and
  near-constant features, 2/3/8 classes, n = 4 to 5,000. One replicate: 28.6 -> 16.2 ms at n = 20,000 continuous
  (1.8x), 16.6 -> 8.8 ms binary (1.9x), 2.36 -> 1.45 ms at n = 2,000 continuous (1.6x), 1.74 -> 0.76 ms binary (2.3x);
  efficiency cores, provisional. Share of the bootstrap in a learned/cci fit: about 95% on 20,000 x 30, 88% on MIC.
  (c) is code reading only.
- Matters when: every learned/cci fit; the 250 s APSFailure fit and the tasks with 170+ features.
- Effort / risk: M; the replicate count and the order of features must stay as they are or the random stream moves.
- Verify: whole fits with fixed seeds give the same `learned_center`, `learned_h` and trees on `splice`, `MIC` and a
  binary-heavy task; time a learned/cci fit.

### FERL-03: the CCI of a candidate is scored on all n rows, and the baseline macro F1 once per candidate
- Where: ferl.py:1106-1107 `_node_cci_checks`, ferl.py:1006-1007 `_candidate_vote_codes`, ferl.py:172-185
  `_cci_from_codes` (line 181: `before`)
- Now: per candidate, an `(n, K)` temporary `base_votes + membership[:, None] * probabilities`, an argmax over it, a
  comparison with the baseline codes over n rows, and `_macro_f1` twice: once for the baseline (`before`, the same
  number for every candidate of the scan) and once for the candidate.
- Change: (a) per node, keep `rows = np.flatnonzero(existing_membership > 0)`; per scan gather `base_votes[rows]`,
  `y_codes[rows]`, `base_codes[rows]` once; per candidate compute the product, the votes and the argmax on those rows
  only and count the changed predictions there. Where the node's membership is 0 the candidate adds `0 * p = 0` to the
  votes, so the argmax cannot change. (b) compute `before` once in `_build_cci_context` and pass it.
- Class: bit-identical. Every retained row goes through the same elementwise operations; the counts are integers.
  (Restricting the class sums of the static part to the support would not be: FERL-12.)
- Evidence: measured. `bgpy ferl_cci_static_cache.py MIC 20 3 14 0 2` (FERL-02 plus this): 30.8 s -> 5.0 / 6.3 s CPU
  (two runs; 9.0 s with FERL-02 alone), same hash; the candidates were scored on 19% of `n x candidates` rows. On
  `synth:2000:60:3`: 9.6 / 8.4 s -> 2.5 / 4.8 s, same hash, 43% of the rows. `_macro_f1` is 7.6-12.2% of a fixed/cci
  fit, half of it the baseline.
- Matters when: fixed/cci, more the deeper the tree and the sparser the features; also the two-direction scoring of
  learned/cci (ferl.py:1252-1253), where it is under 5% of the fit.
- Effort / risk: S-M; the support test must be `> 0`, not a tolerance.
- Verify: as FERL-02; plus a test with a node whose membership is exactly 0 on most rows.

### FERL-01: `_build_tree` predicts the whole training set at every iteration and discards the result
- Where: ferl.py:1641-1646 `_build_tree` (`predict_with_path` -> `_predict_all_nodes`, ferl.py:2627), with its
  leftovers at 1632-1633 and 1680-1681
- Now: every iteration calls `self.predict_with_path(X)`; `skeleton_prediction`, `skeleton_memberships`, `paths` and
  `baseline_prediction` are never read afterwards (the CCI path builds its own baseline in `_build_cci_context`, the
  Gini path needs none). Each call re-evaluates every node's path product from the membership functions and writes an
  object-dtype `paths` array: `O(nodes x depth x n)` per iteration, `O(nodes^2 x depth x n)` per fit, on the full X
  even when splits are scored on a 10,000-row sample.
- Change: delete the call and the four locals.
- Class: bit-identical. The values are unused and the call draws no random numbers.
- Evidence: measured. Share of the fit (`bgpy ferl_profile.py <data> fixed/gini ...`): 52.1% on `synth:60000:40:2
  --rules 40 --depth 4` (sampling on), 45.6% on `synth:20000:20:2 --rules 150 --depth 8`, 9.6% on `synth:4000:150:2
  --rules 60`, 0.6% on hiva_agnostic; fixed/cci and learned/cci: 0.1-0.2%. With the call stubbed,
  `bgpy ferl_stub_dead_predict.py synth:20000:20:2 fixed/gini 150 8`: 10.97 s -> 4.38 s (2.5x, efficiency cores,
  provisional), identical node order, predictions, class distributions and `predict_proba`.
- Matters when: fixed/gini with many rules and many rows (the 150-rule Gini configurations of `exfuzzy-ferl`; the share
  grows with nodes x n / d), and every fit above 50,000 rows. Negligible for fixed/cci on wide data.
- Effort / risk: S; none found (no test reads the locals).
- Verify: the stub script on all three settings.

### FERL-25: a candidate whose total membership is 0 still gets its class distribution and its vote argmax
- Where: ferl.py:1093-1114 `_node_cci_checks`
- Now: when `np.sum(full_path_membership) == 0` (the candidate's set does not meet the node: another term of a
  feature already on the path, or a category the node excludes) the code still runs `_majority_from_codes`,
  `_class_probabilities` (K masks) and the `(n, K)` vote argmax, before `_split_cci` returns 0.0 at ferl.py:990-991
  and `compute_fuzzy_purity` returns `inf` at ferl.py:246-247.
- Change: after the coverage line, `if total == 0:` use the known results (`cci = 0.0`, `purity = inf`,
  `child_prediction = self.classes_[0]`, which is what `bincount` of zero weights gives, `coverage = 0.0`) and go
  straight to the selection comparisons. Next to it, compute the purity only when `cci >= best_cci`: it is read
  nowhere else (ferl.py:1126-1139).
- Class: bit-identical: memberships are non-negative, so a zero sum means every product is 0, the votes are
  unchanged and the three functions return exactly those constants.
- Evidence: measured for the frequency: 49,274 of 117,036 candidates (42.1%) on MIC, 2.4% on hiva_agnostic, 0.4% on
  the synthetic 4000 x 150 (`_weighted_gini_index` calls against `compute_fuzzy_purity` calls in the profiles above).
  Majority, class distribution and votes are 52% of the MIC fit, so about 22% of that fit is spent on them for
  zero-membership candidates. The shortcut for the votes is part of the variants measured in FERL-02 and FERL-03; the
  rest was not stubbed alone.
- Matters when: fixed/cci on one-hot or categorical data and at depth >= 2.
- Effort / risk: S.
- Verify: tree hashes; a unit test with a candidate of zero membership as the first candidate of a scan (it can be
  selected while `best_cci` is `-inf`).

### FERL-09: the Gini scan rescans the split node although only one candidate left it
- Where: ferl.py:1381 `_split_node` and ferl.py:1492 `_expand_multiway` (`node.pop('_purity_scan')`), ferl.py:880-885
  `_get_best_node_split`, ferl.py:808-827 `_node_purity_checks`
- Now: a split drops the parent's cached scan, so the next iteration scans the parent again in full (`d x terms`
  products and sums over n) besides the new child. Nothing changed for the parent except that one fuzzy set became
  illegal (`child_splits[feature][set] = False`); its `father_purity` and every other candidate's improvement are the
  same numbers.
- Change: keep the per-candidate `improvement` and `coverage` arrays of a node's first scan; after a split mark the
  used candidate and take the first strict maximum again in candidate order (the loop at 822-827), and the majority of
  the new best candidate (one product, ferl.py:830-831). Not under sampling: there each scan draws a new sample
  (ferl.py:762), and skipping a scan would also skip its random draw.
- Class: bit-identical without sampling (same numbers, same selection order).
- Evidence: measured for the count: 119 scans for 60 splits on hiva_agnostic (`_node_purity_checks` 94.8% of the
  fit), 123 for 62 on `synth:4000:150:2` (86.6%). Every parent rescan is a full scan; a child at `max_depth` returns
  at once, so the rescans are at least half of the scan time.
- Matters when: fixed/gini, all sizes; most on wide data, where the scan is the fit.
- Effort / risk: S; `d x terms` floats per node.
- Verify: tree hashes on fixed/gini fits; time a 150-rule fit.

### FERL-07: one pass for a candidate's class sums instead of `np.unique` + 2K masks + six sums; batch the terms of a feature
- Where: ferl.py:1096, 1100, 1105, 1107, 1114 `_node_cci_checks`; ferl.py:1773-1775 `_class_probabilities`;
  ferl.py:69-79 `_weighted_gini_index` (73: `np.unique(y)` per call); ferl.py:246, 251 `compute_fuzzy_purity`;
  ferl.py:990, 992 `_split_cci`; the same calls at ferl.py:1248-1256 for learned splits
- Now: for one candidate vector `full` the code takes `np.sum(full)` six times (1096, 990, 992, 246, 69, 251), builds
  the per-class weights twice with K boolean masks each (`y == cls` on the raw labels, 1774 and 78), hashes the labels
  with `np.unique(y)` to list the classes, and passes a third time for the majority (`bincount`).
- Change: per scan, the stable order of the rows by class code and the segment bounds (as ferl.py:803-807 already does
  for Gini). Per candidate: `S = np.sum(full)` once; `sorted = full[order]`; class weight k =
  `np.sum(sorted[a_k:b_k])`, used for both the class distribution and the Gini; the majority keeps its `bincount`
  (its sum order differs, so it must stay to keep ties). Better, per feature: all legal terms at once as a
  `(terms, n)` block, as `_node_purity_checks` does at ferl.py:812-821.
- Class: bit-identical, with two conditions. A contiguous 1-D slice of the class-sorted vector holds the same values
  in the same order as `full[y == cls]`, so `np.sum` pairs them identically. (1) Under sampling a class can be absent
  from the sample: `_weighted_gini_index` then sums fewer proportions; keep its "classes present" rule. (2) Row sums of
  a `(terms, n)` block equal the 1-D sums only where NumPy reduces a contiguous row as one pairwise tree:
  `SPEED_UP.md` ("NumPy's summation order is version dependent") measured that NumPy <= 2.2 buffers rows longer than
  8,192. The Gini scan already relies on this (side note S3).
- Evidence: measured for the shares. hiva_agnostic default fit (`--mode cprofile`): `np.sum` 21.3% (13.8 calls per
  candidate), `np.unique` 13.0%, `_class_probabilities` 13.2%, `_weighted_gini_index` 29.3% inclusive. Synthetic
  4000 x 150: `np.unique` 12.2%, `np.sum` 12.7%. With FERL-02 this work is done once per node instead of once per
  iteration, so its weight afterwards is the first scan of each node (6-7% of the candidate evaluations).
- Matters when: fixed/cci first scans (root scan of a wide task: `d x terms` candidates), every learned/cci scoring.
- Effort / risk: M; condition (2) needs a guard or a test on the supported NumPy versions.
- Verify: per-candidate values equal (`==`) to `_class_probabilities` and `compute_fuzzy_purity` on random
  memberships, with labels as integers and as strings; then tree hashes.

### FERL-27: the Gini scan is one Python iteration of about 20 NumPy calls per feature
- Where: ferl.py:808-827 `_node_purity_checks` (and 803-807, recomputed per scan)
- Now: per feature: `flatnonzero`, a product, a row sum, a fancy gather by class order (`weighted[:, order]`), a
  contiguous copy of every class slice, K sums, `stack`, the Gini arithmetic and a Python loop over the terms. At
  n = 2050 that is 284 us per feature per scan, 0.46 s per scan of hiva_agnostic's 1617 features.
- Change: hold the membership table as one `(candidates, n)` array (or blocks of a few hundred candidates) instead of
  a dict of per-feature arrays, and a second copy with the rows grouped by class, one contiguous `(candidates, n_k)`
  array per class. A scan is then, per block: `block * existing` and its row sums (the totals, in sample order), and
  per class `block_k * existing_k` and its row sums: no gather, no copies, no per-feature Python. The class order of
  the rows (803-807) depends only on y: once per fit when not sampling.
- Class: bit-identical under the assumption the code already makes (row sums of a contiguous block equal 1-D sums,
  side note S3): the products are the same elementwise, and each sum runs over the same values in the same order.
- Evidence: measured for the share (hiva_agnostic fixed/gini: `_node_purity_checks` 94.8% of the fit, 119 scans);
  the batched form was not written.
- Matters when: fixed/gini on wide tasks with few rows (hiva_agnostic, Bioresponse), where the scan is Python-bound.
- Effort / risk: M; twice the memory of the membership table (`d x terms x n x 8` bytes each).
- Verify: improvements equal (`==`) per candidate against the current scan; tree hashes.

### FERL-08: fixed/cci, keep each candidate's count changes between iterations and update only the touched rows
- Where: ferl.py:1303-1308 `_get_best_node_split_cci`, ferl.py:1102-1107 `_node_cci_checks`
- Now: after FERL-02 and FERL-03 every candidate of every node is still re-scored at every iteration on the node's
  support, although one split changes the votes only on the rows where the new child's membership is > 0.
- Change: per candidate keep two integer vectors, the change it makes to the per-class true positives and to the
  per-class predictions (`2K` integers). After a split with child support `S_c`: a node whose support does not meet
  `S_c` keeps all its vectors, and its CCIs follow from the new baseline counts in `O(K)` each; for another node,
  re-evaluate each candidate only on `rows(node) & S_c`, with the previous and the new votes, and correct its vectors
  by the difference. Then run the unchanged selection loop over the CCIs. The previous `base_votes` must be kept for
  one iteration. A further filter, unconfirmed: a row whose vote margin (best minus second-best class) exceeds the
  node's membership there cannot change for any candidate of the node; it needs a safety margin against rounding.
- Class: bit-identical for the count vectors (integer counts, the same elementwise argmax, macro F1 recomputed from
  counts by `_macro_f1`); the margin filter is unconfirmed.
- Evidence: code reading only. Bound on the gain: the rows scored after FERL-03 (19% on MIC, 43% on the synthetic
  problem) fall to the overlap of the supports.
- Matters when: fixed/cci with many rules (the 60-150-rule configurations, which today take minutes on 170+ features).
- Effort / risk: L; bookkeeping errors would silently change trees. Do it only after FERL-02/03 and a fresh profile.
- Verify: an assertion mode that rescans everything and compares all CCIs at every iteration, on the 38 tasks.

### FERL-05: after FERL-04 the weighted draw is the floor of a replicate; only a compiled kernel removes it
- Where: ferl.py:1232 (inside NumPy: `cdf.searchsorted(uniforms)`)
- Now: binary search of n_eff unsorted uniforms in the cdf: 11.3 of the 13.6 ms of a `choice(p=)` at n = 40,000
  (`rng.random` itself 0.6 ms). After FERL-04 it is 45% (continuous) to 95% (binary) of a replicate.
- Change: a Cython kernel next to `added_vote_argmax` that, given the cdf, the uniforms from `rng.random(n_eff)` and
  `cell`, fills the `(m, K)` count table directly: a guide table (`start[k]` = first cdf index above `k / n_eff`) and
  a short forward scan give each uniform's row in expected O(1), with the same comparisons `cdf[i] <= u` as
  `searchsorted(side='right')`. The cut from the count table can live in the same kernel.
- Class: bit-identical (the same row for every uniform; integer counts).
- Evidence: measured for the share (`bgpy ferl_draw_micro.py`); the kernel was not written. In NumPy the alternative
  "sort the uniforms, search the cdf in them" gives the same row counts (checked) but no gain (9.4 against 11.3 ms).
- Matters when: learned/cci on tasks with many rows.
- Effort / risk: M; skewed weights make some guide cells long: keep a binary search inside a cell as the fallback.
- Verify: counts equal to `np.bincount(cell[cdf.searchsorted(u, 'right')])` on random and on extreme weights.

### FERL-06: learned/cci, cheaper bootstraps that change the random stream (method change)
- Where: ferl.py:1229-1238
- Now: an independent weighted resample of the node's rows per (feature, replicate): `d x 25` draws of n_eff.
- Change, any of: (a) draw the 25 resamples once per node and use them for every feature (the draw, 28-39% of the
  fit, becomes 1/d of that, and the counts of all features come from one `idx`); (b) draw the `(value, class)` count
  table directly, `rng.multinomial(n_eff, cell_probability)`: the same distribution of tables as the row bootstrap,
  `O(m K)` per replicate, so a binary feature costs almost nothing; (c) bootstrap only the features whose
  unbootstrapped gain is among the best few; (d) cap the resample size for large nodes.
- Class: method change. (a) and (b) keep each feature's estimator distribution but give different models for a seed;
  (c), (d) change the estimator (centre and width of every feature's candidate come from the bootstrap).
- Evidence: code reading only for the gains; the share of the draw is measured (32.4% synthetic, 38.8% hiva_agnostic).
- Matters when: learned/cci on wide or long tasks.
- Effort / risk: S-M; results move, so the benchmark's learned/cci numbers must be rerun.
- Verify: macro F1 of learned/cci over the 38 tasks before and after; fit time.

### FERL-20: compiled kernels that would remove what NumPy cannot
- Where: ferl.py:1088-1139 (fixed/cci scan), ferl.py:1229-1238 and 327-359 (bootstrap), ferl.py:808-827 (Gini scan)
- Now: after the exact NumPy changes above, what remains is `O(n)` NumPy passes per candidate with temporaries.
- Change, in order of value: (1) FERL-05, the bootstrap count kernel; (2) a fused CCI kernel
  `(votes[rows], y[rows], base_codes[rows], membership, existing, p) -> (change of true positives, change of
  predictions)`: one pass, no `(rows, K)` temporary, no index arrays; it replaces `added_vote_argmax` (FERL-24);
  (3) a class-sum kernel is exact only if it reproduces NumPy's pairwise order (`SPEED_UP.md` D01/D02 has a Numba
  prototype of that order for the genetic objective); otherwise it is rounding-only.
- Class: (1), (2) bit-identical (integer counts, strict comparisons as in `added_vote_argmax`); (3) as stated.
- Evidence: code reading only for the kernels; shares from the table above. The present kernel moves the vote step
  from 26.1% to 11.5% of a fixed/cci fit and leaves the fit time unchanged within noise (FERL-24).
- Matters when: fixed/cci and learned/cci on the large tasks.
- Effort / risk: M each; the extension stays optional (`backend='cython'`), so the NumPy path must remain the oracle.
- Verify: kernel outputs equal to the NumPy path on random inputs, then tree hashes with both backends.

### FERL-15: prediction rebuilds every node's path product from scratch
- Where: ferl.py:2824-2851 `_predict_proba_all_nodes`, ferl.py:2662-2680 `_predict_all_nodes`, ferl.py:2067-2075
  `node_activation_matrix`, ferl.py:1942, 1974, 2005, 2035, 2058 (`np.ones_like(X, dtype=bool)`)
- Now: for each node, `ones(n)` times every membership on its path: `sum of path lengths` membership evaluations and
  `np.where(observed, m, uniform)` calls per prediction, plus an `(n, d)` boolean mask allocated when none is given,
  a dict of per-node records and three Python sorts.
- Change: walk the tree once: a child's product is its parent's product times one membership; memoise the membership
  vector per (feature, set) within the call; skip `np.where` and the mask when `observed_mask is None`.
- Class: bit-identical: `((1 * m1) * m2) * m3` is evaluated in the same order; `np.where` with an all-true mask
  returns `m`.
- Evidence: measured. `bgpy ferl_predict_profile.py synth:20000:20:2 fixed/gini 150 8` (52 nodes, 100 path steps, 50
  distinct sets): `predict_proba` 61 -> 38 ms CPU (1.6x, efficiency cores, provisional), `array_equal` true; the
  trapezoids are 55% of the current call. The tree is shallow (mean depth 2); the saving grows with depth.
- Matters when: every `predict` / `predict_proba` / `predict_ds` (the benchmark predicts validation and test rows
  once per configuration), and the predictions per training iteration until FERL-01 and FERL-11 remove them.
- Effort / risk: S-M.
- Verify: `array_equal` of `predict_proba`, `node_activation_matrix` and `predict_ds` before and after, with and
  without a mask.

### FERL-13: above 50,000 rows the memberships of the sample are recomputed at every iteration (Gini: every node scan)
- Where: ferl.py:919-929 `_build_cci_context`, ferl.py:759-765 and 786-793 `_node_purity_checks`, ferl.py:1639
- Now: `_build_tree` warms the full `(terms, n)` membership table of every feature at 1639; the sampled paths then
  ignore it and evaluate `d x terms` membership functions on the 10,000 sampled rows again, once per iteration (CCI)
  or once per scanned node (Gini), and gather `X[sample_indices]` (10,000 x d).
- Change: `cached_memberships[f] = self._membership_cache[f][:, sample_indices]`; or, if the table is not wanted in
  memory at that size, do not warm it at all. Take `X_sample` only where it is read (learned splits, the baseline).
- Class: bit-identical: the trapezoid (fuzzy_sets.py:71-147) is elementwise, so `membership(x)[idx]` is
  `membership(x[idx])`. The draws of `self._rng.choice` are untouched.
- Evidence: measured. `bgpy ferl_profile.py synth:60000:40:2 fixed/gini --rules 40 --depth 4`: trapezoids evaluated
  inside the scans are 7.8% of the fit, 19% of `_node_purity_checks` (the categorical sets of the binary columns are
  not counted). CCI under sampling was not profiled.
- Matters when: the two grid tasks with more than 50,000 fit rows (GiveMeSomeCredit,
  customer_satisfaction_in_airline), or `sample_for_splits=True`.
- Effort / risk: S.
- Verify: tree hashes with `sample_for_splits=True, sample_size=500` on a small task.

### FERL-11: the soft-vote baseline of each iteration is recomputed from the membership functions, twice
- Where: ferl.py:937 (`skeleton_yhat = self.predict(X_sample)`), ferl.py:938-941 (`_predict_proba_all_nodes(...,
  return_votes=True)`), ferl.py:2824-2851 (the path products)
- Now: with `consistent_cci` and `prediction_mode='soft'` (the defaults) `skeleton_yhat`, `skeleton_codes` and
  `skeleton_counts` are never used, yet `predict` runs a whole-tree prediction for them; the votes then run a second
  one. Both rebuild every node's path product from `fuzzy_set.membership(X[:, f])` although each node stores exactly
  that product in `existing_membership`. Also an `(n, d)` boolean `ones_mask` per iteration.
- Change: compute `skeleton_*` only when `not consistent`; accumulate the votes from the stored memberships in the
  order `_predict_proba_all_nodes` uses (nodes by path length, then stably by `_label_sort_key(prediction)`, root
  skipped): `votes += node['existing_membership'][:, None] * node['class_probabilities'][None, :]`. Under sampling
  index the stored membership with `sample_indices`.
- Class: bit-identical when accumulated in that order. (An incremental `base_votes += child` would add the new node
  last instead of at its sorted position: rounding-only.)
- Evidence: measured. `bgpy ferl_stub_dead_predict.py synth:3000:20:3 fixed/cci 12 4`: the re-accumulated votes equal
  `ctx['base_votes']` (`array_equal`) at 19/19 scans, and the fit with both changes gives the identical tree and
  `predict_proba`. Share today: `_build_cci_context` is 0.2-0.5% of the profiled fixed/cci and learned/cci fits.
- Matters when: after the scans themselves are made cheaper (FERL-02 to 04), and for many nodes on narrow data.
- Effort / risk: S; other `prediction_mode`s keep the current call.
- Verify: the script above on the three settings.

### FERL-19: partitions and the membership table are rebuilt by every fit on the same X
- Where: ferl.py:653-663 `fit` (`utils.construct_partitions`, or `copy.deepcopy(self.fuzzy_partitions)`),
  ferl.py:476-487 `_get_cached_memberships`
- Now: each of the up to 200 configurations of a split recomputes the quantile partitions (4 values of
  `n_partitions`) and the `d x terms x n` membership table.
- Change: let the caller pass ready partitions without the deep copy when the fit does not modify them
  (`split_mode='fixed'`), and accept a precomputed membership table (or cache it on the partitions, keyed by the
  identity of X).
- Class: bit-identical (same partitions, same table).
- Evidence: measured for the share: `construct_partitions` is 2.7% of the hiva_agnostic Gini fit, 2.0-4.0% of the
  other Gini fits, 0.1-0.2% of fixed/cci fits; the table (first `_get_cached_memberships` call) 0.8-2.5% of Gini fits.
- Matters when: the many short fits of the search (median 0.33 s per configuration in the grid record), wide tasks,
  and Gini once FERL-01, 09 and 27 are in.
- Effort / risk: S-M; a cache keyed on `X.shape` alone is unsafe (side note S2).
- Verify: same trees; time 200 default fits on a wide task.

### FERL-10: per-scan Python overhead that grows with d: dead debug arrays, d tiny `logical_and` calls, list-of-arrays paths
- Where: ferl.py:1081-1083 (`debug_cache_purity`, `debug_cache_cci`, `coverage_cache`: `3 d` `np.zeros`, written at
  1122-1124, never read), ferl.py:1086 and 775 (`[np.logical_and(father_path[i], child_splits[i]) for i in range(d)]`
  per node scan), ferl.py:1384, 1389, 1453-1454, 1489, 1497 (`2 d` small arrays copied or created per new node),
  ferl.py:1088-1090 (two nested Python loops over features and sets)
- Now: `5 d` NumPy calls on 2-5-element arrays per node scan before any candidate is scored, and `2 d` per new node.
- Change: delete the three debug lists; store `father_path` and `child_splits` as one flat boolean vector over all
  (feature, set) candidates with an offsets array, so the legal candidates of a node are one `&` and one
  `flatnonzero`.
- Class: bit-identical (bookkeeping only; candidate order unchanged).
- Evidence: measured: on the hiva_agnostic default fixed/cci fit the own time of `_node_cci_checks` (the loops, the
  paths, the products) is 4.3% and `np.zeros` 0.8%; `_split_node` is 0.9% of the hiva_agnostic Gini fit (9 ms per
  split). Small today; it becomes the floor of a scan after FERL-02.
- Matters when: wide tasks with few rows (hiva_agnostic, Bioresponse).
- Effort / risk: S for the debug arrays, M for the flat paths (`rule_import`, pruning and tests read the node dicts).
- Verify: tree hashes; `cProfile` of a hiva_agnostic default fit.

### FERL-14: learned/cci housekeeping per scan and per fit
- Where: ferl.py:1197-1198 (`np.array([self._class_to_idx[c] for c in y_sample])`, `np.eye(K)[y_idx]`: a Python loop
  over n and an `(n, K)` gather per scanned node, although `ctx['y_codes']` holds the codes); ferl.py:1639 (the
  membership table of the fixed partition, `d x terms` trapezoids over n, built once per fit and never read in
  learned mode); ferl.py:1625 (`copy.deepcopy(self.fuzzy_partitions_)` into `_fixed_partitions`, which nothing
  reads); ferl.py:1260 (`_majority_class` re-encodes `y_sample` for each new best)
- Change: one-hot matrix once per fit from `ctx['y_codes']`; skip the table and the deep copy when
  `split_mode == 'learned'`; `_majority_from_codes(ctx['y_codes'], full)`.
- Class: bit-identical (same codes, same one-hot values; the dropped work has no reader).
- Evidence: measured for the table and the partitions: 2.9% of the first 70 s of a hiva_agnostic learned fit
  (`construct_partitions` 2.0%, the unused table 0.9%); the rest is code reading, inside the under-5% non-bootstrap
  part of a learned fit.
- Matters when: after FERL-04; learned/cci on many rows (the comprehension is `O(n)` Python per node).
- Effort / risk: S.
- Verify: tree hashes of learned/cci fits.

### FERL-12: restrict the Gini scan and the class sums to the node's support (rounding-only)
- Where: ferl.py:812-816 `_node_purity_checks`; the class sums of FERL-07
- Now: `weighted = memberships[allowed] * existing` and its sums run over all n rows, also for a deep node whose
  membership is 0 on most of them.
- Change: gather the node's support rows once per node and scan those.
- Class: rounding-only: dropping zeros changes how NumPy pairs the terms of a sum, so the last bits of the totals and
  class weights can change and a near-tie between candidates can flip.
- Evidence: code reading only (for CCI the measured support is 19-43% of the rows at depth 3).
- Matters when: fixed/gini with deep trees on long data.
- Effort / risk: S; results are no longer the reference's to the bit.
- Verify: maximum difference of the improvements; number of trees that change over the 38 tasks.

### FERL-16: pruning recomputes every subtree impurity for every ancestor, every step and every alpha
- Where: ferl.py:3161-3175 `_calculate_subtree_impurity`, ferl.py:3188-3207 `_calculate_complexity_measure`,
  ferl.py:3209-3228 `_find_weakest_link`, ferl.py:3259-3295 `cost_complexity_pruning`, ferl.py:3332-3348
  `fit_with_pruning`, ferl.py:3352-3359 `_deep_copy_tree`
- Now: one weakest-link search computes, for every internal node, the impurity of every leaf below it
  (`compute_fuzzy_purity`: `np.unique` + K masks over n): `O(internal x leaves x n K)`; a pruning run repeats it per
  removed link, and `fit_with_pruning` reruns the whole pruning for every alpha of the sequence. `_deep_copy_tree`
  deep-copies every node's n-vector twice (once under `_root`, once under `node_dict_access`).
- Change: a node's weight and impurity depend only on its stored membership: compute `weight x impurity` once per
  node, sum the subtrees bottom-up in the children's order, and update only the ancestors of a pruned link. In
  `fit_with_pruning` walk the alpha sequence once, scoring the validation data after each link.
- Class: bit-identical for the memoised impurities (same calls, same order of the subtree additions); the single
  walk gives the same trees as a correct restore-and-reprune would (see S1: the current one does not restore).
- Evidence: code reading only. Not on the benchmark path (`ccp_alpha` is not searched; `fit_with_pruning` is not
  called by the benchmark).
- Matters when: users of `fit_with_pruning` / `cost_complexity_pruning`.
- Effort / risk: M; settle side note S1 first.
- Verify: alpha sequences and pruned trees equal before and after.

### FERL-17: `predict_ds` copies the firing matrix; the leaf helpers loop over samples
- Where: ferl.py:2124 (`M_raw = M.copy()` always); ferl.py:2135, 2141, 2154 (support list comprehension up to
  twice); ferl.py:2286-2291 `_predict_proba_direct_leaves` and ferl.py:2424-2425 `_predict_proba` (Python loops over
  samples); ferl.py:2249-2258 (`_get_leaves` twice)
- Change: `M_raw = M`: the function never writes into `M` in place (2130, 2139, 2143 rebind it), and
  `_evidence.combine_evidence` only reads `firing` (it copies before modifying, _evidence.py:146). Vectorise the two
  loops (`probabilities[total > 0] /= total[...]`, broadcast assignment).
- Class: bit-identical.
- Evidence: code reading only. `_predict_proba_direct_leaves`, `_predict_direct_leaves`, `_predict_proba`,
  `_split_node_dummy`, `_delete_node_dummy` are called only by `tests/test_ferl_edges.py`.
- Matters when: `predict_ds` / `predict_credal` / `predict_set` on many rows x many nodes (an `(n, nodes)` copy).
- Effort / risk: S.
- Verify: `tests/test_ferl_evidence.py` pins `predict_ds`.

### FERL-18: the coverage bound, when a coverage threshold is set
- Where: ferl.py:1788-1846 `_get_best_possible_coverage`, called at ferl.py:1679
- Now: per iteration, for every leaf: its path membership from the membership functions (ferl.py:1869-1876), a
  boolean mask, `X[mask]` (a copy of the leaf's rows x d), then every (feature, set) membership function on those
  rows: `O(leaves x d x terms x n)` per iteration. Only `max_coverage >= coverage_threshold` is used.
- Change: use the leaf's stored `existing_membership > 1e-10` (the same product) and the warm membership table
  (`table[f][s][mask]`, the same values); return as soon as one coverage reaches the threshold, since the loop
  condition at 1635 reads nothing else.
- Class: bit-identical for the loop's decision (the returned number may be a smaller valid coverage).
- Evidence: code reading only. Off by default and in the benchmark (`coverage_threshold=0`, skipped since 27242fd).
- Matters when: `coverage_threshold > 0`.
- Effort / risk: S.
- Verify: same trees with `coverage_threshold` in (0.01, 0.05, 0.2).

### FERL-26: `sklearn.metrics` is imported at module load for one call in `fit_with_pruning`
- Where: ferl.py:16 (`from sklearn.metrics import f1_score`), used only at ferl.py:3340
- Now: importing `ex_fuzzy.ferl` loads `sklearn.metrics` (pairwise distances, clustering metrics, plotting stubs).
- Change: import it inside `fit_with_pruning`.
- Class: bit-identical.
- Evidence: measured. `bgpy -X importtime -c "import ex_fuzzy.ferl"` (cold): 12.97 s in all, of it `sklearn.base`
  11.52 s (needed for `BaseEstimator`; it brings pandas 3.05 s and `scipy.stats` 4.30 s), NumPy 0.69 s,
  `sklearn.metrics` 0.68 s (5.3%), the ex_fuzzy modules about 0.05 s.
- Matters when: process start (each benchmark worker imports once).
- Effort / risk: S.
- Verify: `-X importtime` again; `tests/test_ferl_edges.py`.

### FERL-21: parallel node and feature scans, and what blocks them
- Where: ferl.py:1303-1308 (nodes of a CCI scan), ferl.py:1088 and 808 (features of a scan), ferl.py:1221
  (features of a learned scan)
- Now: serial. Node scans of one iteration read the shared context and write only their own node; features of a
  scan are independent.
- Change: threads over nodes or feature blocks once the per-candidate work is in a few large NumPy calls or a
  `nogil` kernel.
- Class: bit-identical for fixed splits if results are reduced in the serial order. For learned splits the features
  share one generator in feature order (ferl.py:1232): parallel features need a generator per feature (method change)
  or the uniforms drawn serially up front (`d x 25 x n_eff` doubles per node: memory).
- Evidence: code reading only. Blockers: a candidate is about 25 small NumPy calls, so the GIL holds; the grid runs
  one thread per learner, so threads would compete with the other learners' processes.
- Matters when: single large fits outside the equal-time grid.
- Effort / risk: M; no gain inside the grid as it is run.
- Verify: tree hashes with 1 and k threads.

### FERL-22: numerics-changing options (listed, not proposed as exact)
- Where: ferl.py:2900 (`class_memberships += valid[:, None] * probs[None, :]` per node), ferl.py:476-487 (float64
  membership table), ferl.py:755-765 and 915-923 (sampling threshold), ferl.py:336 (exact cuts)
- Change: (a) prediction as one BLAS product `M @ P` over the `(n, nodes)` membership matrix; (b) float32 membership
  table (halves the memory traffic of every scan); (c) lower the automatic sampling threshold, or sample only for the
  bootstrap; (d) histogram the features for learned cuts (candidate thresholds at bin edges).
- Class: (a) rounding-only (BLAS order); (b) rounding-only in the memberships, can flip near-ties; (c), (d) method
  change.
- Evidence: code reading only.
- Matters when: large n.
- Effort / risk: S-M; all change results.
- Verify: number of changed trees and the macro F1 over the 38 tasks.

Complexity traps (ferl.py):
- fixed/cci: `O(iterations x nodes x d x terms x n K)`; with nodes ~ iterations, quadratic in the number of rules.
  A 150-rule fit on 40,533 x 170 is on the order of `150^2 x 510` candidate evaluations of 40,533 rows.
- `_build_tree` predictions: `O(nodes^2 x depth x n)` (FERL-01, FERL-11).
- learned/cci: `O(nodes x d x n_boot x n_eff log n_eff)`; a node is scanned once (`_learned_aux`), so it is linear
  in nodes, with a constant of `26 d` sorts.
- Pruning: `O(alphas x links x internal x leaves x n K)` (FERL-16).
- Memory: the membership table is `d x terms x n x 8` bytes (APSFailure, 3 terms: 165 MB; 5 terms: 276 MB) and every
  node keeps an n-vector (`existing_membership`): `nodes x n x 8` bytes (300 nodes x 40,533: 97 MB);
  `_deep_copy_tree` copies those twice. `predict_ds` holds `(n, nodes)` twice (`M`, `M_raw`).

Side notes, not speed findings (nothing was changed: the audit is read-only):
- S1. `fit_with_pruning`: `_deep_copy_tree` (3355-3359) deep-copies `_root` and `node_dict_access` in two separate
  `deepcopy` calls, so the restored dict points at other node objects than the restored tree; `_restore_tree`
  (3363-3365) installs the backup itself, which the next pruning then mutates, so later alphas start from an already
  pruned tree. `_prune_subtree` (3230-3247) does not call `_invalidate_leaf_cache`, and counts `leaves_removed` after
  deleting the children (always 1, so `tree_rules` never decreases).
- S2. `_get_cached_memberships` (476) keys the table on `X.shape` only. Within a fit that is safe (cleared at 1691);
  `_calculate_membership_to_leaf` (3006) calls it after the fit with any X, and a second call with another X of the
  same shape would reuse the first table.
- S3. `_node_purity_checks` (812-816) assumes a contiguous row of a 2-D array is summed like a 1-D array. True on
  NumPy 2.5.5 here; `SPEED_UP.md` records that NumPy <= 2.2 buffers rows above 8,192 elements, where the batched
  Gini scores would differ in the last bits from the per-candidate ones.
- S4. Unreachable code after `return` at ferl.py:2931-2954.
- S5. In learned mode a node's cached candidate (`_learned_aux`, 1180-1182) keeps the CCI it had against the tree of
  its first scan. That is the method as ported, and FERL-04 keeps it; it is noted only because it is why learned/cci
  is linear in nodes.

Nothing found: every category has at least one finding in this file (exact algorithmic: 01, 03, 04, 07, 09, 10, 25,
27; caching: 02, 08, 11, 13, 15, 16, 19; compiled: 05, 20; parallel: 21; numerics-changing: 06, 12, 22; startup: 26).

## ex_fuzzy/ferl_partitions.py (171 lines)

Checked: all six categories; `_term_name`, `_entropy_from_counts`, `_entropy_rows`, `mdlp_cuts`,
`cuts_to_trapezoids`, `learn_partitions_mdlp` read in full.
Hot paths: per feature one mergesort, one `np.unique` of the labels, an `(n, C)` one-hot, then per recursion level a
cumulative sum and two row-entropy passes over the segment. Used only with `partition='mdlp'`, which the benchmark
does not set (default `'quantile'`).

### FERL-23: MDLP repeats per feature what depends only on y, and per level what a prefix sum gives
- Where: ferl_partitions.py:65 (`np.unique(y[order], return_inverse=True)` per feature), :67 (`np.eye(C)[ys]` per
  feature), :82 (`np.cumsum(seg, axis=0)` per recursion call), :86-92 (entropies of all `m - 1` positions, then the
  invalid ones masked)
- Now: `d` label sorts and one-hot matrices; each recursion call re-accumulates its segment and evaluates the
  entropy at every row position, also between equal feature values where no cut is allowed.
- Change: encode y once in `learn_partitions_mdlp` and pass the codes (`codes[order]`); one global prefix count
  matrix per feature, `left = prefix[lo + 1:hi] - prefix[lo]` (counts, exact); evaluate the gain only at positions
  where `xs[i] != xs[i - 1]` and take the first maximum among those.
- Class: bit-identical: counts are integers; a row's entropy is computed by the same expression from the same
  counts; the leftmost maximum over the valid positions is the leftmost maximum of the masked array.
- Evidence: code reading only.
- Matters when: `partition='mdlp'` on many features or low-cardinality features (a binary column has one valid
  position per segment instead of `m - 1`). Not a benchmark path.
- Effort / risk: S.
- Verify: `mdlp_cuts` equal (`==`) on random, tied and binary features.

Complexity traps: `recurse` is `O(m C)` per call; a chain of unbalanced accepted cuts makes a feature `O(n x cuts)`.
`learn_partitions_mdlp` is `O(d n log n)`.

Nothing found:
- Caching: `cuts_to_trapezoids` and `_term_name` are `O(cuts)`; nothing is computed twice beyond FERL-23.
- Compiled: nothing that the NumPy form above leaves hot.
- Parallel: features are independent (`mdlp_cuts(col, y)` is pure) and the cost is in large NumPy calls, so threads
  would work; the function is off the benchmark path.
- Numerics-changing: restricting candidates to class-boundary points (Fayyad and Irani) could resolve ties between
  equal gains differently: method change, not proposed.
- Startup: imports only NumPy and `fuzzy_sets`.

## ex_fuzzy/_ferl_kernels.pyx (46 lines)

Checked: all six categories; `added_vote_argmax` read in full. A built extension is present in the working tree
(`_ferl_kernels.cpython-312-darwin.so`, not rebuilt here); the benchmark uses `backend='python'`.
Hot paths: one call per candidate, an `n x K` loop without the GIL.

### FERL-24: the kernel covers one of five per-candidate steps and is resolved again for every candidate
- Where: _ferl_kernels.pyx:17-46 `added_vote_argmax`; ferl.py:999-1005 `_candidate_vote_codes`
- Now: with `backend='cython'` each candidate calls `_load_native_kernels()` (an `import_module` lookup) and three
  `np.ascontiguousarray`, then the kernel returns an `intp` vector of n codes that Python compares, indexes and
  counts. Purity, class distribution, majority and the counts stay in NumPy.
- Change: resolve the module once per fit (keep it on the instance); extend the kernel to return the count changes
  directly (FERL-20 (2)) and to take the row subset of FERL-03.
- Class: bit-identical (the kernel keeps separate multiply and add and strict comparisons).
- Evidence: measured. `bgpy ferl_profile.py synth:4000:150:2 fixed/cci --rules 6 --backend cython` against
  `--backend python`: `_candidate_vote_codes` 11.5% against 26.1% of the fit (156 against 351 us per call); fit wall
  time 29.8 s against 29.6 s, no difference within noise.
- Matters when: `backend='cython'` users; the benchmark only if it switches backend.
- Effort / risk: S for the lookup, M for the fused kernel.
- Verify: `tests/test_ferl_backend.py` parity; tree hashes with both backends.

Nothing found:
- Exact algorithmic / caching inside the kernel: a single pass, no temporaries.
- Parallel: the loop is `nogil` and could be a `prange` over rows; pointless at one thread per learner.
- Numerics-changing: none proposed (contraction must stay off, as the docstring says).
- Startup: imported lazily, only for `backend='cython'`.

## ex_fuzzy/_ferl_backend.py (16 lines)

Checked: all six categories; `load_kernels` read in full.
Hot paths: none of its own; called once per candidate through `_candidate_vote_codes` (FERL-24).

Nothing found beyond FERL-24: the function is one `import_module` call (a `sys.modules` hit after the first); the
fix belongs in the caller. No work at import.

## Scripts (all in `speedup/profiles/`)

- `ferl_profile.py`: inclusive timers or cProfile of one fit; synthetic data or a `load_task.py` task; `--backend`,
  `--sample`.
- `ferl_stub_dead_predict.py`: FERL-01 and FERL-11 (stubbed fit against the library, tree and `predict_proba`
  compared; stored-membership votes compared at every scan).
- `ferl_cci_static_cache.py`: FERL-02, FERL-03 (one variant per call, hash of tree and `predict_proba`, CPU time).
- `ferl_bootstrap_exact.py`, `ferl_draw_micro.py`: FERL-04, FERL-05.
- `ferl_predict_profile.py`: FERL-15.
- `ferl_importtime.txt`: the `-X importtime` log of FERL-26.
