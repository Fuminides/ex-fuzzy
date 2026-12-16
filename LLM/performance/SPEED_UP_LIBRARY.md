# Library-wide speed-up catalogue

**Status (2026-12-14): audit complete, implementation in progress (see the log at the end).** Every file of `ex_fuzzy/` and the equal-time
benchmark harness was read in full and swept for anything that would make it faster. The result is
189 findings in eight detail files under [speedup_audit/](speedup_audit/). This page is the map: how to read a
finding, where speed changes results, the order of work, the defects met on the way, the decisions that are the
maintainer's, the coverage table, the index of every finding, and the implementation log.

[SPEED_UP.md](SPEED_UP.md) and [SPEED_UP_REVIEW.md](SPEED_UP_REVIEW.md) remain the record of the genetic
classifier's earlier campaign (proposals A01-D08). This catalogue cites those IDs and does not restate them; its
genetic-classifier findings are what that campaign did not cover.

Like the rest of `LLM/`, this is a record of evidence and decisions. A finding is a proposal, not an authorisation:
check it against the current code before acting, and record what was done in the log at the end.

## How to read a finding

Each finding has an ID (`FERL-02`, `MINE-01`, ...), the place in the code, what the code costs today, the concrete
change, and three labels.

**Class** says what the change does to results:

| Class | Meaning | Who decides |
| --- | --- | --- |
| bit-identical | Same floats, same models, same predictions, same random stream. | Implement once identity is proven against the old code. |
| rounding-only | Equal up to floating-point round-off, which can flip a near-tie and with it a model. | The maintainer: it is a change of results. |
| method change | Different models, statistics, or what the benchmark charges to a learner. | The maintainer. |

A finding with several parts can carry more than one class; its text says which part is which.

**Evidence** says how the claim is known: *measured* (a profile or a replay, with the command), *grid record* (what
the learners achieved in the lite grid of the equal-time benchmark, 38 TabArena tasks at 600 s), or *code reading*.
A finding the auditor could not confirm in the code says "unconfirmed".

**Measurement conditions.** The audit ran while a four-day benchmark occupied the machine's fast cores, so every
measurement was taken at background priority on the two efficiency cores of an Apple M1 Max, one thread, shared
between eight auditors (NumPy 2.5.5, pymoo 0.6.2, Python 3.12.16). Consequences:

- Shares of a profile are usable. Absolute seconds are not.
- Every ratio is **provisional** ("efficiency cores, provisional" in the detail files). Wall time of the same run
  moved by up to 3x under that load, and ratios of memory-bound NumPy code may not carry over to the fast cores.
- A ratio enters the implementation log only after it is measured again on the fast cores, old code against new,
  interleaved. An exact change that is not faster there is dropped.

The scripts behind the measurements (`speedup/profiles/` in the detail files) are scratch files kept outside the
repository. An implemented item brings its own identity test into `tests/`.

**Exactness rules the audit relied on**, all of them already met in this codebase:

- `np.sum` over a contiguous axis is a pairwise sum. A sequential loop, a BLAS product, `np.add.reduceat` on another
  shape, or a sum over a subset of the terms can differ in the last bits. NumPy's pairwise order is an
  implementation detail and version dependent (SPEED_UP.md, "NumPy's summation order is version dependent"): code
  that reproduces it needs a test against NumPy itself.
- NumPy reduces a row like a 1-D `np.sum` only for C-contiguous arrays; fancy indexing on axis 1 returns an array
  whose row sums differ.
- `max`, `min` and `argmax` over the same values, products in the same order, comparisons, and sums of
  integer-valued floats (counts) are order-safe. Adding `0.0` inside an unchanged bracketing is exact.
- A stable sort of a subset equals the stably sorted whole filtered to that subset.
- Any change in the number or order of calls to a random generator changes the model. Replacing
  `Generator.choice(n, n, p=p)` by its own steps (`cdf.searchsorted(rng.random(n), side='right')`) keeps the stream
  but relies on NumPy's implementation, so it needs a test against `choice`.

## Where speed changes results

Under the equal-time protocol a learner gets 600 s per split to try configurations (at most 200). On most tasks
every Ex-Fuzzy learner already reaches the cap, so a faster fit changes nothing there. It changes results on the
largest tasks (lite grid, first split; a scikit-learn tree reaches 200 on all 38):

| Learner | Median configurations in 600 s | Where it falls short |
| --- | ---: | --- |
| FERL | 200 | 7 on APSFailure, 10 on kddcup09_appetency, 19 on Bioresponse, 23 on hiva_agnostic (170 to 1,776 features) |
| Mine+Search, additive / sufficient | 200 | 14 / 13 on APSFailure, 17 / 14 on customer_satisfaction, 18 / 19 on SDSS17, 23 / 23 on kddcup09_appetency |
| FERL deep | 200 | 27 on GiveMeSomeCredit, 47 on APSFailure, 49 on SDSS17, 64 to 88 on four more |
| Genetic classifier | one anytime run | 0.6 to 1.7 s per generation at 40,000 to 80,000 rows, so 42 to 919 generations in 600 s |

Outside the benchmark, the same findings shorten every fit, and the prediction, evaluation and statistics findings
matter to users whatever the task size.

## Order of work

The order follows where a learner's time goes, bit-identical findings first. Numbers are the auditors' provisional
measurements; the detail files give the commands.

### 1. Mine+Search (`_fuzzy_association.py`, `classifiers.py`)

Its fit is `mutual information + mining + prescreen + generations x population x samples x pool`. The genetic
selection is 33-89% of a fit on the eight tasks profiled (68-89% where mutual information is small), and mutual
information is 49-52% on wide tasks with a short search (APSFailure, Diabetes130US).

| ID | Change | Provisional evidence |
| --- | --- | --- |
| MINE-01 | Score an individual from its selected rules only. Sufficient mode is a maximum; additive mode reproduces `np.add.reduceat`'s pairwise bracketing with the unselected rules left out. | Identical scores, predictions and fitness; 2.8x to 10.8x per generation. |
| MINE-02 | Remember the fitness of every mask already scored. | 4.5% to 93.8% of the masks of a fit were scored before (28% on SDSS17 and APSFailure). |
| MINE-03 | Score each distinct row of the weighted firing once, with counts. | Distinct rows are 5-50% of the samples on five tasks with categorical or whole-numbered columns, 64-97% on the rest. |
| MINE-06 | Mine once when two classes share their features; skip the other classes' bookkeeping. | Mining is 3-12% of a default fit and 75% of one with 4 conditions, 16 features and 200 candidates per class. |
| MINE-07 | Build the class's columns of the firing matrix once per class in the prescreen. | Prescreen is 3-9% of a fit; code reading for the gain. |
| MINE-08 (a) | Detect the categorical columns once, not once per class. | Mutual information is 4-52% of a fit. For two classes the second one-vs-rest call returned the same bits (part b); the other parts are in the detail file. |

Later: MINE-04 (a compiled kernel over the non-zero firing), once the three above are in and a new profile says the
selection still leads. MINE-10 to MINE-15 cover `rule_mining.py`, the evidence combination and the pruned (Apriori)
search, which the benchmark's default configuration does not stress.

### 2. FERL deep (`ferl_deep.py`)

The sort is 8-12% of a fit. The time is the 20-odd array passes of `_best_cut`, repeated `features + 25` times per
node, mostly on nodes of a few hundred samples, plus `Generator.choice` (18-21%) and passes over all samples at
every node (14-24%).

| ID | Change | Provisional evidence |
| --- | --- | --- |
| DEEP-03 | Sort each feature once and hand the orders down the tree. | Identical trees; prerequisite of the two below. |
| DEEP-02 | Draw the bootstrap resamples from one cumulative distribution per node. | Same draws and generator state as `choice`. |
| DEEP-01 | All bootstrap replicates of a node from one histogram of the draws. | Identical trees on five data sets, both criteria; 1.9x to 3.9x with DEEP-02 and DEEP-03. |
| DEEP-04 | Search all features of a node in one batch. | Identical trees; with the above 1.9x to 6.5x in total (least on large nodes). |
| DEEP-05 (a)-(c) | Class sums once per node, no region copy of `X`, contiguous columns. | 14-24% of a fit is this node bookkeeping. |
| DEEP-07 | Predict with the rows whose path weight is positive. | Identical `predict_proba`; 1.2x to 2.3x on prediction. |

Later: DEEP-06 (compiled cut search and bootstrap). DEEP-08, DEEP-09 and DEEP-11 are small exact items off the fit path.

### 3. FERL (`ferl.py`)

fixed/cci spends 96-99% of a fit rescanning every node at every iteration, and half or more of each candidate's
work recomputes values that never change for a node. learned/cci spends about 95% in the bootstrap of the ramp
width (25 sorts per feature per node). fixed/gini predicts the whole training set at every iteration and discards
the result.

| ID | Change | Provisional evidence |
| --- | --- | --- |
| FERL-01 | Delete the unused whole-tree prediction in `_build_tree`. | 46-52% of a Gini fit at 20,000-60,000 rows; 2.5x there. |
| FERL-25 | Shortcut candidates whose total membership is 0. | 42% of the candidates on MIC (one-hot data). |
| FERL-02 | Cache, per node, the candidate values that do not depend on the tree's votes. | 3.4x on MIC with FERL-25; identical tree. |
| FERL-03 | Score a candidate's CCI on the node's support only; compute the baseline macro F1 once per scan. | With FERL-02: 30.8 s to 5.0-6.3 s on MIC; identical tree. |
| FERL-04 | learned/cci: exact bootstrap from counts, no sort, no gathers; one cumulative distribution per node. | 6,480 of 6,480 thresholds equal; 1.6x to 2.3x per replicate. |
| FERL-09 | Gini: after a split, reselect from the parent's cached scan instead of rescanning it. | Half of the scans are such rescans. |
| FERL-07, FERL-27 | One pass for a candidate's class sums; the Gini scan as blocks of candidates. | 13-21% of a wide fit is `np.sum` and `np.unique` per candidate. |

Then the smaller exact items (FERL-10, 11, 13, 14, 15, 16, 17, 19, 23, 24, 26) and, last, the compiled kernels
(FERL-05, FERL-20) and the bookkeeping-heavy FERL-08. The benchmark can also turn on the existing compiled vote
kernel (HARN-01), which gives identical models.

### 4. Genetic classifier (`evolutionary_fit.py`, `_array_fitness.py`, `_fitness.py`, `rules.py`)

The benchmark's configuration (Type-1, optimised partitions, time limit) takes the scalar array evaluator: the
genotype cache B02 is active (28-65% hits), but the firing cache B04 and population batching C01 exist only for
fixed partitions, so every fresh candidate pays decoding, memberships, firing and two dominance passes in full.

| ID | Change | Provisional evidence |
| --- | --- | --- |
| GA-01 | Decode only the partitions of the features a candidate uses. | 66% of the search at 1,700 features; 2.5x per candidate there; scores equal. |
| GA-13 (with GA-04, GA-14, GA-16; RULES-01, RULES-02) | Score on a rule-major table built by ordered products of membership rows; drop fit-constant work per candidate. | Scores equal on every fresh candidate of real fits; 3.0x to 3.7x per candidate from 533 rows up, 0.86x (slower) at 748 x 4, so it needs a route choice. |
| GA-02, GA-03 | Membership and firing reuse under optimised partitions, keyed per feature and per rule. | 82-90% hits when replaying real fits; speed not measured. |
| GA-05, GA-06 (with EVAL-01, EVAL-02, EVAL-03, EVAL-26, RULES-04) | Finalising an incumbent costs 4 to 12 candidate evaluations and copies the data. | 10-15% of short fits; 57% of a finalisation at 1,776 features is fuzzifying unused features. |

Open items of the earlier campaign keep their status: compiled reductions (D02) and persistent workers (C05) were
re-examined in the detail file and are not better supported than before.

### 5. Rule protocol, imported models and inference (`rule_protocol.py`, `rule_import.py`, `rules.py`, `fuzzy_sets.py`)

These run on every benchmark unit and for every user, off the fit clock.

| ID | Change | Provisional evidence |
| --- | --- | --- |
| PROT-01, IMP-01, PROT-04 | One firing matrix per model and fold, shared by the report, the evidence and prediction. | The benchmark's calls for one model compute its firing 17 to 19 times, 61-75% of their time. |
| PROT-02 | Monte Carlo test without the index matrix and the per-permutation column copies. | 0.72 to 0.83 of the current time end to end; identical p-values. |
| IMP-02 | An imported tree by a tree walk instead of one rule per leaf. | 0.003 to 0.10 of the current firing time. |
| RULES-03, RULES-05 | One slot-product kernel for inference; no per-call scans of the antecedents. | 6.2 ms to 0.8 ms on a 30-rule base; equal output. |
| SETS-01, SETS-02, SETS-03 | Fewer temporaries and repeated domain work in memberships. | Measured shares in the detail file. |

### 6. Regression, statistics, persistence, imports

The regression search uses none of the classifier's evaluator campaign except its own vectorised objective:
REG-01 to REG-06 bring over the firing gather, firing reuse, population decoding and genotype memo (53% to 99.9% of
the rule columns scored in a fit were already cached in the replays). The evaluation area (EVAL-05 to EVAL-23) is
resampling tests, conformal sets, stability refits and persistence, each with exact vectorised forms. Import time
is scikit-learn, SciPy and pandas pulled at module load by modules that use one helper from them (EVAL-24, EVAL-25,
SETS-04, UTILS-03, FERL-26, REG-17, REG-29); `import ex_fuzzy` itself costs 1.7 ms.

### 7. Harness and build

The harness is lean for the Ex-Fuzzy learners: a FERL unit spends 97% of its wall time in charged fits. Worth
doing for the next run: HARN-01 (compiled FERL vote kernel in the benchmark), HARN-03 (a unit that dies without a
result), HARN-06 and HARN-07 (prepared split, grid rescans). BUILD-01 records why the compiled kernel cannot reach
users through a wheel today.

## Defects found on the way

These are not speed-ups. They are recorded here because the audit found them, and they are fixed like any defect.

| ID | Defect | Evidence |
| --- | --- | --- |
| REG-18 | The memo of `mixture_search` ignores the fuzzy partitions, so with optimised partitions a candidate can receive another candidate's score. | Measured: 48 of 178 memo hits returned a wrong score (largest difference 0.0041 in macro F1); 0 wrong with fixed partitions. **Fixed in 884d911** (2026-12-14): the key holds the fuzzy sets the rules read; 0 wrong hits; seeded fits with fixed partitions unchanged to the bit on 21 cases. |
| REG-23 | `centroid.consequent_centroid_r` / `_l` do not terminate on ordinary Type-2 rule bases: the estimate cycles. | Measured: 3 of the first 8 samples of a 12-rule base did not return; the estimates repeat with period 3. **Fixed in 0fde300** (2026-12-14): end points by sorted switch points, equal to a brute force over the corners on 3,960 random rule sets; `compute_centroid_t2_l` / `_r` had the same loop (80 of 3,000 random sets hung) and use the same computation. |
| HARN-03 | A benchmark unit that ends its process without a result stops its worker, or is rerun without end when the exit code is 1; two workers can take over the same dead claim. | Code reading only; no occurrence in the pilot or the grids. **Fixed in d1bf4be** (2026-12-16): the child names its unit to the parent, which runs it once more and then records it as failed; three deaths in a row stop the worker; takeovers under an exclusive lock. A dead child's claim is left to its living parent until the parent has settled it (HARN-03 (b) in the log), so every death is counted. |
| EVAL null rules | `bootstrapping_test.generate_random_rules` is given one term count per variable and reads only the first (the list is broadcast against a draw of size one): every variable draws its term below the first variable's count. | Measured on 27242fd and on the new code alike: `generate_null_distribution` raises `IndexError` on credit-g, anneal and splice (a later variable has fewer terms than the first) and runs where every variable has the same number of terms (SDSS17, heloc, diabetes). By reading: where the first variable has fewer terms than another, that other never draws its last ones. **Fixed in db8dbd7** (2026-12-14): each antecedent below its own count; equal counts draw as before (648 random-rule cases and 18 null distributions equal the old code, generator state included). |
| EVAL shared variables | `pattern_stability.check_shared_variables` reads the parameters of a categorical set as NaN, which differs from itself, and raises `AttributeError` for interval sets: fits with a categorical variable never count as sharing their variables. | Measured on both codes: three fits of credit-g on the same partitions do not "share linguistic variables", so the symbolic level of the stability protocol (`rule_protocol._symbolic`) is reported as unavailable; two Type-2 fits of diabetes raise `AttributeError` ('IVFS' object has no attribute 'membership_parameters'), which that level does not catch (it catches `ValueError`). **Fixed in 418cb8a, e67a22d and e8509da** (2026-12-14): sets compared by class and definition (a class of the user's own by its parameters); a condition name must cover the same terms in every fit that has it (e67a22d compared the conditions in full and refused two reloaded fits that differ only in using an ordinal condition: e8509da); an undescribable set raises `UndescribedSetError`. |
| EVAL loader codes | When a printed model makes `load_fuzzy_rules` give a variable its ordinal conditions half way through the text, a compound condition read before that keeps the code it had in the variable that was replaced. | Found by the implementer while testing EVAL-20 (the old code does the same); a rule was then merged with another by the loader. **Fixed in 6badeef** (2026-12-14): the compound codes read before the switch are renumbered; 60 loads of printed fits equal the old loader, 900 random texts reprint as themselves (the old loader failed 272). |
| FERL node list | The cached list of nodes that prediction reads is not dropped when the root gets its prediction at the end of a fit, nor when a tree is pruned or restored. | Measured: after a fit that stops without a further split, `'winner'` predicts -1 where only the root covers a sample and `'hard_gate'` gives uniform probabilities (15 of 30 fits differ in those two modes); pruned fits choose another alpha or predict differently in `'soft_gate'` (4 of 9), `'hard_gate'` (6 of 9) and `'winner'` (5 of 9). `'soft'`: 0 of 30 fits and 0 of 10 pruned fits. **Fixed in fa66e8f** (2026-12-14): equal to the old class patched to drop the list, in every mode. |
| FERL S1 | `fit_with_pruning` does not return the tree of the alpha it reports: the backup is pruned in place, the restored dictionary holds other node objects than the tree, and `tree_rules` never decreases. | Measured (old and new code alike): `tree_rules` 40 reported for a tree of 22 leaves (splice, Gini, 40 rules). Not used by the benchmark. **Fixed in 7ea29ae** (2026-12-14): equal, on 12 models in the four modes, to a reference that prunes a deep copy of the whole model for every alpha. |
| FERL learned options | `split_mode='learned'` with `prediction_mode` `'soft_gate'`, `'hard_gate'` or `'winner'` raises a `TypeError` inside the scan; with `multiway_splits=True` an `IndexError`. | Measured on four datasets, old and new code alike; also with `consistent_cci=False`. **Fixed in 66042c5** (2026-12-14): the learned scan takes the soft-vote baseline in every mode (a choice of method, see the decisions below); `multiway_splits=True` and fewer than two bootstrap replicates raise a `ValueError`. |
| FERL S2 | After a fit, `predict_all_leaves` reuses the membership table of the first `X` it saw for any later `X` of the same shape. | Reproduced on HEAD: a second array of the same shape gets the memberships of the first, and a fit after such a call can train on another table. **Fixed in 91f3c1f** (2026-12-14): the table is kept only during a fit, for the training array itself. |

## Decisions that are the maintainer's

Rounding-only and method-changing findings are listed, not scheduled. Each needs a decision before any work.
A finding with a bit-identical part is listed for its other part only. REG-18 and REG-23 appear because repairing a
defect changes results; they are handled as defects (section above), not as open decisions.

| ID | Class | What it would change |
| --- | --- | --- |
| [FERL-06](speedup_audit/ferl.md) | method change | learned/cci, cheaper bootstraps that change the random stream (method change) |
| [FERL-12](speedup_audit/ferl.md) | rounding-only | restrict the Gini scan and the class sums to the node's support (rounding-only) |
| [FERL-22](speedup_audit/ferl.md) | rounding-only | numerics-changing options (listed, not proposed as exact) |
| [MINE-04](speedup_audit/deep_mine.md) | bit-identical / rounding-only | compiled kernel for the population score over the non-zero firing |
| [MINE-05](speedup_audit/deep_mine.md) | rounding-only | class scores by one matrix product per class |
| [DEEP-10](speedup_audit/deep_mine.md) | method change | options that change the tree |
| [MINE-09](speedup_audit/deep_mine.md) | method change | the default support threshold of 0 makes the Apriori search exhaustive |
| [MINE-15](speedup_audit/deep_mine.md) (b) | bit-identical, memory against time | keep the pruned search's firing only while `MEMORY_BUDGET` lasts and rebuild the rest: at 3,000 x 16 and `min_support=0.01` the firing kept is 727 MB (about 9.5 GB at 40,000 rows) and would be capped at 256 MB, for 0.88x of the time where the budget binds |
| [GA-19](speedup_audit/ga_classifier.md) | method change | Between a quarter and two thirds of each generation's offspring are exact copies of scored genotypes |
| [GA-17](speedup_audit/ga_classifier.md) | method change | pymoo's import and set-up are charged to the first fit's time budget (cross-reference to HARN-08) |
| [GA-20](speedup_audit/ga_classifier.md) | method change | The growing-data schedule is tied to `n_gen`, so it cannot be used by an anytime run |
| [REG-07](speedup_audit/regression.md) | bit-identical / rounding-only | the `firing[covered]` copy before the product |
| [REG-15](speedup_audit/regression.md) | bit-identical / rounding-only | memory per candidate and a streamed objective (C03) |
| [REG-16](speedup_audit/regression.md) | rounding-only / method change | numerics-changing options (listed, not recommended as exact) |
| [REG-18](speedup_audit/regression.md) | method change | the memo of `mixture_search` ignores the fuzzy partitions (wrong scores; bug, recorded not fixed) |
| [REG-19](speedup_audit/regression.md) | method change | the L-BFGS-B fit itself (numerics-changing options only) |
| [REG-21](speedup_audit/regression.md) | bit-identical / rounding-only | `np.unique(firing, axis=0)` when no firing row repeats |
| [REG-23](speedup_audit/regression.md) | bit-identical / method change | `consequent_centroid_r` / `_l` do not terminate on ordinary rule bases (hang; recorded, not fixed) |
| [REG-24](speedup_audit/regression.md) | rounding-only | one Python call of `consequent_centroid` per sample |
| [REG-26](speedup_audit/regression.md) | method change | the centroid grid length depends on the unit of the consequent (complexity trap) |
| [REG-28](speedup_audit/regression.md) | bit-identical / rounding-only | `study_attractors_FCM` simulates the initial states one at a time |
| [RULES-09](speedup_audit/rules_sets.md) | bit-identical, sparse against dense | hash sparse rules from their conditions: building a rule base of sparse rules 1.8x to 19.5x faster, of dense rules 3x to 11x slower (implemented, held back) |
| [SETS-07](speedup_audit/rules_sets.md) | rounding-only / method change | float32 memberships and firing strengths (changes results; listed, not proposed) |
| [UTILS-05](speedup_audit/rules_sets.md) | method change | Quantiles from a subsample of long data (changes results; listed, not proposed) |
| [PROT-03](speedup_audit/protocol.md) | method change | 71% of the Monte Carlo test is `Generator.permuted` shuffling every label 1999 times; only other draws make that cheaper |
| [PROT-05](speedup_audit/protocol.md) | rounding-only | the exact test is SciPy's `hypergeom.logsf`, a Python iteration per rule over up to `coverage` terms |
| [PROT-10](speedup_audit/protocol.md) | bit-identical / method change | `null_calibration` runs the full naive evidence, Monte Carlo included, for every refit on shuffled labels |
| [EVAL-11](speedup_audit/evaluation.md) | method change | rule-wise column test draws a fresh set of permuted datasets per rule (method change) |
| [HARN-02](speedup_audit/harness_build.md) | method change | the one-thread rule is enforced for OpenMP only, by the order of two imports, and not recorded |
| [HARN-04](speedup_audit/harness_build.md) | method change | validation scoring computes four metrics through scikit-learn on the clock |
| [HARN-08](speedup_audit/harness_build.md) | method change | the first configuration is charged for one-off imports and warm-up |
| [HARN-11](speedup_audit/harness_build.md) | method change | the time a unit spends past T is the protocol's, and it is where the grid's extra wall time is |
| [BUILD-02](speedup_audit/harness_build.md) | rounding-only | NumPy and SciPy run on Accelerate here, so BLAS products round by machine and escape the thread limit |

### Choices made while repairing defects

These were decided in the repair and are the maintainer's to confirm or reverse.

- FERL learned splits (66042c5): with `prediction_mode` other than `'soft'`, or `consistent_cci=False`, the fit
  used to crash. The repair scores learned splits on the soft vote in every mode, so a learned tree does not depend
  on the prediction mode. The alternative was to refuse the combination with a `ValueError`.
- FERL learned splits (66042c5): `learned_width='bootstrap'` with `learned_n_boot` below 2 now raises a
  `ValueError`; it used to return the root alone.
- Not changed: `fit_with_pruning` calls `cost_complexity_pruning(alpha)` for each measure of the pruning sequence,
  and a link is cut only when its measure is strictly below alpha. So the root alone is never tried, and the full
  tree is tried twice when no link has a negative measure. Trying `alpha = inf` as a last candidate would add the
  root alone; it would change which tree is returned only where the root alone scores strictly best.

## Coverage

Every file has a section in its detail file that names the functions read in full and the categories checked
(exact algorithmic, exact caching, compiled, parallel, numerics-changing, startup), including where nothing was
found.

| File | Lines | Findings | Bit-identical | Rounding-only | Method change | Detail |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `benchmarks/benchmark_tabarena.py` | 2151 | 10 | 7 | 0 | 3 | [harness_build](speedup_audit/harness_build.md) |
| `benchmarks/equal_time.py` | 563 | 1 | 0 | 0 | 1 | [harness_build](speedup_audit/harness_build.md) |
| `benchmarks/tabarena_tasks.py` | 127 | none | 0 | 0 | 0 | [harness_build](speedup_audit/harness_build.md) |
| `docs/source/user-guide/training-performance.rst` | 339 | 1 | 1 | 0 | 0 | [harness_build](speedup_audit/harness_build.md) |
| `ex_fuzzy/__init__.py` | 67 | 2 | 2 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/_array_fitness.py` | 283 | 3 | 3 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_dispatch_profile.py` | 131 | none | 0 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_evidence.py` | 196 | 3 | 3 | 0 | 0 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/_ferl_backend.py` | 16 | none | 0 | 0 | 0 | [ferl](speedup_audit/ferl.md) |
| `ex_fuzzy/_ferl_kernels.pyx` | 46 | 1 | 1 | 0 | 0 | [ferl](speedup_audit/ferl.md) |
| `ex_fuzzy/_ferl_kernels.pyx` | 46 | 1 | 1 | 0 | 0 | [harness_build](speedup_audit/harness_build.md) |
| `ex_fuzzy/_fitness.py` | 533 | 2 | 2 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_fuzzy_association.py` | 471 | 8 | 7 | 2 | 0 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/_growing_data.py` | 103 | 1 | 0 | 0 | 1 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_population_fitness.py` | 348 | 1 | 1 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_proba.py` | 119 | none | 0 | 0 | 0 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/_problem.py` | 300 | 1 | 0 | 0 | 1 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_streamed_fitness.py` | 417 | none | 0 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_torch_fitness.py` | 652 | none | 0 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/_version.py` | 3 | none | 0 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/bootstrapping_test.py` | 255 | 2 | 2 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/centroid.py` | 209 | 4 | 2 | 1 | 2 | [regression](speedup_audit/regression.md) |
| `ex_fuzzy/classifiers.py` | 764 | 1 | 1 | 0 | 0 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/cognitive_maps.py` | 238 | 3 | 3 | 1 | 0 | [regression](speedup_audit/regression.md) |
| `ex_fuzzy/conformal.py` | 596 | 3 | 3 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/eval_rules.py` | 617 | 10 | 10 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/eval_tools.py` | 238 | 1 | 1 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/evolutionary_backends.py` | 782 | 1 | 0 | 0 | 1 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/evolutionary_fit.py` | 2836 | 10 | 10 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/evolutionary_fit_regression.py` | 1470 | 17 | 16 | 3 | 1 | [regression](speedup_audit/regression.md) |
| `ex_fuzzy/evolutionary_search.py` | 228 | 1 | 1 | 0 | 0 | [ga_classifier](speedup_audit/ga_classifier.md) |
| `ex_fuzzy/ferl.py` | 3369 | 25 | 22 | 2 | 1 | [ferl](speedup_audit/ferl.md) |
| `ex_fuzzy/ferl_deep.py` | 545 | 11 | 10 | 0 | 1 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/ferl_partitions.py` | 171 | 1 | 1 | 0 | 0 | [ferl](speedup_audit/ferl.md) |
| `ex_fuzzy/fuzzy_sets.py` | 1884 | 7 | 5 | 1 | 1 | [rules_sets](speedup_audit/rules_sets.md) |
| `ex_fuzzy/pattern_stability.py` | 809 | 2 | 2 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/permutation_test.py` | 243 | 3 | 2 | 0 | 1 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/persistence.py` | 597 | 2 | 2 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `ex_fuzzy/rule_adapters.py` | 453 | 1 | 1 | 0 | 0 | [protocol](speedup_audit/protocol.md) |
| `ex_fuzzy/rule_import.py` | 1504 | 10 | 10 | 0 | 0 | [protocol](speedup_audit/protocol.md) |
| `ex_fuzzy/rule_mining.py` | 296 | 3 | 2 | 0 | 1 | [deep_mine](speedup_audit/deep_mine.md) |
| `ex_fuzzy/rule_mixture.py` | 485 | 5 | 3 | 1 | 2 | [regression](speedup_audit/regression.md) |
| `ex_fuzzy/rule_protocol.py` | 1004 | 11 | 9 | 1 | 2 | [protocol](speedup_audit/protocol.md) |
| `ex_fuzzy/rules.py` | 2864 | 11 | 10 | 0 | 0 | [rules_sets](speedup_audit/rules_sets.md) |
| `ex_fuzzy/utils.py` | 720 | 5 | 3 | 0 | 1 | [rules_sets](speedup_audit/rules_sets.md) |
| `ex_fuzzy/vis_rules.py` | 271 | 2 | 2 | 0 | 0 | [evaluation](speedup_audit/evaluation.md) |
| `pyproject.toml` | 85 | 1 | 0 | 1 | 0 | [harness_build](speedup_audit/harness_build.md) |
| `setup.py` | 30 | 1 | 1 | 0 | 0 | [harness_build](speedup_audit/harness_build.md) |
| **48 sections, 47 files** | | **189** | **162** | **13** | **20** | |

A finding with parts of different classes is counted under each. A file listed twice was read by two auditors.

## Index of findings

Status: *open* (not started), *in progress*, *done* (in the implementation log), *dropped* (with the reason in the
log), *decision* (waits for the maintainer).

| ID | Class | Evidence | Finding | Status |
| --- | --- | --- | --- | --- |
| [FERL-02](speedup_audit/ferl.md) | bit-identical | measured | fixed/cci recomputes, for every node at every iteration, candidate values that never change | done |
| [FERL-04](speedup_audit/ferl.md) | bit-identical | measured | learned/cci bootstraps every feature of every node with 25 sorts; an exact count form needs none | done |
| [FERL-03](speedup_audit/ferl.md) | bit-identical | measured | the CCI of a candidate is scored on all n rows, and the baseline macro F1 once per candidate | done |
| [FERL-01](speedup_audit/ferl.md) | bit-identical | measured | `_build_tree` predicts the whole training set at every iteration and discards the result | done |
| [FERL-25](speedup_audit/ferl.md) | bit-identical | measured | a candidate whose total membership is 0 still gets its class distribution and its vote argmax | done |
| [FERL-09](speedup_audit/ferl.md) | bit-identical | measured | the Gini scan rescans the split node although only one candidate left it | done |
| [FERL-07](speedup_audit/ferl.md) | bit-identical | measured | one pass for a candidate's class sums instead of `np.unique` + 2K masks + six sums; batch the terms of a feature | done |
| [FERL-27](speedup_audit/ferl.md) | bit-identical | measured | the Gini scan is one Python iteration of about 20 NumPy calls per feature | done |
| [FERL-08](speedup_audit/ferl.md) | bit-identical | code reading | fixed/cci, keep each candidate's count changes between iterations and update only the touched rows | done |
| [FERL-05](speedup_audit/ferl.md) | bit-identical | measured | after FERL-04 the weighted draw is the floor of a replicate; only a compiled kernel removes it | open |
| [FERL-06](speedup_audit/ferl.md) | method change | measured, code reading | learned/cci, cheaper bootstraps that change the random stream (method change) | decision |
| [FERL-20](speedup_audit/ferl.md) | bit-identical | code reading | compiled kernels that would remove what NumPy cannot | open |
| [FERL-15](speedup_audit/ferl.md) | bit-identical | measured | prediction rebuilds every node's path product from scratch | done |
| [FERL-13](speedup_audit/ferl.md) | bit-identical | measured | above 50,000 rows the memberships of the sample are recomputed at every iteration (Gini: every node scan) | exact, not faster: dropped |
| [FERL-11](speedup_audit/ferl.md) | bit-identical | measured | the soft-vote baseline of each iteration is recomputed from the membership functions, twice | done |
| [FERL-19](speedup_audit/ferl.md) | bit-identical | measured | partitions and the membership table are rebuilt by every fit on the same X | open |
| [FERL-10](speedup_audit/ferl.md) | bit-identical | measured | per-scan Python overhead that grows with d: dead debug arrays, d tiny `logical_and` calls, list-of-arrays paths | dropped: the debug arrays were already gone, the rest under 1% of a scan |
| [FERL-14](speedup_audit/ferl.md) | bit-identical | measured | learned/cci housekeeping per scan and per fit | exact, not faster: dropped |
| [FERL-12](speedup_audit/ferl.md) | rounding-only | measured, code reading | restrict the Gini scan and the class sums to the node's support (rounding-only) | decision |
| [FERL-16](speedup_audit/ferl.md) | bit-identical | code reading | pruning recomputes every subtree impurity for every ancestor, every step and every alpha | done (one walk of the alpha sequence not done: a test pins the calls) |
| [FERL-17](speedup_audit/ferl.md) | bit-identical | code reading | `predict_ds` copies the firing matrix; the leaf helpers loop over samples | exact, not faster: dropped |
| [FERL-18](speedup_audit/ferl.md) | bit-identical | code reading | the coverage bound, when a coverage threshold is set | done |
| [FERL-26](speedup_audit/ferl.md) | bit-identical | measured | `sklearn.metrics` is imported at module load for one call in `fit_with_pruning` | dropped: `utils` and `_fitness` import it anyway |
| [FERL-21](speedup_audit/ferl.md) | bit-identical | code reading | parallel node and feature scans, and what blocks them | open |
| [FERL-22](speedup_audit/ferl.md) | rounding-only | code reading | numerics-changing options (listed, not proposed as exact) | decision |
| [FERL-23](speedup_audit/ferl.md) | bit-identical | code reading | MDLP repeats per feature what depends only on y, and per level what a prefix sum gives | done |
| [FERL-24](speedup_audit/ferl.md) | bit-identical | measured | the kernel covers one of five per-candidate steps and is resolved again for every candidate | lookup done; the fused kernel open |
| [MINE-01](speedup_audit/deep_mine.md) | bit-identical | measured | score an individual from its selected rules only, in rule-major layout (both rule modes) | done |
| [MINE-02](speedup_audit/deep_mine.md) | bit-identical | measured | remember the fitness of every mask already scored | done |
| [MINE-03](speedup_audit/deep_mine.md) | bit-identical | measured | score each distinct association row once, with counts | done |
| [MINE-04](speedup_audit/deep_mine.md) | bit-identical / rounding-only | measured, code reading | compiled kernel for the population score over the non-zero firing | open; part needs a decision |
| [MINE-05](speedup_audit/deep_mine.md) | rounding-only | measured | class scores by one matrix product per class | decision |
| [MINE-06](speedup_audit/deep_mine.md) | bit-identical | measured | mining re-runs identical work per class when features are capped | (a), (b) done; (c) exact, not faster, dropped |
| [MINE-07](speedup_audit/deep_mine.md) | bit-identical | measured | prescreen copies the class's columns of the firing matrix at every pick | done |
| [MINE-15](speedup_audit/deep_mine.md) | bit-identical | measured, code reading | the pruned (Apriori) search keeps the firing of every extendable rule of a level | (a), (c) done; (b) needs a decision (0.88x where the budget binds) |
| [MINE-08](speedup_audit/deep_mine.md) | bit-identical | measured | mutual information is computed once per class over every column | (a), (b) done; (c) needs a decision |
| [DEEP-01](speedup_audit/deep_mine.md) | bit-identical | measured | all bootstrap replicates of a node from one histogram of the draws | done |
| [DEEP-02](speedup_audit/deep_mine.md) | bit-identical | measured | draw the resamples without `Generator.choice` | done |
| [DEEP-03](speedup_audit/deep_mine.md) | bit-identical | measured | sort each feature once at the root and hand the orders down | done |
| [DEEP-04](speedup_audit/deep_mine.md) | bit-identical | measured | search all features of a node in one batch | done |
| [DEEP-05](speedup_audit/deep_mine.md) | bit-identical | measured, code reading | the node body passes over all n samples about ten times, and computes the class sums twice | done ((c) was in place) |
| [DEEP-06](speedup_audit/deep_mine.md) | bit-identical | measured, code reading | compiled kernel for the cut search and the bootstrap | open |
| [DEEP-07](speedup_audit/deep_mine.md) | bit-identical | measured | prediction sends every sample through every node | done |
| [DEEP-08](speedup_audit/deep_mine.md) | bit-identical | measured | `leaf_mask` scans the node names pairwise | done |
| [DEEP-09](speedup_audit/deep_mine.md) | bit-identical | code reading | `leaves_only` collects every node and then drops the internal ones | done |
| [DEEP-10](speedup_audit/deep_mine.md) | method change | code reading | options that change the tree | decision |
| [DEEP-11](speedup_audit/deep_mine.md) | bit-identical | measured | `_fitness` is imported for the CCI criterion only | done |
| [MINE-09](speedup_audit/deep_mine.md) | method change | measured, code reading | the default support threshold of 0 makes the Apriori search exhaustive | decision |
| [MINE-10](speedup_audit/deep_mine.md) | bit-identical | measured | the confidence and lift pruning recomputes every rule's support from scratch, in a Python loop | done |
| [MINE-11](speedup_audit/deep_mine.md) | bit-identical | measured | `rule_search` rebuilds each itemset's minimum from all its items and evaluates memberships per class | done |
| [MINE-12](speedup_audit/deep_mine.md) | bit-identical | measured | the tree structure is recovered from the node names by quadratic string scans | done |
| [MINE-13](speedup_audit/deep_mine.md) | bit-identical | measured | the `(N, K, C)` array is built for every rule and is the memory ceiling | (a), (b) done; (c) done for the Dempster and incremental products, open for the other rules |
| [MINE-14](speedup_audit/deep_mine.md) | bit-identical | measured, code reading | `hybrid` recomputes the cautious mass of shared ancestors for every leaf | done |
| [GA-01](speedup_audit/ga_classifier.md) | bit-identical | measured | The partitions of every feature are decoded for each candidate, although only the used ones are read | done |
| [GA-02](speedup_audit/ga_classifier.md) | bit-identical | measured | No membership reuse between candidates under optimised partitions; a per-feature key makes it exact | exact, not faster: dropped |
| [GA-03](speedup_audit/ga_classifier.md) | bit-identical | measured | No firing reuse under optimised partitions; a composite key extends B04 exactly | done |
| [GA-04](speedup_audit/ga_classifier.md) | bit-identical | measured | Fit-constant work repeated per candidate in the membership step (clip, categorical terms, unread terms) | done (with GA-13) |
| [GA-05](speedup_audit/ga_classifier.md) | bit-identical | code reading | Finalising an incumbent costs 4 to 12 candidate evaluations and is charged against the time budget | reduced by GA-06, EVAL-26, EVAL-01 and EVAL-02 (a finalisation on credit-g takes a third of the time); still charged |
| [GA-06](speedup_audit/ga_classifier.md) | bit-identical | measured | Every incumbent keeps a private copy of the training data | done |
| [GA-07](speedup_audit/ga_classifier.md) | bit-identical | measured | The genotype cache (B02) is bypassed by configurations where it would be exact | (a) and (b) done; (c), custom losses, for sign-off |
| [GA-12](speedup_audit/ga_classifier.md) | bit-identical | code reading | General Type-2 fits, and fits with non-numeric labels, never consult the genotype cache that is installed | done |
| [GA-08](speedup_audit/ga_classifier.md) | bit-identical | measured | Custom-loss route: object decoding, rule weights and firing recomputed about five times per candidate | done for the built-in objective; custom losses for sign-off (exact only while a loss does not edit what it is handed) |
| [GA-09](speedup_audit/ga_classifier.md) | bit-identical | measured | Each decoded term is built twice as a Python object (raw, then normalised) | done |
| [GA-13](speedup_audit/ga_classifier.md) | bit-identical | measured | Score the candidate on a rule-major table built by left-to-right products of membership rows | done |
| [GA-14](speedup_audit/ga_classifier.md) | bit-identical | measured | The second dominance and association pass after pruning recomputes what the first pass holds (Type-1) | done |
| [GA-15](speedup_audit/ga_classifier.md) | bit-identical | measured | `_decode_condition_rows` overhead on small data | done |
| [GA-16](speedup_audit/ga_classifier.md) | bit-identical | measured | `_dominance` copies the firing table three times per pass; class masks are rebuilt per candidate | done (with GA-13) |
| [GA-11](speedup_audit/ga_classifier.md) | bit-identical | measured | The Type-2 denominator's per-rule strided sums have an exact vectorised form | exact, not faster: dropped |
| [GA-18](speedup_audit/ga_classifier.md) | bit-identical | code reading | Duplicate-rule detection in `_decode_population` is quadratic in the rules | done |
| [GA-19](speedup_audit/ga_classifier.md) | method change | measured | Between a quarter and two thirds of each generation's offspring are exact copies of scored genotypes | decision |
| [GA-17](speedup_audit/ga_classifier.md) | method change | measured | pymoo's import and set-up are charged to the first fit's time budget (cross-reference to HARN-08) | decision |
| [GA-10](speedup_audit/ga_classifier.md) | bit-identical | code reading | `ExploreRuleBases` rebuilds fit-constant structures and firing columns for every candidate | done |
| [GA-20](speedup_audit/ga_classifier.md) | method change | grid record, code reading | The growing-data schedule is tied to `n_gen`, so it cannot be used by an anytime run | decision |
| [REG-01](speedup_audit/regression.md) | bit-identical | measured | gather the firing columns with `take` on a (terms, samples) table | done |
| [REG-02](speedup_audit/regression.md) | bit-identical | measured | keep firing columns between candidates and gather each distinct rule once per population (B04, C01) | exact, not faster: dropped |
| [REG-03](speedup_audit/regression.md) | bit-identical | measured | decode the whole population at once (C01, first half) | done |
| [REG-04](speedup_audit/regression.md) | bit-identical | measured | Mamdani aggregation with a running maximum instead of a samples x sets x universe block | done |
| [REG-05](speedup_audit/regression.md) | bit-identical | measured | sufficient mode without the samples x rules winner matrix | done |
| [REG-06](speedup_audit/regression.md) | bit-identical | measured | memoise repeated genotypes, across and within populations (B02, B03) | done |
| [REG-07](speedup_audit/regression.md) | bit-identical / rounding-only | measured | the `firing[covered]` copy before the product | open; part needs a decision |
| [REG-08](speedup_audit/regression.md) | bit-identical | measured | clip the quotient before the masked assignment | exact, not faster: dropped |
| [REG-09](speedup_audit/regression.md) | bit-identical | measured | repeated-rule detection for `unique_antecedents` from row keys | done |
| [REG-10](speedup_audit/regression.md) | bit-identical | measured, code reading | `predict` validates X three times and walks the rules in Python | done |
| [REG-11](speedup_audit/regression.md) | bit-identical | code reading | the PyTorch objective does work it does not use (code reading only) | done |
| [REG-12](speedup_audit/regression.md) | bit-identical | code reading | independent candidates on threads | open |
| [REG-13](speedup_audit/regression.md) | bit-identical | measured | Mamdani output curves: one Python call per output set per candidate | exact, not faster: dropped |
| [REG-14](speedup_audit/regression.md) | bit-identical | code reading | candidates without an active rule (A09) | exact, not faster: dropped |
| [REG-15](speedup_audit/regression.md) | bit-identical / rounding-only | code reading | memory per candidate and a streamed objective (C03) | open; part needs a decision |
| [REG-16](speedup_audit/regression.md) | rounding-only / method change | code reading | numerics-changing options (listed, not recommended as exact) | decision |
| [REG-17](speedup_audit/regression.md) | bit-identical | measured | `sklearn.metrics` is imported for one call in `score`, and again through `utils` | done |
| [REG-18](speedup_audit/regression.md) | method change | measured | the memo of `mixture_search` ignores the fuzzy partitions (wrong scores; bug, recorded not fixed) | fixed |
| [REG-19](speedup_audit/regression.md) | method change | measured | the L-BFGS-B fit itself (numerics-changing options only) | decision |
| [REG-20](speedup_audit/regression.md) | bit-identical | measured | look the candidate up by genotype before decoding it | done |
| [REG-21](speedup_audit/regression.md) | bit-identical / rounding-only | measured | `np.unique(firing, axis=0)` when no firing row repeats | open; part needs a decision |
| [REG-22](speedup_audit/regression.md) | bit-identical | measured | winning-rule pruning computes the firing twice and scores a model nobody reads | open (exact and 1.03x to 1.05x faster, but it copied the pruning of score_rulebase; to be redone sharing it) |
| [REG-23](speedup_audit/regression.md) | bit-identical / method change | measured | `consequent_centroid_r` / `_l` do not terminate on ordinary rule bases (hang; recorded, not fixed) | fixed |
| [REG-24](speedup_audit/regression.md) | rounding-only | measured | one Python call of `consequent_centroid` per sample | decision |
| [REG-25](speedup_audit/regression.md) | bit-identical | measured | the switch point of `compute_centroid_t2_l` / `_r` by comparison of the whole grid | done (the closed form had replaced the search; the shared work is done once) |
| [REG-26](speedup_audit/regression.md) | method change | code reading | the centroid grid length depends on the unit of the consequent (complexity trap) | decision |
| [REG-27](speedup_audit/regression.md) | bit-identical | measured | every step converts the connections and builds a `pd.Series` that the loops discard | done |
| [REG-28](speedup_audit/regression.md) | bit-identical / rounding-only | measured | `study_attractors_FCM` simulates the initial states one at a time | exact part not faster: dropped; the batched product needs a decision |
| [REG-29](speedup_audit/regression.md) | bit-identical | measured | pandas is imported for one optional `pd.Series` | done |
| [RULES-01](speedup_audit/rules_sets.md) | bit-identical | measured | Fire the genetic search's candidates with slot-by-slot products instead of pack + take + prod | done (with GA-13) |
| [RULES-02](speedup_audit/rules_sets.md) | bit-identical | measured | Fuzzify only the (feature, term) pairs a candidate's rules read, not every term of every used feature | done (with GA-13) |
| [RULES-03](speedup_audit/rules_sets.md) | bit-identical | measured | One slot-product kernel for inference; today dense rules loop in Python and sparse rules pay more | done |
| [RULES-04](speedup_audit/rules_sets.md) | bit-identical | measured | Finalization fuzzifies every feature although the rules use a few | done (as EVAL-26) |
| [RULES-05](speedup_audit/rules_sets.md) | bit-identical | measured | `R x d` Python scans of the antecedents on every inference call | exact, not faster: dropped |
| [RULES-06](speedup_audit/rules_sets.md) | bit-identical | measured | Rule text rebuilds the list of all term names for every condition | done |
| [RULES-07](speedup_audit/rules_sets.md) | bit-identical | measured | `_winning_rules` reads the association matrix twice | exact, not faster: dropped (at most 1.9% of a predict) |
| [RULES-08](speedup_audit/rules_sets.md) | bit-identical | measured | A deep copy of a `MasterRuleBase` stops sharing memberships between its rule bases | done |
| [RULES-09](speedup_audit/rules_sets.md) | bit-identical | measured | Rule identity and duplicate removal cost `O(R x d)` for sparse rules | decision (exact; faster for sparse rules, 3x to 11x slower to hash dense ones) |
| [RULES-10](speedup_audit/rules_sets.md) | bit-identical | code reading | Crisp rule bases multiply 0.0/1.0 floats (unmeasured) | not faster: dropped |
| [RULES-11](speedup_audit/rules_sets.md) | none (no change proposed) | code reading | Complexity traps and small wastes on cold paths | open (no change proposed) |
| [SETS-01](speedup_audit/rules_sets.md) | bit-identical | measured | `trapezoidal_membership` allocates six arrays per call | done |
| [SETS-02](speedup_audit/rules_sets.md) | bit-identical | measured | `_term_memberships` clips to the domain and stacks on every call | done |
| [SETS-03](speedup_audit/rules_sets.md) | bit-identical | measured | Interval variables rebuild their bound arrays and compare every term on every call | exact, not faster on model routes: dropped |
| [SETS-04](speedup_audit/rules_sets.md) | bit-identical | measured | `pandas` is imported for three `isinstance` checks | done |
| [SETS-05](speedup_audit/rules_sets.md) | none (no change proposed) | code reading | Per-call overheads of interval Type-2, categorical-on-Series and product sets | open (no change proposed) |
| [SETS-06](speedup_audit/rules_sets.md) | bit-identical | code reading | General Type-2 sets: per-alpha loops and repeated secondary memberships | done |
| [SETS-07](speedup_audit/rules_sets.md) | rounding-only / method change | code reading | float32 memberships and firing strengths (changes results; listed, not proposed) | decision |
| [UTILS-01](speedup_audit/rules_sets.md) | bit-identical | measured | `detect_categorical_mask` loops over the columns in pandas | done |
| [UTILS-02](speedup_audit/rules_sets.md) | bit-identical | measured | Quantiles through `np.nanpercentile(axis=0)` | done |
| [UTILS-03](speedup_audit/rules_sets.md) | bit-identical | measured | `import ex_fuzzy.utils` imports scikit-learn's metrics for one helper | not needed: dropped (eval_rules no longer loads scikit-learn) |
| [UTILS-04](speedup_audit/rules_sets.md) | none (no change proposed) | code reading | Complexity traps (cold) | open (no change proposed) |
| [UTILS-05](speedup_audit/rules_sets.md) | method change | code reading | Quantiles from a subsample of long data (changes results; listed, not proposed) | decision |
| [PROT-01](speedup_audit/protocol.md) | bit-identical | measured | one model on one fold has its firing matrix computed 5-6 times by `rule_report` and twice by `rule_evidence` | done |
| [PROT-02](speedup_audit/protocol.md) | bit-identical | measured | the Monte Carlo test builds an index matrix, gathers the labels through it, and copies the rules' firing columns in every chunk | done |
| [PROT-03](speedup_audit/protocol.md) | method change | measured | 71% of the Monte Carlo test is `Generator.permuted` shuffling every label 1999 times; only other draws make that cheaper | decision |
| [PROT-04](speedup_audit/protocol.md) | bit-identical | measured | `rule_evidence` fires the whole model a second time to count the samples covered by significant rules | done |
| [PROT-05](speedup_audit/protocol.md) | rounding-only | measured | the exact test is SciPy's `hypergeom.logsf`, a Python iteration per rule over up to `coverage` terms | decision |
| [PROT-06](speedup_audit/protocol.md) | bit-identical | measured | support and confidence go through `evalRuleBase`, a Python iteration per rule that compares all the labels | done |
| [PROT-07](speedup_audit/protocol.md) | bit-identical | measured | `_enrichment_sums` keeps and copies every firing column to find out that none is fuzzy, and reads each block six times | done |
| [PROT-08](speedup_audit/protocol.md) | bit-identical | measured | labels become class indexes through a Python dict lookup per sample, in every call | done |
| [PROT-09](speedup_audit/protocol.md) | bit-identical | measured | `_predictive` pays scikit-learn's validation for `log_loss` and one `roc_auc_score` per class | exact, not faster: dropped |
| [PROT-10](speedup_audit/protocol.md) | bit-identical / method change | code reading | `null_calibration` runs the full naive evidence, Monte Carlo included, for every refit on shuffled labels | (a), (b) done; (c) needs a decision |
| [PROT-11](speedup_audit/protocol.md) | bit-identical | code reading | the stability comparison is O(n x R_a x R_b) per pair of fits over dense firing matrices kept for every fit | done |
| [IMP-01](speedup_audit/protocol.md) | bit-identical | measured | every public method prepares the inputs and fires the rules on its own; nothing computed can be handed in | done (with PROT-01), except `surrogate_fidelity` |
| [IMP-02](speedup_audit/protocol.md) | bit-identical | measured | an imported tree is evaluated as R independent rules into an n x R float64 matrix, where a walk gives the leaf of each sample | done |
| [IMP-03](speedup_audit/protocol.md) | bit-identical | measured | the rule form of a fuzzy tree evaluates every shared test once per term that contains it | done |
| [IMP-04](speedup_audit/protocol.md) | bit-identical | measured | a one-vs-rest model fires every member for each of `predict`, `predict_proba` and `rule_importance`, beside the union rule base | done for crisp members (linguistic members fire the union) |
| [IMP-05](speedup_audit/protocol.md) | bit-identical | measured | the rule format is chosen for memory only; on wide data dense rules cost R x d Python operations in every firing, import, size count and save | done |
| [IMP-06](speedup_audit/protocol.md) | bit-identical | measured | save and load write and parse a code per feature for dense rules, and a one-vs-rest model is serialised twice | done |
| [IMP-07](speedup_audit/protocol.md) | bit-identical | measured | `as_rule_classifier` rebuilds the rule form on every call, and the fuzzy importers key their terms by formatted text | (a) done; (b), keeping the rule form between calls, open |
| [IMP-08](speedup_audit/protocol.md) | bit-identical | code reading | `predict_proba` of a winning-rule model without rule distributions copies the columns of each class | exact, not faster: dropped |
| [IMP-09](speedup_audit/protocol.md) | bit-identical | code reading | snapping recomputes a variable's memberships for each distinct interval, though they do not depend on it | done |
| [IMP-10](speedup_audit/protocol.md) | bit-identical | measured | small per-rule and per-tree overheads of the exact importers | done |
| [ADAPT-01](speedup_audit/protocol.md) | bit-identical | measured, code reading | per-test and per-condition overheads of the importers | exact, not faster on whole imports: dropped |
| [EVAL-01](speedup_audit/evaluation.md) | bit-identical | measured | support and confidence are reduced 6 times per finalization; once is enough | done (survivors' weights kept for Type-1 only) |
| [EVAL-02](speedup_audit/evaluation.md) | bit-identical | measured | per-rule accuracy calls sklearn once per rule and computes the winners twice | done |
| [EVAL-03](speedup_audit/evaluation.md) | bit-identical | measured | finalization fires the rule base 3 times and copies X; 1 firing is enough | the copy of X and one firing done (GA-06); handing the survivors' firing to the scope exact, 1.01x to 1.02x: dropped |
| [EVAL-26](speedup_audit/evaluation.md) | bit-identical | measured | on wide data, finalization fuzzifies every feature for rules that use a few (call site, cross-reference) | done |
| [EVAL-27](speedup_audit/evaluation.md) | bit-identical | measured | Type-2 rule bases fire through a kernel that costs rules x features, not conditions (cross-reference) | not faster: dropped |
| [EVAL-04](speedup_audit/evaluation.md) | bit-identical | measured | the object fallback evaluates every candidate three times over | the built-in objective runs in a scope since GA-08; `mcc_loss` and `score_rulebase_objects` not done (other files); the rest exact, not faster on a fit: dropped |
| [EVAL-05](speedup_audit/evaluation.md) | bit-identical | measured | bootstrap intervals fire the model once per draw and hold every resampled copy of X | done |
| [EVAL-06](speedup_audit/evaluation.md) | bit-identical | measured | support and confidence loops rebuild the class mask per rule; the grouped kernel exists | done |
| [EVAL-07](speedup_audit/evaluation.md) | bit-identical | grid record, code reading | `rule_report` asks the evaluator for firing it already has (cross-reference) | done (already one firing since PROT-01 and IMP-04; tests added) |
| [EVAL-08](speedup_audit/evaluation.md) | bit-identical | code reading | small per-call waste | exact, not faster on a fit: dropped |
| [EVAL-09](speedup_audit/evaluation.md) | bit-identical | measured | the original prediction is recomputed r + 1 times per test and per rule | done |
| [EVAL-10](speedup_audit/evaluation.md) | bit-identical | measured | column tests copy X, permute unused columns and re-fuzzify on every draw | done |
| [EVAL-11](speedup_audit/evaluation.md) | method change | code reading | rule-wise column test draws a fresh set of permuted datasets per rule (method change) | decision |
| [EVAL-12](speedup_audit/evaluation.md) | bit-identical | measured | random rules are drawn with one O(d) generator call per antecedent (quadratic in features) | done |
| [EVAL-13](speedup_audit/evaluation.md) | bit-identical | measured | every random rule re-evaluates memberships that do not depend on the rule or the labels | done |
| [EVAL-14](speedup_audit/evaluation.md) | bit-identical | measured | the refits are independent and serial; nothing blocks a process pool | open |
| [EVAL-15](speedup_audit/evaluation.md) | bit-identical | measured | the summary derives every rule base's keys twice and the variables' spec once per fit | done |
| [EVAL-16](speedup_audit/evaluation.md) | bit-identical | measured | prediction sets are built with a Python loop over samples x classes | done |
| [EVAL-17](speedup_audit/evaluation.md) | bit-identical | measured | rule-level explanations loop over samples x rules and fire the model twice | done |
| [EVAL-18](speedup_audit/evaluation.md) | bit-identical | measured | calibration fires the model twice on the calibration set | done |
| [EVAL-19](speedup_audit/evaluation.md) | bit-identical | measured | dense loading builds two float arrays of d per rule and converts them element by element | done |
| [EVAL-20](speedup_audit/evaluation.md) | bit-identical | measured | three regex calls per condition, two of them for a clause that is usually absent | done |
| [EVAL-21](speedup_audit/evaluation.md) | bit-identical | measured | the rule matrix is filled one pandas cell at a time | done |
| [EVAL-22](speedup_audit/evaluation.md) | bit-identical | measured | useless columns are dropped one at a time (quadratic in features) | done |
| [EVAL-23](speedup_audit/evaluation.md) | bit-identical | code reading | the report predicts each split twice | done |
| [EVAL-24](speedup_audit/evaluation.md) | bit-identical | measured | modules that need no estimator import scikit-learn (and unused pandas) at top level | done |
| [EVAL-25](speedup_audit/evaluation.md) | bit-identical | measured | pandas is most of the import of the inference-only modules (cross-reference) | done |
| [HARN-01](speedup_audit/harness_build.md) | bit-identical | measured | the benchmark builds FERL with its Python backend although the compiled kernel is built | open |
| [HARN-02](speedup_audit/harness_build.md) | method change | measured | the one-thread rule is enforced for OpenMP only, by the order of two imports, and not recorded | decision |
| [HARN-03](speedup_audit/harness_build.md) | bit-identical | code reading | a unit that ends its process without a result costs a worker, or is rerun without end | done (defect fixed) |
| [HARN-04](speedup_audit/harness_build.md) | method change | measured | validation scoring computes four metrics through scikit-learn on the clock | decision |
| [HARN-05](speedup_audit/harness_build.md) | bit-identical | measured | a prepared-split cache across the 13 learners of a split would save little | open |
| [HARN-06](speedup_audit/harness_build.md) | bit-identical | measured | `prepare_split` encodes the training fold twice and finds constant columns by sorting each column | done |
| [HARN-07](speedup_audit/harness_build.md) | bit-identical | measured | every isolated child rescans the grid from its first unit | done |
| [HARN-08](speedup_audit/harness_build.md) | method change | measured | the first configuration is charged for one-off imports and warm-up | decision |
| [HARN-09](speedup_audit/harness_build.md) | bit-identical | measured | small uncharged repeats inside a unit | not worth it: dropped (milliseconds per unit, uncharged) |
| [HARN-10](speedup_audit/harness_build.md) | bit-identical | code reading | a process that has already run fits may run the next more slowly (unconfirmed inside a unit) | open |
| [HARN-11](speedup_audit/harness_build.md) | method change | grid record | the time a unit spends past T is the protocol's, and it is where the grid's extra wall time is | decision |
| [BUILD-01](speedup_audit/harness_build.md) | bit-identical | measured, code reading | the FERL kernel cannot reach a user through a wheel, and an isolated build with the switch on fails | open |
| [BUILD-02](speedup_audit/harness_build.md) | rounding-only | measured | NumPy and SciPy run on Accelerate here, so BLAS products round by machine and escape the thread limit | decision |
| [BUILD-03](speedup_audit/harness_build.md) | bit-identical | measured | the kernel's gain shrinks with the number of classes, and its wrapper is half the call on small folds | open |
| [BUILD-04](speedup_audit/harness_build.md) | bit-identical | code reading | the performance page covers the genetic classifier only | open |

## How an item is implemented

1. One item, or a group the detail file ties together, per change. Bit-identical items only, unless the maintainer
   decided otherwise.
2. The oracle is the code before the change (`git archive <commit>` into a scratch folder, imported under its own
   path), never a re-implementation. Any script that compares the two asserts which `ex_fuzzy/__init__.py` each side
   imported: the editable install points at the working tree.
3. Identity is shown on models and predictions, over seeds, criteria and data with ties, and a test in `tests/` pins
   it. The test must fail when the change is deliberately broken.
4. Code that depends on NumPy's internal order (pairwise sums, `choice`) carries a test against NumPy itself.
5. The ratio is measured old against new, interleaved, one thread. Until the fast cores are free it is recorded as
   provisional. An exact change that is not faster is dropped and the log says so.
6. One commit per item. The changelog, the index and the log below are updated when a file's series of items has
   landed, in one further commit.
7. After a learner's items are in: the configuration-level identity check against the lite grid's units
   (`config_identity.py` in the benchmark's work folder), and timings on the fast cores.

## Implementation log

The equal-time full grid of 2026-12-13 runs at commit 27242fd, before any item of this catalogue: its numbers do
not include these speed-ups. Ratios are old time over new time for a whole fit unless stated; "efficiency cores"
means background priority on a loaded machine, provisional until measured on idle fast cores.

| Date | IDs | Commit | Identity shown on | Ratio (conditions) |
| --- | --- | --- | --- | --- |
| 2026-12-14 | DEEP-03, DEEP-05 (a), (b) | 3ad6368 | Trees node by node, `predict_proba`, activation matrices and the generator state on 322 cases (both criteria, `n_boot` 10/25/50, fixed width, 2 to 8 classes, ties, constant and binary columns, string labels, 4-row inputs, six real tasks) and on six larger ones (7,000 to 20,000 rows, up to 16 classes). | 0.95x to 1.09x (efficiency cores): no gain alone, kept because the next three need the orders. |
| 2026-12-14 | DEEP-02 | e7ad559 | As above, and the draws against `Generator.choice` with the generator's next output. | 1.23x to 1.45x cumulative (efficiency cores). |
| 2026-12-14 | DEEP-01 | c9fb087 | As above; 54 test cases against resampling one replicate at a time. | 1.99x to 2.72x cumulative (efficiency cores). |
| 2026-12-14 | DEEP-04 | 02499b2 | As above; 27 test cases against the loop over features, with duplicate columns and forced chunks. | 2.26x to 3.40x cumulative (efficiency cores). |
| 2026-12-14 | DEEP-07 | f0f68a7 | `predict_proba` and `node_activation_matrix` with and without masks and NaN cells. | Prediction 1.2x to 2.5x; whole series 1.4x to 4.2x on the six larger cases, 2.0x on 6,000 rows of GiveMeSomeCredit, 2.3x on heloc (efficiency cores). |
| 2026-12-14 | MINE-07 | de78580 | Pools field by field on five tasks; then, for the series: the selected mask, the generator state and every scored population on 532 cases (pools of real tasks and synthetic ones, run lengths 1 to 200, negative weights, repeated samples), 54 whole fits by the implementer, and by the coordinator 14 larger fits (5,000 to 8,000 rows of SDSS17, customer_satisfaction and APSFailure, splice, MIC, anneal, heloc, both modes) and 48 fits of 60 to 905 rows. | Pre-screen step 1.7x to 2.1x (efficiency cores); nothing for the search. |
| 2026-12-14 | MINE-01 | 1b5066d | As above; the additive order against `np.add.reduceat` for run lengths 1 to 300. | Search 3.4x to 5.8x on heloc, splice, 8,000 rows of SDSS17 and credit-g (efficiency cores). |
| 2026-12-14 | MINE-02 | afa58cf | As above; a test checks that no mask is scored twice. | Search a further 1.3x to 3.3x on the same tasks; 0.93x (within noise) on credit-g, additive. |
| 2026-12-14 | MINE-03 | 5a60dd2 | As above; grouping against a byte comparison of the columns. | Search a further 1.2x to 2.7x on heloc, SDSS17 and credit-g; none on splice (79% distinct samples). |
| 2026-12-14 | MINE-01 (size rule) | 4f780e5 | Both routes forced on each side of the limit, with the route asserted. | Whole series, default fit: 2.8x to 7.8x on six tasks of 400 to 8,000 rows (2.5x to 9.0x with other settings), 1.4x to 1.5x on 5,000 rows of APSFailure (mutual information dominates), 0.8x to 1.5x (noise around 1) under 250 rows (efficiency cores). |
| 2026-12-14 | FERL-01 | 5aa38f9 | Trees node by node, `predict` and `predict_proba` in the four prediction modes, the evidence outputs, the rule form, pickles and the generator state on 292 cases (three split settings, both backends, options, sampled splits, real tasks), and by the coordinator 21 larger fits (up to 20,000 rows, 128 columns, 8 classes). | Gini fits 1.10x to 1.70x (1.70x at 20,000 rows); nothing elsewhere (CPU time, efficiency cores). |
| 2026-12-14 | FERL-25 | dcb18d2 | As above; a test against the full computation for candidates without membership. | Fixed CCI fits 1.53x to 1.62x on MIC, splice and a 4,000 x 100 problem. |
| 2026-12-14 | FERL-02 | 11a5768 | As above; every scan of a fit against a scan that scores each candidate from scratch. | A further 1.30x to 1.69x. |
| 2026-12-14 | FERL-03 | defdb91 | As above; memberships that are positive but tiny stay in the support. | A further 1.71x to 1.79x. |
| 2026-12-14 | FERL-09 | a8456a1 | As above; sampled scans are not kept and every scan draws. | Gini fits a further 1.61x to 1.93x. |
| 2026-12-14 | FERL-04 | 4f6dc93 | As above; the draws against `Generator.choice` with the generator's state; the cut from counts against sorting the resample. | Learned splits 1.76x to 2.34x. Whole series (CPU time): fixed CCI 3.5x to 4.9x on the three problems and 2.7x to 7.6x on the larger cases, Gini 2.0x to 2.9x (1.2x with multiway splits), learned 1.7x to 2.3x (none with a fixed width). |
| 2026-12-14 | MINE-08 (a), (b) | 1b9344a | `class_features_` and every feature score, the mined pools field by field, and whole fits (selected rules, weights, predictions, probabilities) on about 170 cases; by the coordinator 14 larger fits in both rule modes (479 to 8,000 rows, 2 to 8 classes, up to 338 columns). A test pins that discrete columns are recomputed (their last bit differs between the two labellings). | Default fits 1.50x to 1.68x on three two-class tasks (CPU time, efficiency cores); (a) alone nothing. |
| 2026-12-14 | MINE-06 (a) | 5f948de | As above; the pool kept for the next class is not changed by the first. | Default fits a further 1.04x to 1.17x on two-class tasks; 1.83x to 2.00x with 16 features per class and 4 conditions. |
| 2026-12-14 | MINE-06 (b) | fec67a3 | As above; `only_class` against filtering the full pool on 518 cases, and by the coordinator on the mining calls of five fits. | Mining stage 2.05x (MIC, 8 classes), 1.87x (anneal, 5), 1.06x to 1.18x (3 classes); under the noise on a whole fit. |
| 2026-12-14 | MINE-06 (c) | not committed | Exact (snapshot `15-MINE-06c`). | 1.00x to 1.04x on six fits: dropped. |
| 2026-12-14 | GA-01 | 69bdc07 | Every candidate's score bit for bit (recorded chromosomes of real fits, changed copies, random ones, degenerate partitions, genes outside the bounds), and whole fits (model leaf by leaf, predictions, probabilities, search log, incumbents, generator state) on 218 cases by the implementer; by the coordinator 28 whole fits on the tip, 31 on the second snapshot and 10 on the first (up to 25,000 rows, 338 columns, 8 classes; `ds_mode` 0/1/2, unknown class, fixed partitions, Type-2, float32, 99 and 100 rows, narrow problems where the dense decoder takes over), each with the sequence of chromosomes scored and 370 to 800 rescored chromosomes. | Fits 1.16x at 338 columns (2.2x per candidate at 1,700, implementer-reported); 1.01x to 1.06x on narrow data (CPU time, efficiency cores). |
| 2026-12-14 | GA-13 (with GA-04, GA-16, RULES-01, RULES-02) | 889585a | As above; the rule-major kernel against the gather, the dominance on both layouts, the route on each side of 100 rows, the constants following the rows. | Fits a further 1.64x to 2.68x; per candidate 1.9x (credit-g) and 2.5x (heloc), interleaved. Whole series against the original: 1.8x to 3.9x on ten tasks from 479 rows, 1.2x at 100 rows. |
| 2026-12-14 | GA-14 | 5614599 | As above; the survivors after pruning with none, some and all rules pruned. | Per candidate 1.06x to 1.15x on fixed partitions and under 100 rows (interleaved; the snapshot before it measures 1.00x there). Not visible on whole fits, whose timings moved by 15% between snapshots that share that code. |
| 2026-12-14 | PROT-02 | 88da2e8 | The permuted labels, the generator's state afterwards and the p-values on six Monte Carlo problems (533 to 40,533 samples, 3 to 300 rules, 2 to 8 classes); then, for the series, the report and the evidence of 30 models (trees, ensembles, one-vs-rest, FERL, DeepFERL, Mine+Search, genetic Type-1, Type-2 and mixture, imodels) on training rows, held-out rows and labels the model never saw, with small firing blocks, both branches of `max_kept_entries`, saved and loaded models. | The Monte Carlo test alone 1.04x to 1.27x. |
| 2026-12-14 | PROT-04 | bb35fa8 | As above. | Evidence 1.07x to 1.68x cumulative. |
| 2026-12-14 | PROT-01 (with IMP-01) | 1a44cf0 | As above; the report and the evidence with the firing handed in. | Report 1.2x to 4.3x cumulative; the evidence as before. |
| 2026-12-14 | IMP-02 | 1ec3d2e | As above; the firing matrix, predictions and winners of imported trees and ensembles against the rules evaluated as rules. | Whole series: report 2.2x to 12.1x for trees of 30 to 400 leaves, 1.8x to 5.0x for ensembles, 1.1x to 3.1x for the other models; evidence 1.6x to 4.6x, 1.2x to 1.9x and 1.03x to 1.4x (CPU time, efficiency cores, one run each). |
| 2026-12-14 | (hardening of PROT-01) | 6575df9 | The 30 models again; a column-major firing, one cut out of a larger array and a list give the report of the model's own matrix. | No measurable cost (scoring in four blocks, interleaved). |
| 2026-12-14 | (FERL node list, a defect) | fa66e8f | 30 fits (16 fixed/CCI, 5 learned, 9 Gini; both backends, sampled, multiway, coverage, up to 60,000 rows): tree, every attribute and the predictions in the four modes against the old model with its node list rebuilt; pruned fits in the four modes against the old class patched to drop the list (37 identical, 3 raise the same error). | Not a speed item: 0.92x to 1.02x. |
| 2026-12-14 | REG-01 | d140df7 | 55 whole fits of `BaseFuzzyRulesRegressor` per snapshot against 27242fd: every population the optimiser asked about and its objective values, every attribute of the fitted model, predictions on training and held-out rows, single chromosomes predicted alone (crisp and fuzzy, both rule modes, tolerance, ordinal, unique antecedents, sparse and dense rules, given partitions, 1 to 60 rules, 60 to 20,000 rows, 1 to 2,000 features; ten small problems that took the dense gather with 9 to 40 rules). The PyTorch objective on 22 problems x 3 chunkings, final state. | Whole fits against the commit before: crisp 1.06x to 2.50x, fuzzy 0.98x to 1.10x. |
| 2026-12-14 | REG-03 | f53fd30 | As above. | Whole fits 1.03x to 1.46x. |
| 2026-12-14 | REG-04 | ce34626 | As above. | The objective alone, fuzzy: 1.23x to 1.41x on four shapes, 1.03x at 200 x 8, 0.97x at 3,000 x 8 with 60 rules and 5 output sets (0.95x on the whole fit there). |
| 2026-12-14 | REG-05 | 1aa4377 | As above. | Crisp sufficient fits 1.24x (800 x 10) and 1.52x (20,000 x 8). |
| 2026-12-14 | REG-06 | db5eeb8 | As above. | Whole fits 1.02x to 1.17x; the objective alone 1.01x to 1.28x. Through this commit, whole fits 1.14x to 3.26x against the start of the wave. |
| 2026-12-14 | REG-09 | d8912bf, tests c47ae5e, knob removed 442c4c4 | As above; 11 of the fits with `unique_antecedents`, two of them on wide data where the row comparison runs for every population. | The objective alone with `unique_antecedents`: 1.01x (10,000 x 8) to 1.54x (200 x 8). |
| 2026-12-14 | GA-03 | c1f1757 | `ga_verify.py`: 31 whole fits against 27242fd (chromosomes asked, rule base leaf by leaf, predictions, probabilities, about 200 rescored chromosomes per fit) on each snapshot; `ga2_model_walk.py`: every attribute of 12 fitted classifiers and their problems, and the warnings; inside the fit scope, about 125,000 scores in five orders and three cache budgets on 13 cases, with gene changes that must and must not invalidate a row. | Per candidate 1.17x to 1.67x (six cases); whole fits 1.15x to 1.36x (four tasks, five rounds); the wave as a whole 1.19x to 1.47x on those fits. |
| 2026-12-14 | GA-09 | c6bcdf8 | As GA-03. The divide warning of a degenerate partition comes once per feature, not per term (2,726 instead of 8,046 over 6,253 rescored chromosomes); values equal. | Per candidate 1.02x to 1.24x on four cases; credit-g 0.96x to 1.08x over six alternating rounds (0.99x minimum against minimum), with ds_mode=2 1.02x to 1.08x. |
| 2026-12-14 | GA-15 | 574a237 | As GA-03. | Decoding 1.24x to 1.36x (six cases), 1.30x to 1.41x on fixed partitions and under 100 rows, where the score is 1.04x to 1.06x (five alternating rounds; whole fits there read 0.84x to 0.90x at this step and 1.40x at GA-03, which does not act there: noise). |
| 2026-12-14 | EVAL-05 | f683d77 | `eval_verify.py`: the function run on 27242fd and on the new code with the same seeds on real tasks (results by bits and type, errors by type and message, attributes left on the rules, the global generator's state), with repeated calls on other data, on the array changed in place and on a changed model: 136 cases (20 the same error). Implementer: 302. | 3.4x to 6.7x (133 to 3,000 rows, 30 and 100 draws). |
| 2026-12-14 | EVAL-09 | 89e9208 | As above: 240 cases for the four permutation tests (5 the same error). Implementer: 379. | `permutation_labels_test` 2.1x to 3.6x; `rulewise_label_permutation_test` 4.4x to 10.2x. |
| 2026-12-14 | EVAL-10 | 9e09bc4 | As EVAL-09. | 1.5x to 2.2x. |
| 2026-12-14 | EVAL-12 | d22012f | As above: 85 cases (27 the same IndexError, see the defects). Implementer: 277. | `generate_random_rules` 1.9x (4 variables) to 55x (300); `generate_null_distribution` 1.3x to 1.7x. |
| 2026-12-14 | EVAL-13 | fb8e6ec | As EVAL-12. | `generate_null_distribution` 3.6x to 6.2x on top of EVAL-12. |
| 2026-12-14 | EVAL-15 | 02bec1f | As above: 81 cases (41 the same error, 29 of them because of categorical variables, see the defects). Implementer: 1,047. | Summary 1.3x to 1.4x (2 fits), 2x (6), 2.2x to 2.4x (30); `check_shared_variables` 0.75x to 0.87x with 2 fits (0.05 to 0.14 ms), 1.7x to 1.9x with 6. |
| 2026-12-14 | EVAL-18 | 9b16769 | As above: 408 cases for the conformal functions (28 the same error). Implementer: 821. | `calibrate` 1.44x to 1.60x. |
| 2026-12-14 | EVAL-16 | 372061f | As EVAL-18. | `predict_set` 3.2x (67 rows) to 25x (3,000 rows); 0.79x to 1.08x with one row (the old loop, under half a millisecond). |
| 2026-12-14 | EVAL-17 | 2be9421 | As EVAL-18. | `predict_set_with_rules` 3.1x to 11.1x on top of EVAL-16 from 67 rows on; 1.45x to 1.67x with one row. |
| 2026-12-14 | EVAL-19 | e57ec75 | As above: 45 cases (10 the same error). Implementer: 169. | Dense loads 1.15x to 1.45x; sparse loads untouched. |
| 2026-12-14 | EVAL-20 | faf0879 | As EVAL-19. | On top of EVAL-19: sparse loads 1.19x to 1.27x, a small dense load 1.39x, large dense loads 1.0x to 1.07x, a sparse load with a clause in every rule 1.03x. |
| 2026-12-14 | EVAL-21 | bfd9370 | As above: 66 cases (1 the same error). Implementer: 120. | 16x to 117x. |
| 2026-12-14 | EVAL-22 | edf67e2 | As EVAL-21. | 3.3x (11 columns) to 8.8x (60); implementer-reported 0.96x with 4 columns. |
| 2026-12-14 | EVAL-23 | 7d885b4 | As above: 60 cases (6 the same error). Implementer: 318. | The report 1.17x to 1.29x. |
| 2026-12-14 | (FERL S1, a defect) | 7ea29ae | `fit_with_pruning` against a reference from the old class: a deep copy of the whole model pruned and scored for every alpha (12 models x 4 modes, 48 equal in alpha, score, tree and predictions; 18 keep fewer leaves than the full tree); pruning called directly after predictions (24 of 24); 30 plain fits against HEAD. | Not a speed item: plain fits 0.99x to 1.08x; one deep copy of the tree per alpha tried. |
| 2026-12-14 | (FERL learned options, a defect) | 66042c5 | 42 learned fits (7 configurations x 4 modes and 2 with `consistent_cci=False`) equal to the old soft fit; refused options and their neighbours; 30 plain fits against HEAD. | Not a speed item. |
| 2026-12-14 | (FERL S2, a defect) | 91f3c1f, tests 1983fc9 | Leaf memberships against the old class used fresh for each call (10 models: quantile, MDLP and given partitions, learned ramps); a fit after lookups; whole-data tables built per fit counted for seven forms of X (one, before and after); 30 plain fits against HEAD; full suite 2617 passed. | Not a speed item. |
| 2026-12-14 | FERL-07 | bd9d032 | The 30 fits, per snapshot; the implementer's 313 cases. | Fixed/CCI 1.10x to 1.30x on five fits, 1.13x on a default fit; learned 1.04x to 1.05x; Gini 0.92x to 1.06x (three rounds, minimum, efficiency cores). |
| 2026-12-14 | FERL-27 | 4f50087 | As above. | Gini 1.42x to 3.31x on three fits; the rest unchanged. |
| 2026-12-14 | FERL-11 | c121498 | As above. | On its own stage (preparing a scan) 4.9x to 9.0x; whole fits of 16 to 30 rules 1.03x (128 features) to 1.34x (8 to 23 features), interleaved. Second wave together: fixed/CCI 1.10x to 1.37x, Gini 1.40x to 3.51x, learned 1.05x to 1.09x. All three rounds against the original: fixed/CCI 2.0x to 9.1x (16 fits), Gini 1.3x to 7.3x (9), learned 1.3x to 2.4x (5), one run each. |
| 2026-12-14 | FERL-15 | dff3b57 | `ferl3_identity.py` against a8aa72f: 348 cases in 64 slices, all identical; `fit_with_pruning` 22 of 22; ten test files. | `predict_proba` 1.52x to 3.66x by mode and tree, `predict_ds` 1.28x to 1.64x, leaf matrix 1.34x to 1.47x (20,000 rows); 200 rows 1.58x to 2.59x. |
| 2026-12-14 | FERL-24 (lookup) | 72af962 | As FERL-15. | 3.7 of 35 microseconds per Cython candidate call removed: at most 3% of a fit (20,133 calls in 2.4 s); a 7.8 s fit measured 1.00x; implementer-reported 1.11x. |
| 2026-12-14 | FERL-14, FERL-17 | not committed | Exact (snapshots `32-FERL-14`, `35-FERL-17`). | Implementer-reported 1.01x to 1.03x and 1.00x to 1.02x: dropped. FERL-14's only sizeable saving (no membership table of the fixed sets in learned mode) would change a test that pins one table build per learned fit. |
| 2026-12-15 | SETS-01 | ceff870 | `inference_identity.py` against 27242fd on HEAD plus the commit: 565 cases, 54,469 comparisons, 0 differences; the brief's test files. | `trapezoidal_membership` 1.2x on 1,000 values, 1.07x on 40,000, 1.36x to 1.49x on a million. |
| 2026-12-15 | SETS-02 | 21c8b7d | As SETS-01. | `_term_memberships` over SETS-01: 1.05x to 1.08x on 1,000 values, 1.12x to 1.40x on 5,000, 1.51x to 1.65x on 40,000. |
| 2026-12-15 | RULES-03 | 6cd3f5a | As SETS-01. | 30-rule bases: T1 dense 1.7x to 2.0x (5,000 x 20), 1.0x (500 x 1,700); T1 sparse 2.9x to 3.9x, 1.2x to 1.3x; IT2 dense 6.6x to 9.5x, 36x to 40x; IT2 sparse 2.2x to 2.9x, 1.3x to 1.4x. Imports, router off: firing 1.8x to 2.4x (20,000 rows), 1.2x to 1.3x (60); predict 1.7x to 2.3x. |
| 2026-12-15 | RULES-06 | d02dd49 | As SETS-01. | `antecedent_text` 1.6x to 2.9x (tree of 400 leaves), 7.2x to 8.2x (forest of 1,600 rules); `print_rules` 1.4x to 2.1x and 3.2x to 3.5x. |
| 2026-12-15 | SETS-03, RULES-07, RULES-05 | not committed | Exact (snapshots `03-SETS-03`, `06-RULES-07`, `05-RULES-05`; 565 cases each). | SETS-03 1.00x on model routes (and a global cache with an edit hook on `intervalFS`); RULES-07 at most 1.9% of a predict (`rules05`/`rules07` bounds in `verify/`); RULES-05 alone, i04 against i05 in one process: 0.82x to 0.87x on a forest of 1,600 rules at 60 rows, 1.00x elsewhere, 1.12x to 1.34x only on 1,700 features. All dropped. |
| 2026-12-15 | GA-12 | 684cf1c | `ga3_identity.py` against 27242fd on HEAD (with the inference wave) plus the commit: 27 cases. | General Type-2 fit 2.89x; other routes 1.04x. |
| 2026-12-15 | GA-08 | 3ac7da3 | 36 cases. Limited by me to the built-in objective: a custom loss that edits its firing scored -132.353 against -132.406 inside the scope. | General Type-2 a further 1.11x; custom loss 1.00x. |
| 2026-12-15 | GA-07 | 07bb6a2 | 41 cases; checkpoint files compared byte for byte. | runner=2 1.72x, NSGA-II 1.53x, checkpoints 1.86x. |
| 2026-12-15 | GA-18 | fba0d12 | 36 cases (21 sizes of decoding, forced batch fits). | Decoding 7.75x (200 rules), 2.09x (30), 1.01x to 1.06x (3 to 5); batched fit of 120 rules 1.23x. |
| 2026-12-15 | GA-10 | c1ef5bb | 218 cases over the wave; my `ga_verify.py` all identical; 22 test files. | Per candidate 2.97x; fit 1.64x, Type-2 1.24x. |
| 2026-12-15 | GA-11 | not committed | Bit-equal on 1,200 random tables (implementer). | Whole Type-2 fits 0.98x to 1.02x: dropped. |
| 2026-12-15 | FERL-23 | 34db7b6 | Against a8aa72f on HEAD plus the commit: 335 of 335 partition cases, the MDLP fits. | `learn_partitions_mdlp` 0.99x to 1.08x continuous, 1.59x binary, 2.88x tied, 2.44x to 2.82x heloc and MIC. |
| 2026-12-15 | FERL-18 | 0af354e | 125 of 125 fits, the bound compared on 1,833 calls. | With coverage_threshold=0.05: fixed CCI 1.27x to 1.30x, Gini on credit-g 15.6x; default threshold 0.99x (not computed). |
| 2026-12-15 | FERL-16 | a5ff30f | 116 of 116 pruning cases; the FERL battery, 81 slices. | `fit_with_pruning`, 60 leaves: 19.2x learned, 6.0x fixed CCI. |
| 2026-12-15 | GA-06 | ccc8fe8 | `fin_identity.py` against 27242fd on HEAD plus the commit: 45 cases (whole fits, every incumbent and Pareto member, exact float types). | Per finalisation 1.01x to 1.02x: one copy of X fewer per finalised model. |
| 2026-12-15 | EVAL-26, RULES-04 | 62eecd5 | 72 cases (sparse, ordinal, NSGA-II, categorical, 300 to 1,500 features). | Finalisation on 600 x 1,500: 1.87x Type-1, 1.97x Type-2; credit-g 1.00x. |
| 2026-12-15 | EVAL-01 | 3aea1ca | 65 cases; survivors' weights bit-equal on 400 random Type-1 rule bases up to n = 9,001 (Type-2: 1 of 338 differs at n = 8,193, so it is weighted again). | 1.05x to 1.09x per finalisation. |
| 2026-12-15 | EVAL-02 | db2fdaf | 1,800 evaluator runs old against new, the fit groups; on the wave's last state `eval_verify` against d0b099f (1,121 cases), `ga_verify`, `ga_identity` (139), `ga2_identity` (60), inference fits: all identical. | Per finalisation 2.77x (credit-g), 1.50x (heloc), 1.26x (wide); whole anytime fit on credit-g with the wave 1.33x. |
| 2026-12-15 | EVAL-03 (seeding), EVAL-04, EVAL-08 | not committed | Exact (snapshots `65-EVAL-03`, `66-EVAL-04`). | 1.01x to 1.02x per finalisation and 1.00x on a fit; EVAL-04/08 not faster on a fit path: dropped. |
| 2026-12-15 | IMP-10 | 529e9b7 | `imp_identity.py` against d0b099f on HEAD plus the commit: 534 cases (every crisp import, saved text byte for byte). | Imports 1.94x / 1.78x (gradient boosting), 1.88x / 1.81x (400-leaf tree), 2.10x / 1.60x (forest) at d = 20 (min / median). |
| 2026-12-15 | IMP-09 | dc5dd58 | 744 cases, with the snapped imports. | Snapped tree 1.68x / 1.67x, gradient boosting 1.29x / 1.28x, forest 0.93x / 1.24x. |
| 2026-12-15 | IMP-07 (a) | 9430a7b | 877 cases, with the fuzzy importers (-0.0 against 0.0, NaN, names with ';', products). | `import_deep_ferl` 1.55x / 1.42x, `import_ferl` 1.15x / 1.16x (21 rounds). |
| 2026-12-15 | IMP-05 | 0eae48e | 1,347 cases at 20 to 1,700 features (outputs identical; format and saved version as specified). | At 1,700 features: condition count 3.95x / 4.15x, save + load 5.91x / 6.36x, `predict_proba` 2.15x / 2.26x, `rule_report` 2.18x / 2.58x; below 500 features unchanged. The threshold, as the time sparse rules take over the time dense rules take: at 500 features with 300 rules and 4 classes, firing 0.71 to 0.72, `predict_proba` 0.83, building 0.37, save + load 0.35; with 150 rules and 8 classes on 20,000 rows, firing 0.97 and `predict_proba` 1.03 (the one loss); at 300 features, firing 1.24 on 2,000 rows. |
| 2026-12-15 | IMP-06 | ae91a9e | 1,495 cases, with save and load of every import and the files of versions 1 to 3; the protocol oracle (30 models) and DeepFERL oracle; 18 of 18 mutations of the wave caught. | Save + load at 1,700 features 1.64x / 1.48x dense, 1.77x / 1.79x one-vs-rest; at 20 features 1.40x / 1.02x; dense files 554 kB to 107 kB. At 130, 340 and 499 features (21 rounds): 1.38x / 1.37x, 1.56x / 1.55x, 1.53x / 1.52x dense, 1.53x / 1.39x, 1.70x / 1.66x, 1.70x / 1.63x one-vs-rest; dense files 49 to 16 kB, 132 to 30 kB, 184 to 38 kB. |
| 2026-12-15 | IMP-08, ADAPT-01 | not committed | Exact (snapshots `91-IMP-08`, `93-ADAPT-01`). | IMP-08 0.99x to 1.02x over 21 rounds; ADAPT-01 0.97x to 1.01x on whole imports (implementer): dropped. |
| 2026-12-15 | PROT-08 | acd8c07 | `prot2_identity.py` against 27242fd on HEAD plus the commit (labels, report): 626 cases. | Label lookup on 20,000 rows 3.91x / 3.93x (30-rule tree), 3.68x / 3.61x (gradient boosting); `rule_report` 1.01x to 1.05x. |
| 2026-12-15 | PROT-06 | 8e61b72 | 764 cases (labels, report, big). | `rule_report` on 20,000 rows: 209-rule tree 2.72x / 2.67x, forest 2.61x / 2.58x, gradient boosting 1.93x / 1.94x, 30-rule tree 1.39x, DeepFERL 1.11x, FERL 1.00x. |
| 2026-12-15 | PROT-07 | 9924396 | 2,802 cases (report, evidence). | `rule_evidence` on 20,000 rows: tree 1.47x / 1.44x, gradient boosting 1.28x / 1.28x; FERL and DeepFERL 0.99x to 1.02x (fuzzy firing, unchanged path). |
| 2026-12-15 | PROT-10 (a), (b) | 82b7e4b | 2,530 cases (evidence, null). | `null_calibration` on 5,000 rows, 99 permutations: DeepFERL 1.22x / 1.20x, tree and gradient boosting 1.01x to 1.03x. |
| 2026-12-15 | PROT-11 | 44efdff | 3,753 of 3,768 cases (all six groups); the 15 others differ the same way on HEAD alone (12 genetic Type-2 cases where 27242fd raised in `check_shared_variables`, 3 FIGS cases that vary between runs); `prot_verify6.py` all identical. 17 mutations of the wave: 15 caught by the implementer's tests; one equivalent (a sample that reaches no rule of a tree is counted at position 0 instead of past the last: only trees with no rule have such samples, and there both are 0); one caught by a test added in 98d20b3 (routed predictions relabelled). | `model_set_stability` on 20,000 rows: 209-rule tree 16.88x / 17.03x, forest 1.66x / 1.63x, gradient boosting 1.61x / 1.64x; on 2,000 rows 1.04x (forest) to 4.13x (230-rule tree). Whole wave on the 209-rule tree: report 2.69x, evidence 1.49x, stability 17.73x. |
| 2026-12-15 | PROT-09 | not committed | Exact (snapshot `82-PROT-09`). | About 1.0x (implementer): dropped; the later snapshots were rebuilt without it (`83c` to `86c`). |
| 2026-12-15 | MINE-10 | 4c3a970 | `mine3_identity.py` against 27242fd on HEAD plus the commit (mining, thresholds, big, classifier): 442 cases. | `multiclass_mine_rulebase` 2.13x / 2.27x (400 x 8), 4.80x / 4.36x (3,000 x 6), 2.91x / 2.93x (Type-2, 1,500 x 6). |
| 2026-12-15 | MINE-11 | fb34279 | 458 cases (with budgets that force the kept minima out); float32 memberships through the search, 36 of 36 at 600 to 20,000 rows. | 1.94x / 2.15x, 1.73x / 1.76x, 1.81x / 1.72x on the same shapes; with MINE-10, `RuleMineClassifier` fits 2.63x / 2.70x (1,000 x 6) and 4.55x / 4.76x (4,000 x 8). |
| 2026-12-15 | MINE-15 (a), (c) | dd65ee4 | 68 cases (candidates, fit); 76 with the whole wave. | `mine_candidates` 1.00x to 1.12x (medians) on four shapes, 1.07x at 3,000 x 16 and `min_support=0.01`. (b) held for a decision (0.88x where the budget binds). |
| 2026-12-15 | MINE-12, -13, -14 | 3b63eaf | 762 cases (evidence, ferl, deep), products formed whole and node by node. | 300 rows, 1,000 nodes: incremental 7.52x, incremental_local 7.47x, hybrid 5.06x, mixture 13.14x, cautious 1.35x (medians); 5,000 rows: Dempster 3.00x, hybrid 3.84x; Dempster below 2**20 elements 0.94x to 1.03x (the same arithmetic). |
| 2026-12-15 | DEEP-08, -09, -11 | c90a965 | 42 cases (deep). | 3,000 x 8: `predict_credal` 5.21x, `predict_set` 5.42x, `predict_ds` 5.39x, `firing_strength` 3.85x (medians); `predict_proba` 1.05x (unchanged path). |
| 2026-12-15 | DEEP-05 (d) | 359417c | `deep_identity.py`: 340 whole fits (to 40,000 rows, one class); `mine3_identity.py` on the whole wave: all identical. 21 mutations of the wave: 17 caught, two equivalent, two caught by tests added in 3e0c0b0. | Fits 1.43x (20,000 x 6), 1.15x (60,000 x 6), 1.10x (3,000 x 8), 1.07x (CCI), 1.06x (300 x 5), medians. Whole wave: mining 7.50x, `RuleMineClassifier` 4.99x, hybrid evidence 5.28x, `predict_ds` 6.39x, DeepFERL fit 1.42x. |
| 2026-12-15 | REG-10 | 4ff2be8 | `reg3_identity.py reg10` against d0b099f on HEAD plus the commit: 105 cases (29 fits, 29 chromosome families, 46 hand-built rule bases, errors on 10 bad inputs). | `predict` 1.31x (one row) to 1.97x (100,000 rows), 1.78x with 100 rules of 6 conditions, fuzzy consequents 1.11x and 1.33x, sparse rules 1.15x (medians; the A/A pair 0.91x to 1.10x). |
| 2026-12-15 | REG-11 | 5c686c9 | 47 cases (40 objective cases in 4 chunkings, float32 and float64, bytes on CPU tensors; 7 seeded evox fits). | Objective 1.20x to 1.49x on nine shapes. |
| 2026-12-15 | REG-25 | a6f5730 | 225 cases (grids of 1 to 200,000 points, ties, flat, NaN and infinities, unsorted and descending grids, six RuleBaseT2 seeds). 27242fd differs or hangs on 361 of them (REG-18, REG-23). | `compute_centroid_iv` 1.18x to 1.48x, RuleBaseT2 construction 1.21x to 1.47x, `consequent_centroid` 1.09x; one end point 0.95x to 1.13x. |
| 2026-12-15 | REG-27 | 8f9c24d | 36 maps, the change equal to d0b099f and to 27242fd. | Maps over a DataFrame 22.6x to 31.1x, over arrays 0.99x to 1.25x. |
| 2026-12-15 | REG-29 | 92fa9ad | The wave on HEAD plus the last snapshot: 413 cases; whole suite 4,092 passed (the 3 timing tests of `test_equal_time_benchmark` fail as on HEAD); 15 mutations of the wave, all caught. | `import ex_fuzzy.cognitive_maps` 5.5x (1.48 s to 0.27 s of CPU, fresh interpreters). |
| 2026-12-15 | REG-28 | not committed | The draws of all initial states at once equal the per-state draws (4,800 settings). | 1.00x to 1.02x: dropped. |
| 2026-12-15 | IMP-03 | d03e272 | `imp2_identity.py fuzzy`: 235 cases. | Rule form of a DeepFERL of depth 12, 10,000 rows: firing 1.81x, `predict_proba` 1.73x; FERL rule forms 0.97x to 1.07x (A/A 0.98x to 1.02x). |
| 2026-12-15 | IMP-04 | ba1cb29 | `imp2_identity.py fuzzy ovr` 812 cases, `imp_identity.py exact` 276, `prot2_identity.py` 3,615 of 3,630 (the 15 differences of HEAD); 10 mutations: 8 caught, 2 cannot change a result. | `rule_report` 1.17x (trees, 3 classes), 1.31x (5 classes), 1.13x (RuleFit), boosted rules 0.90x median and 1.04x minimum (noise); `rule_evidence` 1.07x to 1.15x. |
| 2026-12-15 | EVAL-06 | 255d89e | `eval5_identity.py ev06` against d0b099f: 1,458 cases (Type-1, interval and general Type-2, float64 and float32, ties, NaN rows, rules that fire on nothing, classes without rules, fitted models, bootstraps, reports). | Support and confidence 40,000 x 30 rules 1.52x, interval Type-2 20,000 x 30 1.35x, 5,000 x 8 1.39x, 4 rules 0.98x (per-rule route); `add_rule_weights` 1.41x; bootstraps 1.52x; A/A 0.98x to 1.02x. |
| 2026-12-15 | EVAL-07 | a26793e | Tests only: `rule_report` already fired a model once. `eval5_identity.py ev07`: 610 cases. | None (no code change). |
| 2026-12-15 | EVAL-24 | 755fa21 | Evaluation identity on the wave's last snapshot (`eval_verify_c.py`): 1,121 cases; protocol report 594 of 594. | Import of `eval_rules` 2.79 s to 0.79 s, `utils` 2.75 s to 0.79 s, `bootstrapping_test` 2.63 s to 0.79 s (CPU, minimum of 11 fresh interpreters); `eval_tools`, `persistence` unchanged. |
| 2026-12-15 | REG-17 | 3df8c85 | `eval5_identity.py` on HEAD plus the commit; 24 cases of fit, predict and score. | Import of `evolutionary_fit_regression` 2.82 s to 2.62 s (0.93). |
| 2026-12-15 | REG-22 | not committed | `eval5_identity.py reg22`: 24 cases equal. | Whole mixture fits 1.03x to 1.05x, one candidate 1.05x (A/A 0.99x to 1.00x); held back because it copied the pruning of `score_rulebase`. |
| 2026-12-15 | REG-20 | 0a3b421 | `eval5_identity.py reg20` 32 cases; the wave's groups on its last snapshot 2,100 cases; whole suite 4,166 passed (the 3 timing tests of `test_equal_time_benchmark` and the wall-clock test of `test_anytime_search` failing under load, as on HEAD); 12 mutations of the wave, all caught. | Mixture fits, 600 rows: 30 generations 1.14x, 12 generations 1.05x, mixture pruning 1.06x. |
| 2026-12-15 | RULES-08 | ea0b774 | `rules5_identity.py rules08` against d0b099f: 672 checks. | `predict` on a copy: 20 features 2.5x (5,000 rows), 2.2x (500 rows), interval Type-2 2.5x, 170 features 1.17x; A/A 0.94x to 0.99x. |
| 2026-12-15 | RULES-09 | not committed | 174 checks equal (implementer-reported). | Building a rule base of sparse rules 1.8x to 19.5x, of dense rules 0.09x to 0.30x (implementer-reported): needs a decision. |
| 2026-12-15 | RULES-10 | not committed | 2,269 checks equal (implementer-reported). | Firing of imported models 0.6x to 1.0x: dropped. |
| 2026-12-15 | EVAL-27 | not committed | 687 checks equal (implementer-reported). | 1.0x to 1.4x at the minimum, unstable medians: dropped. |
| 2026-12-15 | UTILS-01 | 798bb4e | `rules5_identity.py utils01`: 3,050 checks (2,580 on the new route). | `detect_categorical_mask` 8.5x to 600x; `construct_partitions` 2.4x to 2.9x. |
| 2026-12-15 | UTILS-02 | 5dd036a | `rules5_identity.py utils02`: 4,920 checks (3,433 on `np.percentile`), dtype, shape, strides and bytes. | 2,000 x 1,700 1.8x to 2.6x, 500 x 30 3.6x to 4.5x, 60 x 8 4.5x; 80,000 x 10 within noise; A/A 0.98x to 1.03x. |
| 2026-12-15 | UTILS-03 | not committed | None. | Import of `utils` 0.93x to 1.07x once `eval_rules` stopped loading scikit-learn: dropped. |
| 2026-12-15 | SETS-04, EVAL-25 | 017ba7a | `rules5_identity.py sets04`: 706 checks (Series memberships, saved and loaded models, `vis_rules` outputs). | Import of `fuzzy_sets` 5.1x, `persistence` 4.3x, `vis_rules` 4.6x, `rules` 4.4x (CPU, minimum of 21 fresh interpreters; A/A 1.02x). |
| 2026-12-15 | SETS-06 | 2ccd01f | `rules5_identity.py sets06` 2,181 checks; the wave's groups 11,529; inference identity equal but for the saved text of imported trees and forests (version 2 files, as on HEAD); whole suite 4,279 passed (the 3 timing tests failing as on HEAD); 13 mutations of the wave, all caught. | `construct_partitions` gt2 4.9x, the constructor 4.4x to 11x, `membership` 2.6x to 3.8x, gt2 firing 1.2x. |
| 2026-12-16 | HARN-03 | d1bf4be | Tests of killed and exit-1 processes in both claim modes, a torn trajectory line, `FitCut`, an unencodable record, three deaths in a row, and two workers racing for one dead claim; 5 mutations caught. | None (a defect): a dying unit costs one rerun, not a worker. |
| 2026-12-16 | HARN-03 (b) | ce043a8 | Claims of isolated children record their parent; another worker leaves a dead child's claim until the parent has settled it (3 mutations caught, among them taking it over at once). | None (a defect). |
| 2026-12-16 | HARN-06 | cff263f | `harn_identity.py prep-tasks` against 2ccd01f: the first split of all 38 tasks with and without the inner structure, and 67 synthetic frames, equal in dtype, shape and bytes. | `prepare_split` credit-g 1.35x, Amazon 2.15x (minimum of 21), kddcup09_appetency 1.8x to 2.1x (implementer-reported); outside the clock. |
| 2026-12-16 | HARN-07 | 0e5a203 | `--list-units` order, starting places, a dead worker's unit before the start, two interleaved workers; the wave's whole suite 4,385 passed (the 3 timing tests failing as on HEAD); 10 mutations of the wave, all caught. | A child's scan with 7,000 finished units 0.265 s to 0.021 s (implementer-reported). |
| 2026-12-16 | HARN-09 | not committed | Model and unit records equal apart from timings (implementer-reported). | One rule-form build per report or stored form (0.3 to 16 ms) and 12 to 25 ms of JSON per unit, uncharged: dropped. |
| 2026-12-16 | FERL-08 | 3e4ba7b | `ferl5_all.sh` 624 of 624 against d0b099f on the final code; 160 random cases (`verify/ferl8_rand.py`: half from the benchmark's FERL space, half wider), identical also in assertion mode (`EXFUZZY_FERL_CHECK_INCREMENTAL=1`); 10 mutations of 10 caught. | Median CPU time cur/new: benchmark default settings 1.3x (heloc) to 6.3x (MIC); larger trees 3.8x to 10.6x (splice, 67 rules). |
| 2026-12-14 | FERL-13 | not committed | Exact (snapshot `15-FERL-13`). | Slower (implementer: 1.09 s to 1.53 s): dropped. |

Notes on the log:

- EVAL-07: within a protocol call the report already fired a model once (PROT-01) and a one-vs-rest model's union
  took its firing from its members (IMP-04); the commit adds the tests only.
- UTILS-02: the minimum and maximum still come from `nanmin` and `nanmax`: `np.percentile` returns +0.0 where
  `nanmin` returns -0.0.
- REG-25: the iterative switch-point search the finding describes had already been replaced by a closed form
  (`_switch_point_bound`, with the REG-23 repair); what remained was to do the work both end points share once.
- IMP-04: within a protocol call the members were already fired once (PROT-01); what remained was the union's own
  firing. `test_rule_protocol.py`'s count of firings in a one-vs-rest report drops by one.
- Mining wave: the timings of memory-bound calls on the efficiency cores while the grid ran differed by up to 15%
  between two runs of the same code (MINE-15's first 0.79x was such a run, on a shape where its budget never
  binds). The wave's lines were taken again one at a time, in CPU time and shuffled order, with medians.
- MINE-12: the transposed firing was first copied for every call; it is now copied only for products formed node
  by node. Dempster's rule below 2**20 elements then does the old arithmetic.
- DEEP-07 as written in the finding was not exact for rows with an unmasked NaN cell (`0.0 * nan` is `nan` in the old
  code). Such rows are never dropped; a test covers it.
- `side='right'` in DEEP-02's lookup cannot be pinned by a test: it only matters when a uniform lands exactly on a
  cumulative probability.
- MINE-01 as first implemented was slower than the dense product under about 150 samples (0.50x at 60 rows). The
  per-mask route pays a fixed number of NumPy calls per mask; `DENSE_SCORING_SAMPLES` keeps the dense product below
  a measured crossover (225 samples additive, 125 sufficient). A shape rule cannot see how many samples are
  distinct: on 150 to 200 rows of anneal, additive, the dense route is 21-46% slower than the per-mask one would be.
- MINE-01, sufficient mode: the old maximum also took the 0 of every unselected rule. The new one runs over the
  selected rules only, which differs only when a class score is not positive, and such a score never decides a
  prediction (a positive score beats it; with none positive the default class is taken).
- MINE-01, additive mode, reproduces the order of NumPy's pairwise sum (2.5.5 here). The code is deterministic on
  its own; only its equality with the dense route, which two tests pin, depends on NumPy keeping that order.
- A pool with a non-finite weight, or not float64, takes the dense route: `0 * nan` is `nan` there.
- FERL-01: the deleted prediction had one side effect the finding missed. It listed the tree's nodes, and a fit that
  stops without a further split keeps that list, in which the root's prediction is still the placeholder -1. The
  Gini branch lists the nodes at the same point so that every model stays identical. The stale list is itself a
  defect of the old code: with `prediction_mode='winner'` such a model predicts the label -1 for every sample that
  only the root covers (866 of 1,395 held-out rows of heloc), and with `'hard_gate'` those rows get uniform
  probabilities. The default `'soft'` mode does not read the root. Repaired in fa66e8f; the Gini branch no longer
  lists the nodes at that point.
- FERL-03: the coverage guard inside `_split_cci` can never fire on the fixed path, because candidates under the
  threshold are skipped before they are scored; the scoring on the support rows does not repeat it.
- MINE-08 (b): the finding said a discrete column gives the same bits for both labellings of a two-class task. It
  does not: scikit-learn sums the contingency terms in the order of the labels, and the last bit differs on
  five-valued columns. Discrete columns are computed again (no random numbers are drawn for them); continuous
  columns are reused, since the estimator computes the same radii and neighbour counts with the same noise draw.
- The per-snapshot timings of a whole Mine+Search fit move by 10 to 30% between rounds on the shared efficiency
  cores (a three-class task showed 1.33x for an item that only touches two-class tasks). MINE-06 (b) was judged
  on its own stage, replaying the mining calls of real fits, not on whole fits.
- GA-13: the finding measured the rule-major route slower at 748 x 4 (0.86x). It did not reproduce: the route is
  quicker from 100 rows on 3 to 20 features (`rule_major_min_rows`), and equal below.
- GA-13: no test failed when the clip of the columns to the normalisation domain was removed; the clip only matters
  for rows outside the domain the problem first saw (growing data). A test for it was added (48dc1f2).
- GA-01: the implementer reported that an interval Type-2 partition of an unused feature could raise in the old
  code and is now skipped. No chromosome was found where the two sides differ: 1,541 Type-2 chromosomes with
  degenerate partitions, on the dense and the sparse route, score or raise identically.
- FERL node list: the implementer reported that only `'hard_gate'` and `'winner'` were affected. For unpruned fits
  that is what was measured; pruned fits were also affected in `'soft_gate'`, whose gate asks the tree for a node's
  children while the stale list still names the pruned ones. The oracle for pruned fits is the old class with
  `_build_tree`, `_prune_subtree` and `_restore_tree` patched to drop the list.
- Second genetic wave: GA-02 was dropped by its implementer (implementer-reported: 0.98x on a whole fit of credit-g,
  0.96x to 0.97x at 600 features). 21 mutations of GA-03, GA-09 and GA-15: 17 failed a test of the implementer, one is
  equivalent (the row key leaves out the last gene of a Type-1 partition, which the decoder never reads) and three
  are caught by tests added in 80231e2. The row key holds that dead gene too: exact, and a possible tightening.
- Evaluation wave (EVAL-05 to EVAL-23, fourteen items): 1,121 cases of `eval_verify.py` on the final state and each
  earlier snapshot's own group again, all identical; the implementer's battery, 3,433 cases on the final state, all
  identical. 33 mutations: 32 failed a test of the implementer, the last (the compound names of the first variable
  served for every variable) a test added in d6ef65c. Nothing was dropped: every item is faster on its own
  function, and the cases where it is not (one or two samples, two fits, four columns) are under a millisecond.
- EVAL-05 changed one behaviour: a DataFrame `X` raised `KeyError` in the bootstrap statistics and now gives the
  statistics of its values (changelog, Fixed; tested in d6ef65c).
- Evaluation wave: about a third of the cases of some groups raise the same error on both codes. Three of those errors
  are defects of the library and are in the table of defects (null rules, shared variables, loader codes); the others
  are misuse (no rows, a metric that does not exist, a model that is not calibrated).
- Regression wave: REG-02 (0.86x to 1.42x over six shapes, slower on three), REG-08 (0.97x to 1.04x) and REG-13 (0.98x
  to 1.01x) were measured by the implementer and not kept. REG-14 was delivered and dropped here: 1.01x to 1.02x on
  ordinary shapes, 1.06x to 1.11x only for one rule of one antecedent.
- Regression wave: the firing matrix stays in the memory order the old gathers gave it (a transposed view of a rules
  x samples buffer). A row-major copy changes the last bits of a row sum from eight rules on, which is why the old
  dense gather of small problems was checked apart, with 9 to 40 rules.
- Regression wave: 18 of 20 mutations failed a test. The other two (the clip taking the consequents of inactive
  rules; integer keys left to wrap) each need a constructed case and got one (c47ae5e).
- REG-06: the memory of scored chromosomes is right only while nothing but the genes changes during one `optimize`.
  The regressor passes no data schedule; `LLM/DEVELOPMENT.md` records the rule.
- FERL defects (7ea29ae, 66042c5, 91f3c1f): the new tests fail on HEAD's `ferl.py` (86 of 185) on the defects
  themselves. 13 of 15 mutations of the fixes failed a test; the other two (the table served for another array of
  the training shape during a fit; a fit starting from a table the model carries) are reached by no public call
  and got a direct test each (1983fc9). `predict_all_leaves` now computes the path memberships from the fuzzy sets
  instead of reading the table: equal to the old class on quantile, MDLP and given partitions and learned ramps.
- FERL-07 alone made one Gini fit slower (0.92x on 20,000 x 20); FERL-27, which rewrites that scan, follows it.
- FERL-11 shows nothing on whole fits of wide data (1.00x to 1.03x): the scan of the candidates dominates there. It
  was kept on its stage timing and on narrow data.
- PROT-01: the shared firing reaches the matrix products as slices of one matrix, where the old code multiplied
  blocks that had just been fired. Results were identical here (Accelerate), but a slice starts at another
  alignment and some BLAS builds round differently for it, so each block is copied before the product; and a
  `firing=` matrix that is column-major or cut out of a larger array did change a report in its last digits until
  it was made row-major and contiguous on entry.
- The `surrogate_fidelity` part of IMP-01 was not done in this round. IMP-04 was done in a later one.
- `tests/test_anytime_search.py::test_a_time_limit_stops_the_search_after_the_generation_that_crosses_it` fails at
  background priority under load on every version (one generation fits in its 0.4 s): rerun with the harness
  timing tests on idle cores.
- Four timing tests of `tests/test_equal_time_benchmark.py` fail at background priority on every version of the
  code (HEAD, the snapshots and 27242fd alike): they measure wall-clock budgets of 0.05 to 0.1 s. Run that file on
  idle cores after the grid.
