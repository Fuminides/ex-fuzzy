# evaluation

Auditor's notes that apply to every section:

- All times were taken through `bgpy` (efficiency cores, one thread): **only shares and ratios are usable**, and
  every ratio below is "efficiency cores, provisional".
- Scripts are in `speedup/profiles/` (`eval_*.py`); the import logs are
  `importtime*.txt` there.
- Two of my runs passed the two-minute limit and were stopped a few seconds later (a general Type-2 fit count on
  diabetes; a Type-2 firing check on Bioresponse, which is how EVAL-27 was found). Later scripts carry a 100 s
  alarm. Nothing was written inside the repository (`git status` unchanged).
- Where the benchmark charges this area: only the genetic learner's finalization
  (`BaseFuzzyRulesClassifier._finalized_rule_base` -> `evalRuleBase`), once per incumbent. Grid record
  (`lite_timings.txt`, "finalize s (all checkpoints)"): 19.2 s of 600 on customer_satisfaction (92 incumbents),
  18.4 s on SDSS17 (173), 8.4 s on APSFailure, 4.2 s on Bioresponse, under 4 s elsewhere, under 1 s on most tasks.
  So the whole area is **at most 3.2% of a 600 s budget**, on the two largest tasks. Mine+Search
  (`classifiers.FuzzyRulesClassifier`), FERL and DeepFERL do not call `evalRuleBase` in `fit` or `predict`
  (no reference to it in `classifiers.py`, `_fuzzy_association.py`, `rule_mining.py`, `ferl.py`, `ferl_deep.py`).
  The report, the rule
  evidence, the size and the saved rule form are measured off the clock (`equal_time.random_search`, `measure`).
  The grid record's "rule evidence (permutation test, 1999 draws)" is `rule_protocol.rule_evidence`, not
  `permutation_test.py`.
- `SPEED_UP.md` A10 (implemented) already gave finalization one membership computation and a firing cache scope.
  EVAL-01 to EVAL-03 and EVAL-26 are what A10 left: they do not re-propose it.

Findings by file. IDs are stable and in order of writing: EVAL-26 and EVAL-27 were found last and sit in the
`eval_rules.py` section, where they belong.

## ex_fuzzy/eval_rules.py (617 lines, CRLF)
Checked: all six categories; every function read in full (`_shared_firing`, `evalRuleBase.__init__`, the four
support/confidence methods and their `aux` variants, `dominance_scores`, `association_degree`, `add_rule_weights`,
`add_auxiliary_rule_weights`, `add_classification_metrics`, `classification_eval`, `size_antecedents_eval`,
`effective_rulesize_eval`, both `p_*_validation`, `add_full_evaluation`, the four bootstrap methods). Call sites
read: `evolutionary_fit.py:643`, `:805-823`, `:979-981`, `:2184`; `_fitness.py:518-525`; `utils.py:679-682`;
`rule_import.py:674`; `rule_protocol.py:210-212`; `rule_mixture.py:457-461`; `pattern_stability.py:217`.
Hot paths: per finalization (per incumbent of the genetic search) and, on the object fallback (custom loss,
general Type-2, labels that are not indexes), per candidate: R-iteration Python loops of O(n) reductions, repeated
several times over the same firing matrix; one sklearn metric call per rule.

What one finalization computes now (counted with wrappers, `bgpy profiles/eval_finalize_profile.py heloc 12` and
`SDSS17 6`; identical counts on both): memberships 1 (all d features), **firing 3** (18 requests, 15 served by
the A10 cache), **support 6, confidence 6** (`add_rule_weights` runs 3 times and computes each twice),
`_winning_rules` 5, `compute_association_degrees` 6, sklearn `accuracy_score` R_before + R_after + 1 (19-24),
`matthews_corrcoef` 1. One pass could feed all of them exactly: one firing, one support/confidence reduction,
two winner computations (before and after pruning).

Shares of one finalization (cumulative, cProfile; rows overlap, e.g. `classification_eval` contains one of the
three `add_rule_weights`):

| | heloc 5,577 x 23 | SDSS17 41,628 x 11 | Bioresponse 2,000 x 1,774 |
|---|---:|---:|---:|
| `add_rule_weights` (3 calls) | 17.6% | 35.0% | 2.8% |
| of which `compute_pattern_support` (6) | 13.7% | 26.0% | 2.4% |
| of which `compute_pattern_confidence` (6) | 3.5% | 8.8% | under 1.4% |
| `add_classification_metrics` (2 calls) | 45.4% | 20.5% | 8.1% |
| of which sklearn `accuracy_score` per rule | 32.4% | 11.1% | 6.2% |
| firing (3 computations) | 10.2% | 14.7% | 2.2% |
| `_winning_rules` (5) | 3.5% | 7.6% | under 1.4% |
| `matthews_corrcoef` | 6.9% | 5.1% | 1.5% |
| memberships (1, all features) | 4.1% | 3.6% | **56.8%** |
| decoding the chromosome, `_construct_ruleBase` (not this area) | not recorded | not recorded | 26.3% |
| `_proba.fit_belief_weights` (not this area) | 17.0% | 27.8% | 1.4% |

**The ranking depends on the width of the task.** On narrow tasks the evaluator's own repetitions lead
(EVAL-01, EVAL-02, EVAL-03); on wide ones the evaluator is 13% of finalization and its input leads (EVAL-26,
then the decoder). In the grid record the finalization seconds sit mostly on narrow tasks:
customer_satisfaction_in_airline (69,269 x 21) 19.2 s and SDSS17 (41,628 x 11) 18.4 s, against APSFailure
(40,533 x 170) 8.4 s, Bioresponse (2,000 x 1,776) 4.2 s, kddcup09_appetency (26,666 x 212) 1.0 s and
hiva_agnostic (2,050 x 1,617) 0.9 s. Shares times those seconds put EVAL-01 first, EVAL-02 second, and EVAL-03
and EVAL-26 next and close to each other; that is an estimate of what is at stake, not a measured saving.
APSFailure's shares were not measured (too large for a two-minute run), and with at most 120 used features of
170 EVAL-26 gives little there.

### EVAL-01: support and confidence are reduced 6 times per finalization; once is enough
- Where: `ex_fuzzy/eval_rules.py:319` `add_rule_weights` (lines 327-329), `:277` `dominance_scores` (284), `:411`
  `classification_eval` (426), `:564` `add_full_evaluation` (569-571); sequence set by
  `evolutionary_fit.py:811-820` `_finalized_rule_base`.
- Now: `add_rule_weights` calls `compute_pattern_support()`, `compute_pattern_confidence()` and then
  `dominance_scores()`, which calls both again: 2 + 2 loops of R iterations, each O(n) (mask, multiply, mean /
  two sums), i.e. 4 O(nR) passes for one set of weights. `add_full_evaluation` calls `add_rule_weights`, then
  `classification_eval`, which calls `add_rule_weights` again. Finalization runs it before pruning and inside
  `add_full_evaluation` after pruning: 3 calls, 12 O(nR) passes. The firing is cached (A10); the reductions are not.
- Change: (a) in `add_rule_weights` keep `supports` and `confidences` and set `scores = confidences * supports`
  (the same product, in the same operand order, as `dominance_scores`); (b) `classification_eval` takes
  `weights_done=True` from `add_full_evaluation` and skips its own `add_rule_weights`; (c) after
  `purge_rules`, do not recompute weights of the survivors: support, confidence and score of a rule depend only
  on its own firing column and `y`, so pruning other rules cannot change them. Result: 1 support and 1 confidence
  reduction per finalization instead of 6 and 6.
- Class: bit-identical. (a) and (b) drop repeated evaluations of the same expression on the same arrays. (c) holds
  because a survivor's firing column has the same values after pruning (each rule is fired from its own
  conditions) and the reductions act on one column. Checked on heloc with 24 rules pruned to 12, Type-1 and
  Type-2 (`bgpy profiles/eval_followup_checks.py`): every survivor's `score`, `support` and `confidence` after
  `purge_rules` + `add_rule_weights` equal the values before, bit for bit. That is one instance per type, not a
  randomized campaign: the Type-2 confidence denominator is `np.sum` over a strided `(n, 2)` view whose stride
  changes with the number of rules (the trap A06 names), so (c) needs the A06-style test before it ships for
  Type-2.
- Evidence: measured (`bgpy profiles/eval_finalize_profile.py SDSS17 6`: `add_rule_weights` 35.0% of finalization,
  of which 5/6 is repeat work; `heloc 12`: 17.6%).
- Matters when: genetic learner, large n (SDSS17, customer_satisfaction, APSFailure, GiveMeSomeCredit): up to
  about 29% of a finalization that is itself at most 3.2% of the budget. Per candidate on the object fallback
  (EVAL-04).
- Effort / risk: S; `classification_eval` is public and is also called alone (`utils.mcc_loss`), so the skip must be
  opt-in. `tests/test_finalization_work.py` pins the outputs.
- Verify: for T1 and T2, fixed and optimized partitions, three tolerances: `score`, `support`, `confidence`,
  `accuracy` of every rule, `mcc`, `acc`, printed rules and predictions equal to the current sequence with `==`;
  count `compute_pattern_support` calls (6 -> 1); time `_finalized_rule_base` on SDSS17.

### EVAL-02: per-rule accuracy calls sklearn once per rule and computes the winners twice
- Where: `ex_fuzzy/eval_rules.py:361` `add_classification_metrics` (388-389 and the loop 398-407); `:411`
  `classification_eval` (427-430).
- Now: `_winning_rules(X)` and then `winning_rule_predict(X)`, which calls `_winning_rules` again (association
  degrees n x R, argmax, max: twice). Then for each rule a mask `winning_rules == jx` (O(n) each, O(nR) total),
  two fancy selections and `sklearn.metrics.accuracy_score`, whose input validation costs more than the count
  (`_check_targets`, `type_of_target`, `check_array`, `np.unique`). Runs twice per finalization.
  `classification_eval` computes the winners a third time and calls `matthews_corrcoef` and `accuracy_score`.
- Change: compute the winners once; `preds = mrule_base._winning_consequents(winning_rules, False)`; then
  `wins = np.bincount(winners[winners >= 0], minlength=R)`,
  `correct = np.bincount(winners[(winners >= 0) & (preds == y)], minlength=R)` and
  `rule.accuracy = float(correct[j] / wins[j]) if wins[j] else 0.0`, as `_fitness.score_rulebase` already does
  (`_fitness.py:473-480`). Keep the winners for `classification_eval` in the same scope; its `acc` is
  `float(np.mean(y == preds))`.
- Class: bit-identical. Counts are integers and `accuracy_score` returns `float(count / n)`; checked on a fitted
  rule base (`profiles/eval_identity_checks.py`, item 6: per-rule values equal, both Python `float`; predictions
  from the winners equal `winning_rule_predict`). With labels given as names the comparison is on the names, the
  same counts. `matthews_corrcoef` stays sklearn's (its formula is not reproduced here): replacing it would be
  rounding-only.
- Evidence: measured (`bgpy profiles/eval_finalize_profile.py heloc 12`: `add_classification_metrics` 45.4% of
  finalization, `accuracy_score` 32.4%; `SDSS17 6`: 20.5% and 11.1%).
- Matters when: genetic learner on small and medium tasks most (sklearn's fixed cost per rule dominates there);
  checkpoints (`evolutionary_fit.py:643`); `rule_mixture.py:460`.
- Effort / risk: S; a rule that wins no sample keeps accuracy 0.0; samples no rule wins (-1) count for no rule,
  as now (`winning_rules == jx` never matches -1).
- Verify: same test as EVAL-01; count `accuracy_score` calls (R_before + R_after + 1 -> 0) and `_winning_rules`
  (5 -> 2).

### EVAL-03: finalization fires the rule base 3 times and copies X; 1 firing is enough
- Where: `ex_fuzzy/eval_rules.py:39` `evalRuleBase.__init__` and `:15` `_shared_firing`; call site
  `ex_fuzzy/evolutionary_fit.py:805` (`np.array(X)`), `:820` (`add_full_evaluation` after `purge_rules`), `:822-823`
  (`compute_association_degrees(np.asarray(X), ...)`).
- Now: (1) firing before pruning; (2) pruning changes the rule identities, so the cache misses and the survivors
  are fired again; (3) the probability weights ask for the association degrees with `np.asarray(X)`, while the
  evaluator holds `np.array(X)` (a copy): the cache compares `X` by identity, misses, and the survivors are
  fired a third time (traced: `bgpy profiles/eval_finalize_firing_callers.py`). `np.array(X)` also copies the
  n x d training matrix once per finalization (55 MB on APSFailure, 28 MB on Bioresponse, per incumbent).
- Change: pass the same array object to the evaluator and to the weights call (`np.asarray(X)` once, kept in a
  local); after `purge_rules`, seed the scope's cache with `np.ascontiguousarray(firing[:, keep])` for the
  surviving rule ids instead of firing again, as `_fitness.score_rulebase` does (`_fitness.py:489-491`).
  `compute_association_degrees` and `_class_beliefs` can then reuse the post-pruning association matrix that
  `_winning_rules` just built.
- Class: bit-identical. Each rule is fired from its own conditions, so a column of the subset equals the column
  of a fresh firing; the contiguous copy gives the layout of a fresh matrix (checked: firing and column sums
  equal, `profiles/eval_identity_checks.py` items 4-5; `firing[:, keep]` alone is not C-contiguous).
- Evidence: measured (firing 14.7% of finalization on SDSS17 and 10.2% on heloc for 3 computations; 2 of 3 are
  avoidable). The copy of X: code reading only.
- Matters when: genetic learner; the copy matters on wide tasks (Bioresponse, hiva_agnostic, APSFailure).
- Effort / risk: S for the identity fix, M for seeding the cache (the scope's key is `(X, truth, rule ids)`; a
  helper on `MasterRuleBase` must own it); the mixture-pruning branch (`rule_mixture.prune_by_mixture`) passes
  `np.asarray(X)` too and has the same miss.
- Verify: count `_firing_from_truth` per finalization (3 -> 1); outputs as in EVAL-01.

### EVAL-26: on wide data, finalization fuzzifies every feature for rules that use a few (call site, cross-reference)
- Where: `ex_fuzzy/evolutionary_fit.py:800-803` `_finalized_rule_base` (the memberships it hands to
  `evalRuleBase(..., precomputed_truth=...)`, `ex_fuzzy/eval_rules.py:39`); another auditor's file, recorded here
  because it is the evaluator's input.
- Now: with searched partitions the problem holds no memberships, so finalization calls
  `rules.compute_antecedents_memberships(rule_base.antecedents, X)`: all d features x terms x n, although the
  decoded rule base uses at most nRules x nAnts features (120 by default) and the evaluator reads only the
  conditions of the rules. Without `precomputed_truth` the rule base itself would fuzzify the used features only
  (`MasterRuleBase._shared_used_features`).
- Change: `rules._used_antecedents_memberships(rule_base.antecedents, X, rule_base._shared_used_features())`
  (the used features' memberships, an empty tuple for the others), computed once before pruning; pruning can only
  shrink the set of used features.
- Class: bit-identical: the same arrays for every feature a rule reads, and nothing else is read. Checked
  (`bgpy profiles/eval_used_memberships_check.py Bioresponse 600 t1` and `heloc 2000 t1,t2 6 2`): firing, rule
  weights and per-rule accuracy from the used features' memberships equal those from all memberships, Type-1
  (115 of 1,774 features used; 8 of 23) and Type-2 (8 of 23; the gathered kernel accepts the list with empty
  entries: `bgpy profiles/eval_gather_part_check.py`). Mixture pruning
  passes the list to `compute_firing_strengths` only (`rule_mixture.py:86`, `:388`), so the same holds there by
  reading; not run.
- Evidence: measured (`bgpy profiles/eval_finalize_profile.py Bioresponse 4`, 2,000 x 1,774: the memberships of
  all features are 56.8% of finalization; decoding the chromosome into a rule base, `_construct_ruleBase`, is
  another 26.3%; everything `evalRuleBase` does is 13.2%). On heloc (23 features) and SDSS17 (11) the memberships
  are 4.1% and 3.6%. The fuzzification alone, 600 x 1,774 with 115 features used: 0.079 s for all against
  0.006 s for the used (efficiency cores, provisional). Grid record: Bioresponse 4.2 s of finalization for 48
  incumbents, hiva_agnostic 0.9 s for 17.
- Matters when: genetic learner with searched partitions on wide tasks (Bioresponse, hiva_agnostic, and by width
  kddcup09_appetency, APSFailure, MIC).
- Relation to the decided list: A10 gave finalization one membership computation ("computes the selected
  optimized memberships once"); this narrows that one computation to the features the rules use, with the helper
  the rule base already uses for prediction. Not a re-proposal of A10.
- Effort / risk: S.
- Verify: finalization outputs equal (as EVAL-01) on a wide task; count `fuzzyVariable.compute_memberships` calls
  per finalization (d -> used features).

### EVAL-27: Type-2 rule bases fire through a kernel that costs rules x features, not conditions (cross-reference)
- Where: `ex_fuzzy/rules.py:137` `_gather_rule_firing` (lines 160-164), reached from
  `MasterRuleBase._firing_from_truth` (`rules.py:2288`) by every firing of a Type-2 rule base that has
  memberships: `evalRuleBase` in finalization and on the object fallback, and `predict` (`rules.py:2255`
  computes the used features' memberships and takes the same route: checked, the kernel accepts them).
  Another auditor's file; found while timing the evaluator.
- Now: it stacks the dense antecedents of all rules into an R x d matrix and calls the dense gather
  (`_gather_firing_from_arrays`), which reduces over the full feature axis with a one for every unused feature.
  The per-rule loop it replaces (`RuleBase._loop_rule_firing`) and the condition-row kernel the search uses
  (`_gather_firing_from_conditions`, `rules.py:371`, documented as bit-identical to the dense gather) both cost
  the number of conditions.
- Change: build `_ConditionRows` from the rules (their conditions are known: `rules.rule_condition_arrays`) and
  call `_gather_firing_from_conditions`; or return None when the rules are short against d, so the loop runs.
- Class: bit-identical. Falling back to the loop is the variant measured here: gathered and looped arrays equal
  in every case timed. The condition-row variant is bit-identical by the library's own contract
  (`tests/test_sparse_genetic.py`); not run by me.
- Evidence: measured (`bgpy profiles/eval_t2_gather_wide.py <task> <rows>`, Type-2, 30 rules of 4 conditions,
  precomputed memberships, best of 3; efficiency cores, provisional): gathered against looped, heloc
  2,000 x 23: 0.098 s against 0.029 s (3.4 times); APSFailure 400 x 338: 0.353 against 0.008 (45 times);
  Bioresponse 400 x 1,774: 4.05 against 0.020 (201 times). Equal arrays each time.
- Relation to the decided list: this is A01's kernel ("batched indexed gathering: execute for T2"), not a new
  proposal of it. A01 kept the full feature axis on purpose, for parity with the original Type-2 product
  (`SPEED_UP.md`, fourth increment: "reduces over the original full feature axis"). Later work established that
  leaving the ones out changes no bit (`LLM/DEVELOPMENT.md`, "Firing visits only the conditions of each rule ...
  exact, not close") and gave the array route a width switch (`FitRuleBase.condition_gather_ratio`,
  `evolutionary_fit.py:2687-2691`); the object route was left on the dense gather. A01's note also says that
  prediction keeps its prior path; today `compute_firing_strengths` hands the used features' memberships to
  `_firing_from_truth`, and the gathered kernel takes them (checked: `bgpy profiles/eval_gather_part_check.py`),
  so Type-2 prediction pays this too.
- Matters when: Type-2 (interval) models, more with width: finalization, the object fallback of EVAL-04, and
  prediction. No benchmark learner is Type-2, so no effect on the equal-time grid.
- Effort / risk: S-M; the exactness contract of A01 applies (ordered product, don't-cares, disabled rules fire 0).
- Verify: `np.array_equal` of the two kernels on the randomized T2 cases A01 used; count of gathered elements
  per call.

### EVAL-04: the object fallback evaluates every candidate three times over
- Where: `ex_fuzzy/eval_rules.py:319` `add_rule_weights`, `:411` `classification_eval`, `:39` `__init__`; callers
  `evolutionary_fit.py:2184-2187` `_evaluate_slow`, `utils.py:679-682` `mcc_loss`, `_fitness.py:518-527`
  `score_rulebase_objects`.
- Now: with a custom loss, `_evaluate_slow` builds an evaluator and calls `add_rule_weights` (own scope), then the
  loss (`utils.mcc_loss` is the library's example) builds a second evaluator, calls `add_rule_weights` (new scope)
  and `classification_eval`, which calls `add_rule_weights` a third time (new scope). Counted per candidate
  (`bgpy profiles/eval_fallback_counts.py`, optimized partitions): **3 firings, 3 fuzzifications of the used
  features, 6 support and 6 confidence reductions, 2 evaluators** for one MCC. Each `evalRuleBase.__init__` copies
  `y` (`np.array(y)[0]`, line 57) to look at one element. `score_rulebase_objects` (general Type-2, labels that
  are not indexes): `add_full_evaluation`, `purge_rules`, `add_rule_weights`, `winning_rule_predict` = 3 firings
  per candidate (code reading; the last call is outside any scope).
- Change: open one `rule_base._firing_cache_scope()` around the whole candidate in `_evaluate_slow` and in
  `score_rulebase_objects` (the scope is re-entrant and both evaluators pass the same `X` and
  `precomputed_truth` objects), apply EVAL-01 (a)-(b), drop `mcc_loss`'s own `add_rule_weights` (its
  `classification_eval` does it), and test `y[0]` without copying (`np.asarray(y)`).
  (A count on the general Type-2 path was attempted and stopped: a 2-generation fit of 8 candidates on 150 rows
  did not finish in two minutes on the efficiency cores. Its 3 firings per candidate are from reading the code.)
- Class: bit-identical: the cache returns the array the repeated computation would produce (A10's argument); the
  rest removes repeats.
- Evidence: measured counts (above). Shares on diabetes (409 rows, 2 generations, so sklearn's fixed cost
  dominates): `classification_eval` 51% of the fit, `matthews_corrcoef` 32%, `add_rule_weights` 23%.
- Matters when: custom losses, general Type-2, string labels in `score_rulebase_objects`. No benchmark learner.
- Effort / risk: S; a custom loss may mutate the rule base, which the cache key (rule ids) already detects.
- Verify: seeded fit with `custom_loss=utils.mcc_loss`, T1 and T2: same `performance`, rules and predictions; count
  firings per candidate (3 -> 1).

### EVAL-05: bootstrap intervals fire the model once per draw and hold every resampled copy of X
- Where: `ex_fuzzy/eval_rules.py:574` `bootstrap_support_rules`, `:588` `bootstrap_confidence_rules` (called from
  `:554-555`); `ex_fuzzy/bootstrapping_test.py:37` `generate_bootstrap_samples` (66-69).
- Now: `generate_bootstrap_samples` builds a list of `n_samples` resampled `(X[idx], y[idx])` pairs before any is
  used: memory `n_samples x n x d x 8` bytes (100 draws of a 40,533 x 170 matrix = 5.5 GB), twice (once for the
  confidence interval, once for the support one). Each draw then recomputes memberships and firing on its copy:
  2 x n_samples full inference passes.
- Change: fire once on X; per draw take `idx = np.random.choice(n, n, replace=True)` (same call, same order) and
  reduce `firing[idx]` with `y[idx]`. No copy of X.
- Class: bit-identical with the same NumPy global seed: firing is computed per sample, so
  `firing(X[idx]) == firing(X)[idx]`, both C-contiguous (checked, with the supports and confidences of a draw:
  `profiles/eval_identity_checks.py` item 4). The draws of one interval must stay consecutive calls of
  `np.random.choice`, as now.
- Evidence: measured (`bgpy profiles/eval_resampling_profile.py heloc 20 20`: the two intervals are 28% of
  `p_bootstrapping_rules_validation` at 20 draws, 40 firings where 1 is needed). Memory: code reading.
- Matters when: `p_value_validation` on anything large (default 100 draws). No benchmark learner.
- Effort / risk: S; `generate_bootstrap_samples` is public, keep it and add an index generator.
- Verify: `np.random.seed(s)`; intervals equal with `==` to the current ones; peak memory.

### EVAL-06: support and confidence loops rebuild the class mask per rule; the grouped kernel exists
- Where: `ex_fuzzy/eval_rules.py:98` `compute_pattern_support` (126-137), `:198` `compute_pattern_confidence`
  (223-231); the aux variants `:145` (168-174) and `:240` (261-267).
- Now: for each rule: `np.equal(y, consequent)` (O(n), though only K masks exist), `np.array(..., dtype=int)` (a
  second O(n) pass and an int64 temporary), `firing[:, ix]` (strided column), a product and a mean. The aux
  variants loop classes x rules and recompute the mask and the denominator inside the inner loop.
- Change: use the per-class masks once (`_fitness._ClassMaskCache`) and the consequent-run grouping of
  `_fitness._dominance` (A06, implemented for the search). `_dominance` already holds the two factors as
  separate arrays per consequent run (`_fitness.py:265-280`: `support`, `confidence`, then
  `scores[rows] = support * confidence`), so returning them is a few lines.
- Class: bit-identical if the A06 layout rule is kept (every reduced axis contiguous). A06 validated the product
  on 720 randomized T1/T2 cases; here checked that `_dominance` equals the evaluator's scores on one T1 and one T2
  rule base (`profiles/eval_followup_checks.py`). The factors need the same randomized test.
- Evidence: measured (`compute_pattern_support` self time is 44% of its cumulative time on SDSS17: the masks and
  conversions, not the reductions).
- Matters when: after EVAL-01 the single remaining pass; low.
- Effort / risk: S-M; exactness of the T2 denominator (strided view) is the known trap (A06 kept its per-rule
  call). The aux variants (one value per rule and class) are not covered by `_dominance`.
- Verify: `_dominance_reference` parity test extended to the two factors.

### EVAL-07: `rule_report` asks the evaluator for firing it already has (cross-reference)
- Where: `ex_fuzzy/eval_rules.py:98`, `:198` (no `firing=` argument); caller `ex_fuzzy/rule_protocol.py:210-212`
  `_rule_rows`.
- Now: `_rule_rows` receives `firing` and still calls `compute_pattern_support()` and
  `compute_pattern_confidence()` outside any scope: two more fuzzify-and-fire passes per report.
- Change: let both methods take the firing matrix (or open `_firing_cache_scope` in the caller).
- Class: bit-identical if the matrix passed is the one `compute_firing_strengths(model.prepare_inputs(X))`
  returns; unconfirmed that `_rule_rows`'s `firing` is that array (rule_protocol is another auditor's file).
- Evidence: code reading only; grid record: "rule report about 0.2 s" per unit, off the clock.
- Matters when: every benchmark unit's report (not charged).
- Effort / risk: S.
- Verify: report rows equal; count firings.

### EVAL-08: small per-call waste
- Where: `ex_fuzzy/eval_rules.py:57-59` `__init__`; `:435` `size_antecedents_eval` (458-462); `:475`
  `effective_rulesize_eval` (497).
- Now: `np.array(y)[0]` copies y per evaluator; string labels are mapped with
  `list(consequents_names).index(str(y))` per sample (the list is rebuilt n times, O(nK)). The two size methods
  build `np.array(rule.antecedents)` up to three times per rule and reduce it with the builtin `sum` (a Python loop
  over d NumPy booleans). `add_auxiliary_rule_weights` (line 341) repeats EVAL-01's pattern: both aux reductions,
  then `aux_dominance_scores`, which runs both again.
- Change: `np.asarray(y)`; a dict lookup built once; `rules.rule_length(rule)`.
- Class: bit-identical (same integers).
- Evidence: code reading only. The size methods and the aux methods have no caller in the library.
- Matters when: string labels on large n; wide data.
- Effort / risk: S.
- Verify: unit tests of the three methods.

Nothing found:
- Compiled: no loop here needs a kernel; the cost is repeated NumPy reductions and sklearn validation.
- Parallel: the per-rule loops are short O(n) array calls under the GIL; nothing independent and large enough.
- Numerics-changing: none proposed (a BLAS `firing.T @ onehot(y)` would give all supports in one product but
  changes the summation order: rounding-only, and the scores feed pruning thresholds).
- Startup: see EVAL-24 (`from sklearn.metrics import ...` at line 7, three of the five names unused).

## ex_fuzzy/permutation_test.py (243 lines, CRLF)
Checked: all six categories; every function read in full.
Hot paths: per draw of a column test: a copy of X, K x d generator calls with three fancy-index operations each,
and a full inference (fuzzify the used features, fire, argmax). The rule-wise column test does this R x k times.

Inference passes of `evalRuleBase.p_permutation_classifier_validation(n=k, r)`, counted
(`bgpy profiles/eval_resampling_profile.py heloc 20 20`, 1,395 held-out rows, R = 11 rules, k = 20, r = 10): 492 =
(r+1) + (r+k) + R(r+1) + R(r+k). Needed: 1 + k(1+R) = 241. Shares of the 3.55 s: rule-wise column test 73%,
rule-wise label test 22%, model column test 4%; and, cutting the same time another way,
`estimate_og_error_rate` 39.5%, fuzzification 43.8%, `_permute_within_classes` 18.8%, firing 17.7%.

### EVAL-09: the original prediction is recomputed r + 1 times per test and per rule
- Where: `ex_fuzzy/permutation_test.py:97` `estimate_og_error_rate` (110-112); `:147-148`, `:179`, `:207-208`,
  `:237`.
- Now: the model is deterministic, yet `estimate_og_error_rate` predicts the same X r times (default 10) and
  averages equal numbers; the label tests then predict once more for `og_predictions`. The rule-wise tests do it
  for every rule, although `classifierWrapper.predict` is `_winning_rules(X) == nrule` and the winners do not
  depend on the rule: R(r+1) + R r passes for one argmax. A label permutation test needs no inference beyond the
  first.
- Change: compute the winners (and the model's predictions) once per call of
  `p_permutation_classifier_validation` and pass them to the four tests; the original error of rule j is
  `np.mean((winners == j) != new_labels)`. Keep the returned value `np.mean([e] * r)`.
- Class: bit-identical **only if the mean of r copies is kept**: `np.mean([e] * 10) != e` for 33,112 of 81,694
  error rates e = c/n tried (`profiles/eval_identity_checks.py` item 2; also r = 3, 5, 7), and the p-value counts
  `error_rates <= og_error_rate`, so one ulp decides whether a tie counts. Returning `e` itself is a method
  change in exactly the tied draws. (Side note, not a speed finding: for the same reason "ties count as extreme"
  holds today only when the mean rounds up or exactly.)
- Evidence: measured (251 of 492 passes are repeats at k = 20: 51%; `estimate_og_error_rate` 39.5% of the
  validation). At the defaults (k = 100, r = 10) the repeats are (21(1+R) - 1) / (121(1+R)) = 17% of the passes.
- Matters when: `p_value_validation`. No benchmark learner.
- Effort / risk: S; `estimate_og_error_rate` is public and takes any classifier: keep it, add the shared path for
  rule bases.
- Verify: same `random_state`: the two model p-values and every rule's `p_value_class_structure` /
  `p_value_feature_coalitions` equal with `==`; count `_winning_rules` (492 -> 241 in the profile above). The
  generator is shared by the four tests in sequence, so the number of draws per test must not change.

### EVAL-10: column tests copy X, permute unused columns and re-fuzzify on every draw
- Where: `ex_fuzzy/permutation_test.py:119` `_permute_within_classes` (121-125); `:181-183`; `:239-241`.
- Now: per draw: `np.array(X, copy=True)` (n x d), then for every class and every column, used by a rule or not,
  `rng.permutation`, a gather and a scatter (K x d Python iterations); then `predict` fuzzifies every used feature
  again. Memberships are functions of one value, so a permuted column has the permuted memberships.
- Change: compute the membership table of the used features once; per draw make the same generator calls in the
  same order (every class, every column, so the stream is unchanged) and apply each permutation to the membership
  rows of that feature only if a rule uses it; fire from the permuted memberships (`precomputed_truth`). No copy
  of X, no fuzzification per draw.
- Class: bit-identical: checked that the memberships of a within-class permuted X equal the same permutations
  applied to the membership table (`profiles/eval_identity_checks.py` item 5), and unused columns do not enter the
  prediction. Skipping the generator calls of unused columns would be a method change (other draws).
- Evidence: measured (fuzzification 43.8% and `_permute_within_classes` 18.8% of the validation; fuzzification
  is 58% of an inference pass).
- Matters when: `p_value_validation`; wide data (the permutation loop is K x d per draw whatever the rules use).
- Effort / risk: M; needs the rule base's used-feature mask and a T2/GT2 membership layout (rows are terms,
  samples on axis 1); a classifier that is not a rule base keeps the current path.
- Verify: as EVAL-09, per test.

### EVAL-11: rule-wise column test draws a fresh set of permuted datasets per rule (method change)
- Where: `ex_fuzzy/permutation_test.py:217` `rulewise_column_permutation_test` (234-243).
- Now: R x k permuted datasets and inferences. The groups of rule j are `labels == consequent_j`, the same for all
  rules of a class, and the winners of a permuted dataset serve every rule.
- Change: draw k datasets per class and score all its rules on each: K x k inferences instead of R x k.
- Class: **method change**: other draws per rule (each rule's p-value is still a valid Monte Carlo p-value; rules
  of a class become dependent through shared draws).
- Evidence: code reading; the test is 73% of the validation in the profile above.
- Matters when: many rules per class.
- Effort / risk: S; changes every seeded p-value.
- Verify: distribution of p-values under the null on held-out noise, not identity.

Nothing found:
- Batched label draws: `rng.permuted(np.tile(labels, (k, 1)), axis=1)` gives the same permutations and leaves the
  generator in the same state as k calls of `rng.permutation` (checked, int and bool labels), but it is slower
  (0.81 s against 0.56 s for n = 40,533, k = 200) and holds k x n values. The loop stays.
- Compiled: no; the per-draw work is array calls.
- Parallel: the draws of all four tests come from one generator in sequence; splitting them over workers needs one
  generator per rule or per block, which is a method change. What blocks it is the stream, not pickling.
- Caching between calls: nothing persists, correctly (X may change).
- Startup: `import pandas` (line 23) is unused; `ClassifierMixin` (line 25) is only the base of
  `classifierWrapper`: see EVAL-24.

## ex_fuzzy/bootstrapping_test.py (255 lines)
Checked: all six categories; every function read in full.
Hot paths: `generate_null_distribution`: nSamples x nRules (100 x 10) random rules, each with one generator call
per antecedent and one membership evaluation of n samples per condition (about d x terms / (terms + 1) conditions
per random rule, since every feature draws a code in [-1, terms)).

Shares of `p_bootstrapping_rules_validation` (20 draws, heloc held-out, same profile): null distribution 71%
(`membership_randomrule` 36%, `generate_random_rules` 30%), the two bootstrap intervals 28% (EVAL-05).

### EVAL-12: random rules are drawn with one O(d) generator call per antecedent (quadratic in features)
- Where: `ex_fuzzy/bootstrapping_test.py:74` `generate_random_rules` (line 91).
- Now: `np.random.randint(-1, n_linguistic_variables, size=1)[0]` with `n_linguistic_variables` the list of the d
  term counts (`generate_null_distribution`, line 193): each call converts and broadcasts the d bounds and returns
  one value, bounded by the first variable's count (checked: with bounds `[3, 5, 2, 9]` only -1..2 is ever drawn).
  d calls per rule, so O(d^2) per random rule: 0.72 s per rule at d = 1,776, i.e. minutes for the default 1,000
  rules.
- Change: one `np.random.randint(-1, n_linguistic_variables[0], size=nAnts)` per rule, then the same
  `np.random.choice(class_names)`.
- Class: bit-identical with the same NumPy global seed: the legacy generator gives the same values for one batch
  as for the consecutive single draws (checked on whole rule lists, d = 23 and 200, 50 rules:
  `profiles/eval_misc_profile.py`). Using each variable's own count instead of the first would be a method
  change (and arguably the fix).
- Evidence: measured (`bgpy profiles/eval_misc_profile.py`: 0.089 s against 0.0013 s at d = 23, 1.20 s against
  0.0083 s at d = 200; efficiency cores, provisional).
- Matters when: `p_value_validation` on wide data. No benchmark learner.
- Effort / risk: S.
- Verify: `np.random.seed(s)`; the rule lists and `boot_p_value` of every rule equal.

### EVAL-13: every random rule re-evaluates memberships that do not depend on the rule or the labels
- Where: `ex_fuzzy/bootstrapping_test.py:99` `membership_randomrule` (121-127); `:132` `quality_metric_rule`
  (148, 150, 159); `:174` `generate_null_distribution` (195-200).
- Now: per random rule, one `membership(X[:, i])` call per condition (O(n) each): 1,000 rules x about 0.75 d
  conditions, though only d x terms distinct arrays exist. For a variable with ordinal conditions it calls
  `compute_memberships` (all terms) to read one row. `quality_metric_rule` also sorts y per rule
  (`np.unique(y)`, result unused) and rebuilds the two class index arrays per rule.
- Change: in `generate_null_distribution` / `compute_rule_p_value` build the membership arrays of each
  (feature, code) once (lazily, in a dict) and the index arrays of each class once; multiply in the same feature
  order; delete the unused `np.unique`.
- Class: bit-identical: the same arrays multiplied in the same order, the same index arrays.
- Evidence: measured (`membership_randomrule` 36% of the bootstrap validation at 20 draws; the null distribution
  71%).
- Matters when: `p_value_validation`; memory of the cache is d x terms x n x 8 bytes (bound it on wide data by
  caching only what was requested).
- Effort / risk: S.
- Verify: as EVAL-12.

Nothing found:
- Compiled / parallel: after EVAL-12 and EVAL-13 the null distribution is 1,000 products of cached arrays;
  independent, but the rules come from the global legacy generator in sequence, so workers would change the
  stream (method change).
- Numerics-changing: using one set of bootstrap resamples for both intervals would halve EVAL-05's gathers and
  change every interval (method change); not proposed.
- Memory trap: `generate_bootstrap_samples` (line 66-69), recorded under EVAL-05.
- Startup: `import pandas` (line 29) unused; `ClassifierMixin` (line 31) is used only in two `isinstance` tests:
  see EVAL-24.

## ex_fuzzy/pattern_stability.py (809 lines)
Checked: all six categories; every function and method read in full.
Hot paths: `pattern_stabilizer.generate_solutions`: n independent genetic fits in a Python loop, each on its own
train/test split. Everything else is bookkeeping on at most n x nRules rule keys.

Shares (`bgpy profiles/eval_stability_profile.py diabetes 4 5`, 4 fits of 5 generations with shared partitions):
fits 92% of `rule_set_stability` (finalization is 32% of such short fits: EVAL-01 to 03), `train_test_split` 6.4%,
memberships of the training rows 0.4%, `forward` on the test rows 0.4%, the whole rule-set summary 0.07%.

### EVAL-14: the refits are independent and serial; nothing blocks a process pool
- Where: `ex_fuzzy/pattern_stability.py:390` `generate_solutions` (loop 399-429).
- Now: n fits one after another. Fit ix depends only on `ix` (the split's `random_state`, or `random.seed(ix)` in
  the stratified branch) and on the constructor's seed (`random_state=33`, the same for every fit: only the split
  varies). No state is carried between iterations.
- Change: run the iterations in a process pool (`runner` already names a worker count, but it is passed to the
  classifier as its thread count); each worker returns `(rule_base, accuracy)`, not the classifier, which keeps
  its training matrix (`self.X`).
- What blocks it: nothing found in pickling. Round trips in one process (`pickle.loads(pickle.dumps(...))`, same
  script): linguistic variables, a fitted rule base (predictions and rule keys equal after the round trip), a
  fitted and an unfitted classifier and the stabilizer all work. `SPEED_UP_REVIEW` C05 records the same for
  spawned workers, and C08 measured two serial fits in two processes. Shared state: none (the fit-local caches
  are private to a fit). Costs to mind: each worker imports the library (EVAL-24) and receives a copy of X; the
  stratified branch seeds the global `random` module, which is per process. `check_shared_variables` compares by
  value, so unpickled copies of the variables pass (except with NaN parameters, see the side note).
- Class: bit-identical expected (each fit is seeded and the genetic routes are bit-identical by design, the
  timing-based route probe included), **unconfirmed**: no multi-process run was allowed in this audit.
- Evidence: measured share (fits 92%); pickling measured in-process; parallel speed not measured.
- Matters when: `stability_report` and `rule_set_stability`. (`rule_protocol.stability_report` takes fitted
  models and uses only the summary, EVAL-15.) No benchmark learner.
- Effort / risk: M; worker count against the machine's 8 performance cores; memory n_workers x X.
- Verify: rule keys, frequencies, Jaccard summary and accuracies equal to the serial run for the same n.

### EVAL-15: the summary derives every rule base's keys twice and the variables' spec once per fit
- Where: `ex_fuzzy/pattern_stability.py:221` `rule_set_stability_summary` (245-254); `:96` `pairwise_jaccard`
  (117-118); `:275` `_selection_counts`; `:42` `rule_keys`; `:267` `_variable_names`; `:149`
  `check_shared_variables` (159-165).
- Now: `rule_keys(rb)` runs in `_selection_counts` and again in `pairwise_jaccard`: 2F calls, each rebuilding the
  names of all d variables and their terms (`_variable_names`, O(d x terms)) and scanning every dense rule over d
  codes. `check_shared_variables` builds, for every fit, a list with one `np.asarray(...).tolist()` per fuzzy set
  (F x d x terms array constructions), even when the rule bases hold the same variable objects, as they do when
  the fits share `linguistic_variables`. Pairwise Jaccard is F(F-1)/2 set operations on at most nRules keys:
  quadratic in fits and small (8% of the summary at F = 30, 16% at F = 100, where the summary takes 0.6 s).
- Change: compute the key sets once and pass them to both consumers; skip the spec when
  `rb.antecedents is rule_bases[0].antecedents`; build `_variable_names` once per distinct variable list.
- Class: bit-identical (same keys, same counts, same floats).
- Evidence: measured (same script; the small case again after warm-up): 30 fits x 30 rules x 20 variables
  0.065 s; x 1,776 variables 7.2 s under cProfile, of which `check_shared_variables` 55% and `rule_keys` 43%
  (`_variable_names` 29%, the rest mostly the scan of dense rules over d codes).
- Matters when: wide data only; still small against the fits.
- Effort / risk: S.
- Verify: the summary dict equal on recorded rule bases.

Side notes (correctness, found while measuring; not speed findings):
- `check_shared_variables` fails on variables with NaN membership parameters (categorical sets from
  `utils.construct_partitions` on credit-g: 58 of them) even when all fits share the same objects, because the
  specs compare NaN with `!=`. The identity shortcut of EVAL-15 removes this case.
- `count_unique_patterns` (line 449-450) keys patterns by `str(array)`; NumPy abbreviates arrays above 1,000
  elements with `...`, so rules over more than 1,000 features can collide.

Nothing found:
- Repeated work between fits worth sharing: memberships of the full X could be computed once and row-sliced per
  split (exact), but they are 0.4% of the fits; partitions are already shared; validation
  (`train_test_split`) is 6.4% only because the data and the fits are tiny.
- Compiled: no. Numerics-changing: none.
- Caching of fits across calls: `stability_report` and `rule_set_stability` each run `generate_solutions`; calling
  both refits everything (documented behaviour; a caller can pass the rule bases to
  `rule_set_stability_summary`).
- Startup: `from sklearn.model_selection import train_test_split` (line 34) adds 0.7% to an import that already
  loads `evolutionary_fit`.

## ex_fuzzy/conformal.py (596 lines)
Checked: all six categories; every method read in full, with `predict_membership_class`, `predict_proba_rules`,
`predict_proba` and `_class_beliefs` of `evolutionary_fit.py`.
Hot paths: `predict_set`: n x K Python iterations, each an O(m_c) sum over the class's calibration scores;
`predict_set_with_rules`: the same plus n x R iterations, each an O(m) sum over a rule's calibration scores.

Measured (`bgpy profiles/eval_conformal_profile.py heloc 2000`: 1,395 calibration rows, 2,000 test rows, 11
rules, 2 classes):

| call | firings | share of the call spent in the wrapped model | where the rest goes |
|---|---:|---:|---|
| `calibrate` | 2 | 76% | the second firing (`_calibrate_rules`) is 48% of the call |
| `predict_set` | 1 | 4.5% | `_compute_p_value` 63%, `_class_label` 21%, loop 8% |
| `predict_set_with_rules` | 2 | 3.5% | `_compute_p_value` 36%, `_get_rule_confidence` 23%, `_class_label` 19%, loop 14% |
| `evaluate_conformal_coverage` | 1 | 4% | `predict_set` 95% |

### EVAL-16: prediction sets are built with a Python loop over samples x classes
- Where: `ex_fuzzy/conformal.py:268` `predict_set` (314-323); `:435` `_compute_p_value` (450); `:144`
  `_class_label`; `:524` `evaluate_conformal_coverage` (571-586).
- Now: for each sample and class: a method call, `np.sum(cal_scores >= score)` over the m_c calibration scores of
  the class (O(n K m_c) comparisons in n K NumPy calls), and `_class_label` (attribute lookups and `.item()`)
  per accepted class. `evaluate_conformal_coverage` then tests `y_test[i] in pred_sets[i]` in K + 1 Python passes.
- Change: sort each class's calibration scores once in `calibrate`; then
  `p[:, c] = (m_c - np.searchsorted(sorted_c, nonconformity[:, c], side='left') + 1) / (m_c + 1)` (0.0 for a
  class without calibration scores), `accepted = p > alpha`, labels resolved once per class, sets built from the
  rows of `accepted`. Coverage and sizes come from `accepted` directly.
- Class: bit-identical: the count of scores >= s is `m - searchsorted(sorted, s, 'left')`, an integer, and the
  division is the same (checked with ties: p-values and sets equal, `profiles/eval_identity_checks.py` item 7 and
  the end of `eval_conformal_profile.py`). **Not with NaN scores**: the per-sample sum ignores a NaN calibration
  score and gives 0 for a NaN test score, the sorted table does not (checked): fall back to the loop when any
  score is NaN (the entropy score clips probabilities but lets NaN through).
- Evidence: measured (the loop is 95% of `predict_set`; the p-values alone: 0.132 s per-sample against 0.0055 s
  with the sorted table at n = 2,000, K = 2, m = 700, `profiles/eval_misc_profile.py`; efficiency cores,
  provisional).
- Matters when: any conformal prediction; grows with test rows x classes x calibration rows. No benchmark learner.
- Effort / risk: S; the stored `_calibration_scores` stay as they are (keep the sorted copies beside them).
- Verify: sets, `class_p_values` and the coverage dict equal on data with tied scores and an absent class.

### EVAL-17: rule-level explanations loop over samples x rules and fire the model twice
- Where: `ex_fuzzy/conformal.py:327` `predict_set_with_rules` (370-372, loop 377-408); `:466`
  `_get_rule_confidence` (473).
- Now: `predict_proba_rules(X, truth_degrees=False)` and then `_class_nonconformity(X)` ->
  `predict_membership_class(X)`: both call `rule_base.compute_association_degrees(X)`, so the model is fuzzified
  and fired twice on the same X. Then, per sample: the class loop of EVAL-16 and a loop over all R rules, with
  `np.sum(cal_scores <= score) / len(cal_scores)` (O(m)) for every rule that fires in an accepted class.
- Change: compute the association degrees once and derive the class beliefs from them with
  `evolutionary_fit._class_beliefs` (what `predict_membership_class` does); p-values as in EVAL-16; rule
  confidences for all samples at once with `np.searchsorted(sorted_rule_scores, scores[:, j], side='right') / m_j`;
  build the dicts only for `(sample, rule)` pairs with a positive score in an accepted class (`np.nonzero`).
- Class: bit-identical: the same association matrix feeds both uses; the share of scores <= s is
  `searchsorted(sorted, s, 'right') / m` (checked with ties, item 7). The entropy score goes through
  `predict_proba`, whose beliefs come from the same association degrees, so one firing serves it too. NaN as in
  EVAL-16.
- Evidence: measured (loops 96% of the call; 2 firings, 3.5%).
- Matters when: explanations for many samples.
- Effort / risk: S-M; the output is a list of dicts per sample, so a Python loop over samples remains, without
  the O(m) sums.
- Verify: the returned list equal (`==`) on tied data.

### EVAL-18: calibration fires the model twice on the calibration set
- Where: `ex_fuzzy/conformal.py:204` `calibrate` (240 and 249); `:452` `_calibrate_rules` (454).
- Now: `_compute_nonconformity_scores` -> `predict_membership_class(X_cal)` and `_calibrate_rules` ->
  `predict_proba_rules(X_cal, truth_degrees=False)`: two computations of the same association degrees.
  `_calibrate_rules` builds one mask per rule (`y_cal == rule_class`, K distinct).
- Change: one `compute_association_degrees(X_cal)`; beliefs from it; one mask per class.
- Class: bit-identical (same matrix).
- Evidence: measured (2 firings; the second is 48% of `calibrate`).
- Matters when: large calibration sets; `fit` calls `calibrate` once.
- Effort / risk: S; the classifier's public methods validate X (`_check_no_missing`) once each: keep one check.
- Verify: `_calibration_scores` and `_rule_calibration` equal.

Nothing found:
- Sorting done more than once: there is no sort today (every p-value is a linear scan); EVAL-16 introduces one
  per class, done once.
- Compiled / parallel: no; after EVAL-16/17 the cost is the wrapped model's inference.
- Numerics-changing: none.
- Startup: `sklearn.base` at line 30 is needed for the estimator base classes; `train_test_split` is already
  imported lazily (line 477).

## ex_fuzzy/persistence.py (597 lines)
Checked: all six categories; every function read in full, with the callers in `rule_import.py` (474-475, 882,
1428, 1466, 1486).
Hot paths: `load_fuzzy_rules`: per rule two dense arrays of d floats and a `RuleSimple`; per condition three
regex calls and a list scan. `save_fuzzy_variables` / `load_fuzzy_variables`: per fuzzy set a handful of string
operations (linear in the text).

Measured (`bgpy profiles/eval_persistence_profile.py 1776 200`: 1,776 variables x 3 terms, 200 rules of 4
conditions; absolute times are fractions of a second on efficiency cores): `save_fuzzy_variables` 0.29 s,
`load_fuzzy_variables` 0.43 s, `load_fuzzy_rules` dense 0.46 s and sparse 0.12 s, `MasterRuleBase.print_rules`
(rules.py) 0.62 s. A default FERL model's rule form on heloc has 3 rules and 23 terms: persistence is
milliseconds there. Not on the charged path of the benchmark.

### EVAL-19: dense loading builds two float arrays of d per rule and converts them element by element
- Where: `ex_fuzzy/persistence.py:154` `load_fuzzy_rules` (235-237, 266, 275); cost lands in
  `rules.py:846` `RuleSimple.__init__` (`list(map(int, antecedents))`) and `rules.py:1317`
  `delete_rule_duplicates`.
- Now: per rule `np.ones(d)` (modifiers, always, even without a `(MOD ...)` clause) and `np.zeros(d) - 1`
  (antecedents); `RuleSimple` then converts the d NumPy floats to ints one by one (52% of the dense load at
  d = 1,776), and duplicate removal hashes `tuple(antecedents)` and `tuple(modifiers.tolist())` of every rule
  (22%). O(R x d) in time and memory for rules that hold 4 conditions. The sparse path is 4 times cheaper.
- Change: build the antecedents as a Python list `[-1] * d` and set the parsed codes (no float round trip).
  Giving dense rules `modifiers = None` when the text has no `(MOD ...)` clause, as the sparse branch does, would
  remove the second array and the hash of d ones; see the class.
- Class: the list change is bit-identical (same ints). `modifiers = None` gives the same inference
  (`x ** 1.0 == x`; firing checked equal) but changes rule identity: `RuleSimple._identity` includes the
  modifiers, so a loaded rule would start to equal a freshly built one with the same conditions (today it does
  not: checked). State it as an API change if adopted.
- Evidence: measured (shares above). The all-ones modifiers also slow prediction of a loaded dense model: every
  condition goes through `membership ** modifier`, and such rules are excluded from the sparse plan: Type-1
  firing of 30 rules x 4 conditions on 5,577 rows took 1.20 times as long with them, fuzzification included
  (`profiles/eval_followup_checks.py`; efficiency cores, provisional). **For Type-2 it is the reverse today**:
  the modifiers send a loaded model to the loop, which is faster than the dense gather a `None` would select
  (0.36 times the time on heloc, more on wide data: EVAL-27). So for Type-2 the `modifiers = None` variant
  should wait for EVAL-27.
- Matters when: wide rule bases loaded from text; `'auto'` picks dense below `rules.DENSE_RULES_MAX_BYTES`.
- Effort / risk: S.
- Verify: round trip of printed rule bases: rules equal, predictions equal; time the load at d = 1,776.

### EVAL-20: three regex calls per condition, two of them for a clause that is usually absent
- Where: `ex_fuzzy/persistence.py:78` `_extract_mod_word` (92-93), `:99` `_remove_mod_completely` (113-115),
  called at 241-242; `:49` `_condition_code` (60).
- Now: every condition runs `re.search` and `re.sub` with a pattern given as a string (a cache lookup in `re`
  each time) although `(MOD` is rarely in the text, and `_condition_code` rebuilds the list of the variable's
  compound names per condition.
- Change: `if '(MOD' in antecedent:` before both calls, with the pattern compiled once at module level like the
  others; a set of compound names per variable built once per load.
- Class: bit-identical (same parse).
- Evidence: measured (the two MOD helpers are 36% of the sparse load: 0.042 of 0.118 s for 800 conditions).
- Matters when: loading large printed rule bases; small in absolute terms.
- Effort / risk: S.
- Verify: parser tests, with and without modifiers, ordinal and compound conditions.

Cross-references (callers in another auditor's file):
- `rule_import.py:474-475` serialises the variables of every one-vs-rest member with `save_fuzzy_variables` only
  to compare the texts (K x d x terms string work); an identity test of the variable lists first would skip it.
- `rule_import.py:882` calls `_exact_set_line` per condition of an additive model as a dictionary key; fine at
  FERL's sizes (4 calls on heloc).
- `rules.py:766` `_printed_conditions` scans all d codes of a dense rule through `RuleSimple.__getitem__`
  (355,200 calls for 200 rules at d = 1,776: 96% of `print_rules`); `rules.rule_condition_arrays` or
  `_rule_items` gives the conditions without the method call per code.
- `rules.py:137` `_gather_rule_firing`: see EVAL-27 (a Type-2 model loaded from text has all-ones modifiers and
  so takes the loop, which is the faster route today: 0.14 s against 0.40 s on heloc,
  `profiles/eval_followup_checks.py`).

Nothing found:
- String building: `+=` in `print_fuzzy_variable` / `save_fuzzy_variables` is linear here (measured 0.29 s for
  741,288 characters, 72% of it inside `print_fuzzy_variable` itself: formatting and joins). Converting to Python
  floats before `str` gives the same text but no gain (0.066 s against 0.057 s for 20,000 values).
- Parsing on load: `load_fuzzy_variables` is one pass over the lines; 60% of its time is the loop itself
  (`float()` and splits), the rest object construction.
- Compiled / parallel / numerics-changing: nothing applicable.
- Work at import: nine regexes compiled (negligible). The import itself costs what `fuzzy_sets` costs: EVAL-25.

## ex_fuzzy/vis_rules.py (271 lines)
Checked: startup and "surprisingly slow", as asked; all four functions read in full.
Hot paths: none in training or prediction. `plot_fuzzy_variable` imports matplotlib inside the function (line 26):
nothing of matplotlib loads at import (checked in `sys.modules`). The module is imported at the top of
`evolutionary_fit.py` (line 52) and costs only its `import pandas`, which is loaded anyway.

### EVAL-21: the rule matrix is filled one pandas cell at a time
- Where: `ex_fuzzy/vis_rules.py:145` `matrix_rule_base_form` (161-165).
- Now: `res.loc[ix, antecedent.name] = rule.antecedents[jx]` for every rule and variable: R x d label-based
  scalar assignments.
- Change: `pd.DataFrame(np.array([rule.antecedents for rule in rule_base], dtype=float), columns=names)`.
- Class: bit-identical frame (checked with `DataFrame.equals`), for unique variable names; with duplicated names
  `.loc` writes every column of that name, which the direct form does not reproduce.
- Evidence: measured (`bgpy profiles/eval_misc_profile.py`: R = 30, d = 400: 4.65 s against 0.006 s; efficiency
  cores, provisional).
- Matters when: inspection of wide rule bases only.
- Effort / risk: S.
- Verify: frames equal on rule bases with and without ordinal codes.

### EVAL-22: useless columns are dropped one at a time (quadratic in features)
- Where: `ex_fuzzy/vis_rules.py:170` `filter_useless_columns` (180-182).
- Now: one `df.drop(column, axis=1, inplace=True)` per all-don't-care column; each drop rebuilds the frame, so
  the cost is O(d^2 R) when most columns are unused, the normal case. pandas 3.1 also warns on each call that
  `inplace` is deprecated.
- Change: collect the columns and drop them in one call (or return `df.loc[:, keep]` if the in-place contract is
  given up).
- Class: bit-identical frame (checked).
- Evidence: measured (same script: d = 400: 4.41 s against 0.18 s; d = 100: 0.23 s against 0.04 s).
- Matters when: inspection of wide rule bases only.
- Effort / risk: S.
- Verify: frames equal.

Nothing found:
- `rules_to_latex`: `iterrows` over R rows; output is R x d cells anyway.
- `plot_fuzzy_variable`: matplotlib's own cost per figure; `plt.style.use` per call is small.
- Compiled / parallel / numerics-changing: not applicable.

## ex_fuzzy/eval_tools.py (238 lines)
Checked: all six categories; both functions and the class read in full.
Hot paths: `eval_fuzzy_model` -> `get_metric` -> one full `predict` per metric.

### EVAL-23: the report predicts each split twice
- Where: `ex_fuzzy/eval_tools.py:172` `eval_fuzzy_model` (209-226); `:126` `get_metric` (159-163).
- Now: accuracy and MCC are each computed through `get_metric`, which predicts: 4 inference passes (train and
  test, twice each). With string labels against index predictions, `get_metric` maps labels with
  `list(unique_classes).index(str(y))` per sample (the list rebuilt n times).
- Change: predict once per split inside `eval_fuzzy_model` and pass the predictions to both metrics; a dict for
  the label map.
- Class: bit-identical (the model is deterministic; same predictions, same metric calls).
- Evidence: code reading only.
- Matters when: reports on large data. No benchmark learner.
- Effort / risk: S.
- Verify: printed report equal.

Nothing found:
- Caching, compiled, parallel, numerics-changing: nothing else here; the bootstrap printing delegates to
  `print_rules`.
- Startup: `import pandas` (line 28) is unused; `import sklearn.metrics` (line 29) is used by name lookup
  (`getattr(metrics, metric)`), and the module imports `evolutionary_fit` anyway.

## ex_fuzzy/__init__.py (67 lines)
Checked: startup (the only category that applies); the whole file read.
Hot paths: none. `__getattr__` imports a submodule on first access.

Import time, measured (efficiency cores: shares and ranking only).

`bgpy -X importtime -c "import ex_fuzzy" 2> profiles/importtime.txt`: the package itself is 1.7 ms cumulative
(`ex_fuzzy` 1.0 ms self, `ex_fuzzy._version` 0.7 ms). It loads no dependency: `sys.modules` holds `ex_fuzzy` and
`ex_fuzzy._version` only. The rest of the log is the interpreter: `site` 44.0 ms, of which the editable-install
finder `__editable___ex_fuzzy_3_5_0_finder` 36.4 ms (pathlib 29.3 ms, urllib.parse 9.2 ms, re 16.7 ms), i.e. the
development install, not the library.

The cost is paid at the first submodule. Fresh-process `import ex_fuzzy.<module>` (`profiles/importtime_*.txt`,
`profiles/eval_import_increments.py`, and loops of one-line `bgpy -c` imports):

| import | seconds (eff. cores) | what loads |
|---|---:|---|
| `ex_fuzzy` | 0.002 | nothing |
| `fuzzy_sets`, `rules`, `persistence`, `vis_rules` | 1.3-1.5 | numpy, pandas (294 modules); no sklearn, no scipy |
| `permutation_test`, `bootstrapping_test` | 4.9 | + sklearn (93 modules), scipy (493) |
| `eval_rules`, `utils`, `rule_protocol` | 5.3-5.7 (3.4 in the `-X importtime` log) | + sklearn.metrics (151 sklearn modules) |
| `evolutionary_fit`, `ferl_deep`, `eval_tools`, `conformal`, `pattern_stability` | 3.9-5.5 | the same set |
| `classifiers`, `ferl` | 5.0-5.8 | the same set |

Run-to-run noise is large on these cores (other audits share them): the same import measured 3.4 s in one log
and 5.5 s in a fresh-process loop, and pandas was 13% of one log and 24% of another. Read the shares as plus or
minus several points; the ranking of the packages was the same in every run.

Heaviest packages by self time in `import ex_fuzzy.evolutionary_fit` (4.0 s, 1,541 modules): scipy 49.6% (493
modules), pandas 13.2% (300), sklearn 9.6% (161), numpy 6.7% (146), pyarrow 4.7% (11), narwhals 1.9%, joblib
0.8%; all `ex_fuzzy` modules together 0.5%. Incremental cost in one process, in the order the library imports
them: numpy 226 ms, pandas 1,378 ms, `sklearn.base` 3,770 ms (it brings all 493 scipy modules, `scipy.stats`
included), `sklearn.utils.validation` 0, `sklearn.metrics` 373 ms, `sklearn.model_selection` 41 ms.

Two facts decide what laziness can buy:
- `sklearn.base` alone imports pandas and `scipy.stats` in this environment (sklearn 1.9.1: both through
  `sklearn.utils.fixes`; `profiles/importtime_sklearn_base.txt`: pandas 1,548 ms and `scipy.stats` 1,897 ms
  cumulative under it). With numpy first and pandas not yet loaded, `sklearn.base` costs 4,730 ms and loads the
  294 pandas modules itself. So every module that defines a scikit-learn estimator pays the whole 4-5.5 s whatever
  Ex-Fuzzy imports, and dropping `import pandas` from such a module saves nothing.
- No optional dependency is imported at import time: pymoo, torch, evox, matplotlib and networkx are absent from
  `sys.modules` after importing every module listed above (checked per module).

A caveat on the logs: `from . import rules` (any name in `_SUBMODULES`) resolves through `__init__.__getattr__` and
`importlib.import_module`, which `-X importtime` does not instrument. `ex_fuzzy.rules`, `fuzzy_sets`, `eval_rules`
and the others therefore have no line in the logs: their time is folded into the importing module's "self" and
their third-party imports appear under it. The logs are right for package shares; the attribution to Ex-Fuzzy
modules above comes from `sys.modules` differences and from reading the top-level imports of every module.

### EVAL-24: modules that need no estimator import scikit-learn (and unused pandas) at top level
- Where: `ex_fuzzy/eval_rules.py:7` (`accuracy_score, f1_score, precision_score, recall_score,
  confusion_matrix`: only `accuracy_score` is used; `matthews_corrcoef` is already imported inside
  `classification_eval`, line 425); `ex_fuzzy/permutation_test.py:23` (`pandas`, unused) and `:25`
  (`ClassifierMixin`, base of `classifierWrapper` only); `ex_fuzzy/bootstrapping_test.py:29` (`pandas`, unused) and
  `:31` (`ClassifierMixin`, two `isinstance` tests, lines 191 and 243); `ex_fuzzy/eval_tools.py:28` (`pandas`,
  unused). `eval_rules.py:11-12` imports `permutation_test` and `bootstrapping_test` at top level, so their
  imports are `eval_rules`'s too.
- Now: `import ex_fuzzy.eval_rules` loads sklearn.metrics and all of scipy: 5.5 s against 1.4-1.5 s for `rules`.
  Through it `utils` (line 22, e.g. for `construct_partitions`) and `_fitness` (line 13) do too.
- Change: with EVAL-02 `eval_rules` needs no `accuracy_score`; keep `matthews_corrcoef` where it is (imported in
  the function). In `bootstrapping_test`, test `'sklearn.base' in sys.modules and isinstance(classifier,
  sys.modules['sklearn.base'].ClassifierMixin)` (no object can be a `ClassifierMixin` before that module is
  loaded). In `permutation_test`, drop the base class of `classifierWrapper` (it only needs `predict`) or import
  it lazily in a factory. Delete the three unused `import pandas`.
- Class: bit-identical results; behaviour change only if someone relies on `classifierWrapper` being a
  `ClassifierMixin` (its inherited `score`), or on `eval_rules.f1_score` and the other re-exported names.
- Evidence: measured increments (above). Expected effect, computed from them and not measured as a change:
  `eval_rules`, `utils`, `permutation_test`, `bootstrapping_test` drop to what `rules` costs (about a quarter).
  Nothing changes for any process that imports a learner, which is every benchmark process.
- Matters when: scripts that use partitions, rules, persistence or evaluation without a scikit-learn estimator;
  spawned workers that only score rule bases. Not the benchmark: `run_equal_time_unit` builds the learner before
  the clock, and the baselines import scikit-learn anyway.
- Effort / risk: S; `tests/test_optional_pymoo.py` is the model for a test that pins what an import may load.
- Verify: `python -X importtime -c "import ex_fuzzy.utils"` and `sys.modules` before and after.

### EVAL-25: pandas is most of the import of the inference-only modules (cross-reference)
- Where: `ex_fuzzy/fuzzy_sets.py:24` (another auditor's file) pulls pandas into `persistence.py:45`,
  `vis_rules.py:13` and `rules`; `ex_fuzzy/vis_rules.py:10` imports pandas itself (used in three functions and two
  annotations).
- Now: `import ex_fuzzy.persistence` is 1.45 s, of which numpy is about 0.23 s and pandas about 1.2-1.4 s (85%).
- Change: import pandas inside the functions that use it in `fuzzy_sets` and `vis_rules` (string annotations
  for `pd.DataFrame`).
- Class: bit-identical.
- Evidence: measured increments; the split depends on how `fuzzy_sets` uses pandas, which I did not audit:
  unconfirmed that it can be lazy there.
- Matters when: loading a saved model and predicting with `rules.MasterRuleBase` alone, without any estimator.
- Effort / risk: S-M.
- Verify: as EVAL-24, on `import ex_fuzzy.persistence`.

Nothing found:
- The package `__init__` itself: already lazy, 1.7 ms, no dependency loaded; `__dir__` and `__all__` are static.
- The extra `importlib.import_module` hop of `from . import X` inside the package costs nothing measurable (all
  `ex_fuzzy` module bodies together are 0.5% of the import).
- Exact algorithmic, caching, compiled, parallel, numerics-changing: not applicable to this file.

## ex_fuzzy/_version.py (3 lines)
Checked: all six categories; the file is one string assignment (0.3-0.7 ms to import).
Hot paths: none.

Nothing found: audited, nothing found in any category.
