# harness_build

Scope: the equal-time benchmark harness (HARN) and packaging, build and runtime settings (BUILD), in
`~/Documents/GitHub/ex-fuzzy` at commit 27242fd. Only the repository's files were audited; the
running grid's directories (`grid-27242fd`, `equal_time_full`, `equal_time_lite`) were not opened.

## Summary for the catalogue

- **The harness is lean for the Ex-Fuzzy learners.** On current code an FERL unit spends 97% of its wall time in
  charged fits, validation scoring is 1.0% of its charged time, and everything uncharged inside the unit is about 2%
  (measured on credit-g). In the pilot, validation was 0.1-0.5% of the charged time of every Ex-Fuzzy learner.
  Starting the process and loading the data adds about 5 s on an efficiency core (roughly 1 s on a performance
  core) to units that average about 500 s. Apart from HARN-01, no harness change gives an Ex-Fuzzy learner more
  than about 1% more configurations within T.
- **The one harness line that slows an Ex-Fuzzy learner's fits** is `_ferl_build`: it leaves FERL on its Python
  backend although the compiled kernel is built in this checkout (HARN-01).
- **Nothing in a unit is quadratic in the number of configurations.** The quadratic cost is between units: every
  isolated child rescans the grid from its first unit (HARN-07): 1 worker-hour over this grid, hundreds with null
  draws.
- **Threads.** Workers ran single-threaded in the pilot (CPU seconds over wall seconds: median 1.000, maximum 1.014
  over 5,127 entries), so 7 workers do not oversubscribe 8 performance cores. The harness does not enforce this for
  NumPy's BLAS, which is Accelerate here and outside `threadpoolctl`'s reach, and does not record it (HARN-02).
- **A unit that kills its process costs a worker, or loops** (HARN-03): the largest risk to the wall time of a
  4-day grid found here.
- **Build.** pymoo runs its compiled modules. NumPy and SciPy use Accelerate. Numba is not a dependency. The FERL
  kernel cannot reach users through a wheel as the build is written (BUILD-01), and its gain shrinks with the
  number of classes (BUILD-03).

Measurement conditions: every `bgpy` number below was taken on the two efficiency cores, shared with seven other
auditors, so absolute seconds varied by up to 3x between runs. Shares within one run are usable; ratios between
runs are marked provisional. Scripts are in `speedup/profiles/` (names
start with `harn_` or `build_`; each run was `PYTHONDONTWRITEBYTECODE=1 bgpy <script> <arguments>`). Two records
are also used: the lite grid record (`lite_timings.txt`) and the pilot
(`equal_time_pilot`: commit 7661e42, 8 workers, not isolated, 6 tasks).
The pilot's RIPPER rows predate the vectorised `ruleset_probabilities` (commit 688e354) and are not used.

## benchmarks/benchmark_tabarena.py (2151 lines)

Checked: all six categories. Read in full. Measured: the start-up path of `main`, `load_task`, `Preprocessor`,
`prepare_split`, `run_equal_time_unit` with its `fit`, `validate` and `measure` closures, `compute_metrics`,
`class_probabilities`, `labels_and_probabilities`, `attach_interpretability_report`, `_store_rule_form`,
`has_result`, `write_result`.

Hot paths: per configuration, one fit (charged), `validate` = `class_probabilities` + `compute_metrics` on the
validation part (charged), `measure` = `labels_and_probabilities` + `compute_metrics` on the test fold +
`learner.size` (uncharged), one JSON line appended. Per unit: process start and imports, `load_task`,
`prepare_split`, the inner split, at most 2 interpretability reports and 5 stored rule forms, one result file.

What a unit does outside the charged search, and what it costs:

| step | where | cost | evidence |
|---|---|---|---|
| interpreter, NumPy, the harness modules, both registries | lines 98-127, 851, 1168 | 0.24-0.27 s, 5% of the start | measured, `harn_unit_phases.py` |
| compiling the main script (a script has no `.pyc`) | whole file | 0.09 s | measured |
| `environment()`: imports `ex_fuzzy`, 2 `git` calls, 13 package versions | 1806, `benchmark_keel.py:315` | 0.19 s, 4% | measured, `harn_unit_phases.py` |
| `import openml`, which imports scikit-learn, `scipy.stats` and pandas | 233 | 3.8-3.95 s, 78-79% | same, and `-X importtime` |
| `load_task` from the OpenML cache | 212 | 0.33-0.45 s on heloc and the coupon task (7-9%), 1.2 s on Amazon, 1.6 s on kddcup09 | same, `harn_prepare_split.py` |
| split indices, `Preprocessor.fit`, two transforms | 1831 | 0.05 s heloc, 0.17 s coupon, 0.7 s Amazon, 6.9 s kddcup09 | same |
| scanning the grid for the unit to run | 2021-2036 | 0.13 ms per finished unit before it | measured, `harn_grid_scan.py` |
| inner split, building the learner once | 1671, 1731 | under 0.05 s | measured |
| test scoring of every configuration | 1694 (`measure`) | 1.0% of an FERL unit's wall, 4.4% of RIPPER's, 32% of a decision tree's | measured, `harn_unit_shares.py` |
| size of every configuration (`as_rule_classifier(...).complexity()`) | 1700 | 0.3% of an FERL unit's wall | same |
| reports of the chosen and tuned models: `rule_report` on train and test, `rule_evidence` on train and test, agreement checks | 1785-1791 | 0.2% (FERL), 1.7% (RIPPER), 2.7% (tree) on credit-g; on 40,533 rows about 0.2 s per report and 2.0-2.3 s per evidence call | measured; grid record (last line of `lite_timings.txt`) |
| rule forms: save, gzip, reload, two predictions | 1407, 1622 | under 0.1% (FERL), 0.5% (RIPPER) | measured |
| result JSON (`indent=2`) | 1383 | 0.089 s for 0.45 MB, against 0.025 s without indent; outside `total_seconds` | measured |

All seconds are efficiency-core seconds: divide by about 5 for a performance core, provisional. The start of a
unit before its search is 4.9-5.0 s in all.

### HARN-01: the benchmark builds FERL with its Python backend although the compiled kernel is built
- Where: `benchmarks/benchmark_tabarena.py:941-946` `_ferl_build` (`FERL(random_state=seed, **settings)`, so
  `backend='python'`, the default at `ex_fuzzy/ferl.py:502`). The kernel is called at `ex_fuzzy/ferl.py:999-1005`
  from the two CCI scans (`ferl.py:1106`, `ferl.py:1252`).
- Now: every split candidate scored by the CCI builds `base_votes + membership[:, None] * probabilities[None, :]`
  (two n x K temporaries) and takes its argmax. `ex_fuzzy/_ferl_kernels.cpython-312-darwin.so` exists in this
  checkout (built 4 December, newer than the `.pyx`), but nothing in the benchmark asks for it.
- Change: pass `backend='cython'` in `_ferl_build` when `ex_fuzzy._ferl_kernels` imports, and record in the result
  which backend ran. Keep `'python'` when the extension is missing, so that the harness runs anywhere.
- Class: bit-identical. The kernel compares with strict `>`, which keeps NumPy's first-index tie break, and is
  compiled with `-ffp-contract=off`, so the product and the sum are rounded separately, as in NumPy. Checked here:
  identical stored rule forms and identical validation probabilities for configurations 0, 1, 2, 3, 5 on credit-g
  and 0, 4 on heloc.
- Evidence: measured.
  - `build_ferl_backend_share.py heloc` (5,577 x 23, cProfile): in the default configuration (fixed/cci)
    `_candidate_vote_codes` is 25.5% of the fit with the Python backend (0.518 s of 2.03 s, 677 calls) and 11.5%
    with the kernel (0.167 s of 1.45 s): about 17% of that fit goes away (efficiency cores, provisional; cProfile
    overstates Python-level time). On credit-g (533 x 20) the Python share is 11.5%. In a learned/cci
    configuration the share is 1.4%; fixed/gini configurations never call it (0 calls in configurations 2 and 3
    on credit-g).
  - `build_kernel_wrapper.py` (the vote step alone, through FERL's wrapper, against the NumPy path): 4.1x faster
    at 5,577 x 2 classes, 4.6x at 40,533 x 2, 2.8x at 41,628 x 3, 2.0x at 5,577 x 5, 1.0x at 5,577 x 8 and
    20,000 x 8 (efficiency cores, provisional).
  - Whole-fit wall timings (`build_ferl_backend.py credit-g`) were too noisy on the shared cores to give a ratio
    (0.74 to 1.39).
- Matters when: `exfuzzy-ferl`, configurations with `split='fixed/cci'` (one of three equally likely values, and
  the default configuration), on binary and 3-class tasks (36 of the 38), where the budget binds: in the lite
  record FERL finished 7 to 72 configurations on APSFailure, kddcup09, Bioresponse, hiva, SDSS17, Diabetes130US and
  airline. Expect a few percent more configurations there, not more.
- Effort / risk: S. The extension must be built in the environment that runs the grid, and every result must say
  so, or two runs differ in speed without a trace. The benchmark would then report a build that users cannot
  install from PyPI until BUILD-01.
- Verify: fit the 200 configurations of the space on two tasks with both backends and compare
  `save_rule_classifier(as_rule_classifier(model))` and `predict_proba`; time the default configuration on
  APSFailure and SDSS17 on a quiet performance core.

### HARN-02: the one-thread rule is enforced for OpenMP only, by the order of two imports, and not recorded
- Where: `benchmarks/benchmark_tabarena.py:2072-2075` (`threadpool_limits(limits=options.threads)`), `:1903`
  (`--threads`), `:2136` (the child's command, which inherits the environment unchanged), `:1806` `environment`
  and `benchmarks/benchmark_keel.py:331-332` (records `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`).
- Now: three gaps.
  1. NumPy 2.5.5 and SciPy 1.18.1 in the benchmark environment are the macOS 14 arm64 wheels, built on Accelerate
     (`numpy.show_config()`; `otool -L` on NumPy's `_multiarray_umath` and on SciPy's `linalg/_fblas` shows the
     Accelerate framework). `threadpoolctl`
     3.8.0 has controllers for OpenBLAS, BLIS, MKL, FlexiBLAS and OpenMP, none for Accelerate: after
     `import numpy`, `threadpool_info()` is empty. Accelerate's threads are set by `VECLIB_MAXIMUM_THREADS`, which
     the harness neither sets nor records.
  2. `threadpool_limits` only reaches libraries that are loaded when it is entered. Demonstrated: a limit of 2
     entered before scikit-learn was imported left its `libomp` at the environment's value, and the same limit
     entered afterwards set it to 2. In a child, `libomp` is loaded in time only because `import openml`
     (line 233) imports scikit-learn. On the BeyondArena path (`load_beyondarena_task` imports pandas only) no pool
     is loaded yet: in a start without openml the pools at that point were `[]`, and `libomp` appeared with the
     learner's import.
  3. The stated protocol (`run_unit`, line 2083) has no limit at all.
- Change: set the limits in the child's environment, where they bind every library whenever it loads: in
  `run_isolated` pass `env=dict(os.environ, OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t,
  VECLIB_MAXIMUM_THREADS=t)`; without `--isolate`, refuse to run when those variables differ from `--threads`.
  Record `VECLIB_MAXIMUM_THREADS`, NumPy's BLAS name and `threadpool_info()` in `environment()`.
- Class: method change where it changes anything: it changes what a charged second buys, and a BLAS product on
  another number of threads can round differently. No change where runs were single-threaded already, which is
  what the pilot shows.
- Evidence: measured for the gaps (`harn_unit_phases.py heloc exfuzzy-ferl`: pools at the limit
  `[('openmp', 'openmp', 1, 'sklearn/.dylibs/libomp.dylib')]`; `harn_unit_phases_cached.py heloc exfuzzy-ferl`:
  `[]`; the limit-of-2 demonstration was a one-off `bgpy -c` with no numerical work inside). For the effect, the
  pilot record (`harn_pilot_cpu_ratio.py`): CPU seconds over wall seconds per entry of at least 0.5 s, 13
  learners, 6 tasks, no thread variable exported: median 1.000 for every learner; the maximum is 1.000 for ten
  learners and 1.012-1.014 for three (Mine+Search in both modes, RuleFit; about 10 ms on entries of 0.7 s);
  anytime searches 0.997-0.999. The pilot report states the same ("nothing multithreads"). So no speed is lost to
  extra threads on those tasks. Not confirmed on the largest tasks, where Accelerate is likelier to thread a
  product.
- Matters when: Mine+Search, RuleFit and logistic regression on large tasks (see BUILD-02); every learner on
  BeyondArena.
- Effort / risk: S. With 7 workers of one thread each on 8 performance cores, the cores are not oversubscribed;
  the even 1.11-1.19x slowdown that the pilot report measured with 7 isolated workers is shared memory and
  frequency, not threads. This finding protects that state; it speeds nothing up today.
- Verify: `threadpool_info()` and `os.environ` inside a child; CPU over wall stays at 1.00 for every entry of
  `exfuzzy-frc-additive`, `sklearn-logreg` and `imodels-rulefit` on APSFailure and customer_satisfaction_in_airline.

### HARN-03: a unit that ends its process without a result costs a worker, or is rerun without end
- Where: `benchmarks/benchmark_tabarena.py:2139-2147` `run_isolated` (exit codes), `:1365-1376` `claim_unit` (a
  claim whose process is dead is taken over), `:1736-1737` (the anytime search's cutoff), `:2090`
  (`except Exception`), `:1387` (`json.dumps(record, indent=2)` with no `default`).
- Now: three ways to lose time.
  1. A child that is killed or crashes (out of memory, a fault in a native library) exits with a code other than
     0, 1 or 3. Its worker stops for good: one core idles for the rest of the grid, and the load under which T was
     set drops from 7 to 6. The claim stays, so another worker's next child takes it over and runs the unit again.
     If the crash repeats, that worker stops too: a unit that always crashes stops all seven in turn, each after
     running it for up to the hard cap.
  2. Exit code 1 is read as "the unit wrote a failed result". Python also exits with 1 on any exception that
     escapes `main`, which writes nothing: `FitCut` from the anytime cutoff at line 1736 (a `BaseException`, so
     line 2090 does not catch it), or an error in `write_result` (a value JSON cannot encode). The worker then
     starts its next child, which finds the unit without a result, takes over its own dead claim, and runs it
     again, each time for the unit's whole duration.
  3. Two workers can take over the same dead claim and both run the unit. Both read the dead holder (line 1366).
     The first renames the claim away, deletes it and creates its own (lines 1372-1376). If the second reaches its
     own rename only then, it renames the first worker's live claim away, deletes it and creates its own too: the
     rename at line 1372 does not check whose claim it moves. The window is microseconds, but workers restarted
     together after an interrupted grid scan the same units in the same order and meet the same dead claims at the
     same moment.
- Change: let the parent know which unit its child ran (the child writes it to a file the parent names). After the
  child exits, if that unit has no result, the parent writes one as failed, with the exit code and the entries left
  in its `.trajectory.jsonl` (as line 2094 does for a Python exception), removes the claim and goes on. Allow one
  retry by counting attempts in the claim file. Stop the worker only after several such exits in a row. Catch
  `et.FitCut` around line 1737 and record the unit as failed; give `write_result` `default=str`, as `keep` has.
  For the takeover: take an exclusive lock first (`os.open` of `<claim>.takeover` with `O_EXCL`), read the holder
  again under it, and put the new claim in place with `os.replace`; a worker that does not get the lock leaves the
  unit alone.
- Class: bit-identical for every unit that finishes. A unit that crashes is recorded as failed instead of being
  rerun; a unit run twice by the takeover race gives the same models twice, with two sets of timings.
- Evidence: code reading only. No occurrence is known: the pilot and the lite grid completed.
- Matters when: long grids (the full grid is 7,722 units over about 4 days); the largest tasks, where 7 units of
  the same task run at once.
- Effort / risk: S.
- Verify: a test with a `call` that returns -9 for one unit, and one that returns 1 without a result: the worker
  goes on, the unit has a failed result, no claim is left.

### HARN-04: validation scoring computes four metrics through scikit-learn on the clock
- Where: `benchmarks/benchmark_tabarena.py:1686-1692` `validate`, `:1212-1244` `compute_metrics`.
- Now: each configuration's charged validation is one `predict_proba` on the validation part plus
  `accuracy_score`, a recall per class, `log_loss` and `roc_auc_score`, of which one is the selection metric. The
  scikit-learn calls cost 11-17 ms at 133 rows and 46-83 ms at 20,000 rows. At small sizes nearly all of it is
  input checking (33 `check_array` calls and 10 `type_of_target` calls per `compute_metrics`); `log_loss` and
  `roc_auc_score` are 75-90% of it.
- Change: charge the selection metric only: compute `log_loss` or `roc_auc` in `validate` and the other validation
  scores in `measure`. Not recommended instead: computing the metrics directly in NumPy. Accuracy would be
  bit-identical (a mean of 0/1 values), but a rank-based AUC and a hand-written log-loss are rounding-only and
  could flip a tie in `selection_error`.
- Class: method change. It changes what is charged; models, scores and selections stay the same unless a search
  stops at a different configuration.
- Evidence: measured. `harn_unit_shares.py credit-g sklearn-tree 600 26 200`: validation is 69% of the charged
  time and `compute_metrics` 59% of the unit's wall (401 calls). `... credit-g exfuzzy-ferl 20 26 40`: validation
  is 1.0% of charged. `... credit-g wittgenstein-ripper 15 8 12`: 5.2%. Pilot record
  (`harn_pilot_overhead.py`): 0.1% (FERL), 0.5% (DeepFERL), 0.1-0.2% (Mine+Search), under 0.1% (genetic).
  `harn_compute_metrics.py` gives the per-call costs. Tried and rejected:
  `sklearn.config_context(assume_finite=True, skip_parameter_validation=True)` changes nothing measurable (ratio
  0.80-1.29 across sizes, noise), with identical results.
- Matters when: learners whose fit takes milliseconds. They stop at 200 configurations long before T (the decision
  tree and HSTree on 38 of 38 tasks in the lite record), so no result changes; what changes is their recorded
  `charged_seconds` and their units' wall time, by seconds. When the budget binds, a configuration averages at
  least 3 s and this scoring is under 1%. For the Ex-Fuzzy learners there is nothing to gain.
- Effort / risk: S; it is a protocol change for the user to decide, and it makes the `finished` times of fast
  learners incomparable with the runs already made.
- Verify: same `selection_error`, `validation` and selections for every entry of a rerun unit; compare
  `charged_seconds`.

### HARN-05: a prepared-split cache across the 13 learners of a split would save little
- Where: `benchmarks/benchmark_tabarena.py:2039-2043` (the in-process reuse that `--isolate` defeats), `:212`
  `load_task`, `:1831` `prepare_split`.
- Now: each of the 13 isolated children of a split imports openml, loads the task and prepares the split.
- Change: none recommended. A cache of the prepared arrays (an `.npz` per task and split, written by the first
  child) removes `load_task` and `prepare_split` only: about 10% of the start on heloc, 2.0 s on Amazon, 8.5 s on
  kddcup09 (efficiency-core seconds). It does not remove the imports: `-X importtime` attributes 59% of
  `import openml` to `sklearn.metrics` (with `scipy.stats`), 19% to pandas and 8% to `minio`, and `ex_fuzzy.ferl`
  imports the first two itself. Measured counterfactual on heloc under the same load: 14.0 and 16.1 s from a
  cached split against 12.5 and 14.8 s today, that is, no gain within the noise.
- Class: bit-identical if done (the same arrays), with one trap: without `import openml` the thread limit no longer
  reaches `libomp` (HARN-02, gap 2).
- Evidence: measured (`harn_unit_phases.py <task> <learner>`, `bgpy -X importtime -c "import openml"`,
  `harn_unit_phases_cached.py heloc exfuzzy-ferl`, `harn_prepare_split.py <task>`).
- Matters when: never for results (off the clock). For the grid's wall time: about 1 s per unit on a performance
  core against a mean unit of about 500 s (pilot `grid_cost.txt`: 6,794 s per split for 13 learners, which
  overstates RIPPER and the genetic learner), that is, 0.2%.
- Effort / risk: M for the cache (staleness, concurrent writers, the thread trap). HARN-06 takes the exact part of
  the saving in a few lines.
- Verify: not applicable.

### HARN-06: `prepare_split` encodes the training fold twice and finds constant columns by sorting each column
- Where: `benchmarks/benchmark_tabarena.py:431-432` `Preprocessor.fit` (`self._encode(frame)`, then
  `np.unique(matrix[:, index]).size > 1` per column), `:1836-1837` `prepare_split` (`Preprocessor().fit(...)`
  followed by `preprocessor.transform(data.X.iloc[train])`), `:456` (one Python dictionary lookup per row and
  categorical column).
- Now: the training fold is encoded in `fit` and again in `transform`: O(n d) twice, with a Python loop over the
  rows of every categorical column. The constant-column test sorts every output column: O(d n log n).
- Change: keep the matrix that `fit` encodes and return it from a `fit_transform` used by `prepare_split`; replace
  the test by `matrix.min(axis=0) != matrix.max(axis=0)`; encode categorical columns without a Python loop over
  rows. `pandas.Categorical(column, categories=levels).codes` (missing and unseen become -1, mapped to the extra
  code) gives the same codes, but pandas 3.1 warns that it will raise for unseen values in a later version; a
  table from the column's own category codes to the fitted codes avoids that (not tried).
- Class: bit-identical. The matrix is the same computation done once. The encoded matrix has no NaN (missing
  numerics take the median, categories take codes), so min != max is exactly "more than one distinct value"
  (checked: same mask on Amazon and kddcup09). The categorical codes are small integers stored as floats (checked
  with `pandas.Categorical`: 390 column encodings equal on the train and test folds of Amazon, the coupon task,
  anneal, MIC and kddcup09, 18,973 rows on the extra code among them).
- Evidence: measured, `harn_prepare_split.py kddcup09_appetency` (33,333 x 212, 381 features out): `load_task`
  1.6 s, `fit` 2.6 s, `transform(train)` 2.0 s, `transform(test)` 2.2 s of 8.5 s; the second encoding of the
  training fold is 1.34 s (16%) and the `np.unique` test 1.0-1.5 s against 0.05 s for min and max. On Amazon
  (21,846 x 9, all categorical) the second encoding is 9% of 2.0 s. `harn_categorical_codes.py <tasks>`: the
  row loop takes 1.68 s on kddcup09's categorical columns against 0.48 s for `pandas.Categorical`.
- Matters when: wide tasks (kddcup09, APSFailure, Bioresponse, hiva); off the clock, every unit.
- Effort / risk: S; the unseen-level and missing codes must stay the same.
- Verify: `np.array_equal` of `X_train`, `X_test`, `feature_names` and `summary()` on the first split of all 38
  tasks.

### HARN-07: every isolated child rescans the grid from its first unit
- Where: `benchmarks/benchmark_tabarena.py:2021-2036` (the loop over `units` with `has_result` and `claim_unit`),
  reached once per unit through `:2136-2140` `run_isolated`.
- Now: a child enumerates all units and calls `has_result` (one `Path`, one `stat`) on every unit before the first
  one it can claim: O(N) per unit, O(N squared) per grid.
- Change: let the parent remember where its last child found a unit and pass it on (`--start-at k`); units before
  `k` are finished or claimed. When a scan from `k` finds nothing, scan once from 0 to pick up claims left by dead
  workers. The same parent-child channel serves HARN-03.
- Class: bit-identical (the same units, in the same order within a worker).
- Evidence: measured, `harn_grid_scan.py` (7,722 empty result files): 127 microseconds per finished unit, 0.98 s
  for the last child, 1.0 worker-hour over this grid at efficiency-core speed (about a fifth of that on a
  performance core). With 19 null draws per unit (154,440 units) the same arithmetic gives 407 worker-hours.
- Matters when: grids with null draws, BeyondArena `full`. For the 7,722-unit grid it is negligible.
- Effort / risk: S.
- Verify: `--list-units` order unchanged; a two-worker test still runs every unit once.

### HARN-08: the first configuration is charged for one-off imports and warm-up
- Where: `benchmarks/benchmark_tabarena.py:1729-1731` (the build "before any clock starts" imports the
  estimator's module only), `:1678-1684` `fit`, `:1686` `validate`.
- Now: what a library imports or initialises inside `fit` is charged to configuration 0, or to the anytime search.
  In a process in the state line 1731 leaves it: the genetic learner imports about 115 modules inside its first fit
  (pymoo, moocore, alive_progress, `ex_fuzzy._array_fitness`, `ex_fuzzy.utils`), 0.75 s of import time;
  Mine+Search's first fit is 0.21 s slower than its second (1.50 against 1.29 s; imports are 0.005 s of that, the
  rest is first-call work); FERL and DeepFERL import nothing and their first fit is within 0.01 s of the second.
  The first validation scoring costs 0.02-0.05 s more than the second for FERL, DeepFERL and Mine+Search. On
  BeyondArena the first `compute_metrics` would also import scikit-learn on the clock (HARN-02, gap 2).
- Change: before the clock, fit the learner's default configuration on a few dozen rows and score it once,
  discarding both, for every learner alike.
- Class: method change (it moves one-off work off the clock). Models are unchanged except where a time limit ends a
  search a fraction of a second later.
- Evidence: measured, `harn_first_fit_imports.py <learner>` and `bgpy -X importtime
  profiles/harn_first_fit_importtime.py <learner>` (efficiency cores, provisional).
- Matters when: tiny tasks, where a default fit takes 0.0-0.3 s and the default configuration's time is itself
  reported; otherwise under 0.1% of T.
- Effort / risk: S; a protocol change, for the user to decide.
- Verify: `sys.modules` unchanged across the first charged fit; the default configuration's `fit_seconds` before
  and after.

### HARN-09: small uncharged repeats inside a unit
- Where: `benchmarks/benchmark_tabarena.py:1700` `learner.size`, and `:1493`, `:1629` (`as_rule_classifier` of the
  same model again for the report and for the stored rule form); `:1387` (`json.dumps(record, indent=2)`);
  `:1203-1209` `labels_and_probabilities`.
- Now: on an FERL unit, sizing is 10 ms per configuration and `as_rule_classifier` ran 34 times for 26
  configurations. The result is encoded by the pure-Python encoder because of `indent`: 0.089 s against 0.025 s
  for a 0.45 MB record. Test scoring is 11.9 ms per configuration, a `predict` pass and a `predict_proba` pass.
- Change: keep the rule classifier that `learner.size` builds for the models that stay selectable (`models` in
  `random_search`) and reuse it for the report and the rule form; write the result without `indent`. Leave the two
  prediction passes: an Ex-Fuzzy `predict` can abstain (-1), which an argmax of `predict_proba` cannot.
- Class: bit-identical (same objects, same numbers; the JSON differs in whitespace only).
- Evidence: measured, `harn_unit_shares.py credit-g exfuzzy-ferl 20 26 40`: test scoring and sizing together are
  1.3% of the unit's wall; what this change removes is a fraction of that.
- Matters when: fast learners' units, where such work is most of the wall time; never for results.
- Effort / risk: S.
- Verify: identical result files apart from whitespace and timings.

### HARN-10: a process that has already run fits may run the next more slowly (unconfirmed inside a unit)
- Where: `benchmarks/benchmark_tabarena.py:1757` (up to 200 fits of one unit in one process), `:1748` (26 tuning
  fits after the genetic learner's 600 s search, same process).
- Now: the pilot report measured the genetic learner on heloc 1.13-1.16x slower after a 2-minute Bioresponse search
  in the same process, did not find the cause (not leftover objects, not allocation churn), and `--isolate`
  removed it between units. Inside a unit the same process still runs every configuration, so later ones may be
  slower than a fresh process would run them. Not measured here: the effect is smaller than the noise of the shared
  efficiency cores.
- Change: first measure. At the end of a unit, off the clock, fit configuration 0 again and store its seconds next
  to entry 0's. Only if they differ: find the cause in the library, since a process per configuration would change
  the protocol.
- Class: bit-identical for what is proposed, a measurement off the clock that leaves every result untouched.
  (Acting on its outcome with a process per configuration would be a method change.)
- Evidence: pilot record only (`pilot_report.md`, "The worker's history"); unconfirmed for configurations within
  a unit.
- Matters when: long units on large tasks, every learner.
- Effort / risk: S for the measurement (one extra fit per unit, capped at the configuration's first time).
- Verify: ratio of the repeated fit to entry 0 over one lite grid, on a quiet machine.

Nothing found:
- Categories 1 and 2 inside the charged path: `fit` builds the estimator (`learner.build`, 0.0% of an FERL unit) and
  seeds NumPy. There are no copies of `X_fit` per configuration, no conversions and no model copies; the models
  kept are references.
- Quadratic in configurations: none. `random_search` does O(1) per entry; the read-back (`best_within` at 5
  budgets and at T, `best_of_first`, three status counts) is a fixed number of linear passes over a few hundred
  entries; `_thinned` caps the genetic search log at 5,000 values.
- Category 3 (compiled): the harness has no loop worth compiling. `ruleset_probabilities` (line 617) already
  vectorises RIPPER's probabilities: validation is 5.2% of RIPPER's charged time now.
- Category 4 (parallel) and `--claim`: units are one process each. A claim is one exclusive `open` per unit, no
  lock is held, so there is no contention, no idle time before the grid's last units, and no duplicate work while
  every claim belongs to a live worker (for dead workers' claims see HARN-03). Unit order (task, split, learner) puts the 13 learners of one
  split on the 7 workers together, so the units of the largest tasks share memory bandwidth; whether a mixed order
  would even that out was not measured, and it would change the conditions T was set under.
- Garbage collection: not controlled by the harness, and small. Measured with `gc.callbacks` in
  `harn_unit_shares.py`: 2.0% of the wall of a short FERL unit (14 configurations, 24 s), nearly all of it one
  full collection of 0.45 s, and 0.1% of a Mine+Search unit that had no full collection. A unit process tracks
  137,106 objects when its search starts and a full collection of them takes 70 ms on an efficiency core (the pilot
  report measured 17 ms on a performance core with 141,005). Full collections are rare, so over a 600 s unit this is
  well under 0.1%. Whether a collection fell inside a charged fit was not separated. `gc.freeze()` before the
  search would make those objects free to skip (0 ms after freezing, measured) and change no result; it is not
  worth a change to what is charged.
- Memory: an anytime unit keeps every incumbent's model until it ends (173 on SDSS17 in the lite record) and a
  random search keeps each running-best model. Linear, not measured; it belongs with the genetic learner's audit.
- Category 5: no harness change of this kind is proposed.
- Category 6: the heavy imports are already inside functions (pandas, scikit-learn, openml, the learners). The
  module's own import is 0.11-0.12 s; the standard library is frozen in this Python (`os` loads from
  `FrozenImporter`), so `-X frozen_modules` has nothing to add; `PYTHONDONTWRITEBYTECODE` is not set by the
  harness and the `.pyc` files exist. The main script is compiled in every child (0.09 s on an efficiency core,
  under 3 minutes over the grid): not worth a launcher module.

## benchmarks/equal_time.py (563 lines)

Checked: all six categories. Read in full (search spaces, `inner_split`, `time_intervals`, `_grouped_holdout`,
`Cutoff`, `time_limit`, `stop_reason`, `_attempt`, `random_search`, `anytime_entries`, the read-back functions).

Hot paths: per configuration `_attempt` (clock readings around the fit and the validation, one interval timer); per
incumbent of an anytime search one validation and one `measure`.

### HARN-11: the time a unit spends past T is the protocol's, and it is where the grid's extra wall time is
- Where: `benchmarks/equal_time.py:353-362` `stop_reason` (a search goes on past T until `min_configs` are done or
  the hard cap), `:467-485` (the refit under its own limit), `benchmarks/benchmark_tabarena.py:1747-1750` (the
  genetic learner's tuning phase: 26 configurations after its 600 s search).
- Now: a slow learner on a large task runs to the hard cap of 4 T (in the lite record: FERL once, RuleFit 4 times,
  EBM 4 times), and every genetic unit adds its tuning phase. Pilot cost table at T = 600 s, mean wall per unit:
  genetic 1,237 s (measured at about half speed, per the pilot report), EBM 1,042 s, FERL 786 s, against 8 s for
  the decision tree.
- Change: none proposed. Lowering the hard cap or `min_configs`, or dropping the tuning phase, shortens the grid
  and removes the TabArena column for those units.
- Class: method change.
- Evidence: grid record (`lite_timings.txt`, column `stops`) and the pilot's `grid_cost.txt`.
- Matters when: the grid's wall time only.
- Effort / risk: S to change, but it is the user's protocol decision.
- Verify: not applicable.

Nothing found:
- Categories 1 and 2: `configuration` draws a configuration in microseconds (0.02 s for 27 calls in an FERL unit);
  `inner_split` is one pass per class; nothing is recomputed between configurations.
- Charged but not fitting: `_attempt` charges `call()` and `validate` only; the timer set-up is two system calls.
  `anytime_entries` charges every incumbent's finalization and validation by design (documented as conservative):
  in the lite record the finalization of all checkpoints is at most 19.2 s of 600 (airline) and under 5 s on 35 of
  38 tasks; in the pilot the validation of all the genetic learner's entries, incumbents and tuning fits, was 1.8 s over 6 units.
- Quadratic: none; `_usable` and `_first_best` are linear and called a fixed number of times.
- Categories 3 to 6: nothing applies (the module imports NumPy and the standard library only; scikit-learn is
  imported inside `_grouped_holdout`).

## benchmarks/tabarena_tasks.py (127 lines)

Checked: all six categories; read in full. Hot paths: none (a static table of 38 tasks and two lookups).

Nothing found: audited, nothing found. Importing it, `beyondarena_tasks` (which parses a 98-row CSV) and both
registries is part of the 0.11-0.12 s of `import benchmark_tabarena`.

## setup.py (30 lines)

Checked: categories 3 (compiled), 5 (numerics, through the floating-point flags) and 6, and the build
configuration. Read in full, with `ex_fuzzy/_ferl_backend.py`, `tests/test_ferl_backend.py` and
`.github/workflows/`.

Hot paths: none at run time (it runs at installation).

What the build is today: the extension is compiled only when `EX_FUZZY_BUILD_FERL=1` (`setup.py:13`), with
`-O3 -ffp-contract=off` (`/O2 /fp:strict` on Windows) and `language_level=3`. There is no `-march=native` and no
fast-math.

### BUILD-01: the FERL kernel cannot reach a user through a wheel, and an isolated build with the switch on fails
- Where: `setup.py:13-28`, `pyproject.toml:1-3` (`requires = ["setuptools>=77", "wheel"]`),
  `pyproject.toml:81-82` (the `.pyx` is shipped as package data), `ex_fuzzy/_ferl_backend.py:5-16`,
  `ex_fuzzy/ferl.py:502` (`backend='python'`), `.github/workflows/tests.yml:29` (`pip install -e .`, switch off).
- Now: `setup.py` imports Cython and NumPy when the switch is on, but the build requirements name neither, so
  `EX_FUZZY_BUILD_FERL=1 pip install .` fails in pip's isolated build environment; the documented route is an
  editable install with `--no-build-isolation`. Without the switch `ext_modules` is empty, so every wheel built is
  pure Python and carries the `.pyx` source only. A user gets the kernel only by building from a checkout and then
  asking for `backend='cython'`. CI never builds it, so the parity tests (`require_native`, an `importorskip`)
  are skipped there; no workflow builds wheels.
- Change: (1) add `Cython>=3` and `numpy>=2` to `build-system.requires`; (2) build the extension by default and
  mark it `Extension(..., optional=True)`, so that an installation without a compiler still succeeds; (3) build
  wheels per platform in a release workflow (cibuildwheel) and run the parity tests on each; (4) make the default
  `backend='auto'`: the kernel when it imports and the task has few classes (BUILD-03), Python otherwise; (5) to
  simplify (1) and (3), return the result through a typed memoryview instead of `cnp.ndarray[cnp.intp_t]`
  (`_ferl_kernels.pyx:31`), which removes the NumPy headers from the build and allows one limited-API wheel per
  platform.
- Class: bit-identical models (HARN-01), on platforms where the compiler honours `-ffp-contract=off` or
  `/fp:strict`.
- Evidence: code reading only for the packaging; the gain is measured in HARN-01 and BUILD-03.
- Matters when: every FERL user who installs from PyPI; the benchmark only through HARN-01.
- Effort / risk: M. What makes it awkward: wheels for each platform (and Python version, without the limited API)
  instead of one pure wheel; a build matrix to keep green; the bit-identity guarantee then depends on each
  platform's compiler flags, so the identity test has to pass on every wheel; source and conda installs without a
  compiler must keep working.
- Verify: `pip install .` in a clean environment with and without a compiler; `tests/test_ferl_backend.py` on
  each wheel, its `test_backends_preserve_tree_and_evidence` included.

Nothing found:
- Compiler flags: correct as they are. Contraction off is what keeps the kernel bit-identical to NumPy, fast-math
  would break the NaN handling, and `-march=native` would make a wheel unusable elsewhere while giving nothing on
  arm64, where NEON is the baseline.
- Categories 1, 2 and 4: nothing applies to a build script.

## pyproject.toml (85 lines)

Checked: category 6 and the dependency declarations (versions, optional dependencies, build requirements, package
data); read in full. The build requirements are in BUILD-01.

Hot paths: none.

What it declares: `numpy`, `pandas`, `scikit-learn` and `matplotlib` unpinned, `pymoo>=0.6.2`, Python 3.10 or
later; optional `torch` and `evox`. In the environment that runs the benchmark: Python 3.12.16 (conda-forge),
NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2, pymoo 0.6.2, Cython 3.3.2, threadpoolctl 3.8.0;
no Numba.

### BUILD-02: NumPy and SciPy run on Accelerate here, so BLAS products round by machine and escape the thread limit
- Where: `pyproject.toml:33-39` (NumPy unpinned, so the BLAS is whatever the installed wheel brings: here
  `numpy/_core/_multiarray_umath` and `scipy/linalg/_fblas` link the Accelerate framework, wheel tag
  `macosx_14_0_arm64`). The products are in the library: `ex_fuzzy/_fuzzy_association.py:158, 269, 316-317`
  (Mine+Search), `ex_fuzzy/rule_mixture.py:222-229`, `ex_fuzzy/_evidence.py:165`,
  `ex_fuzzy/rule_protocol.py:374, 435, 744` (reports and evidence),
  `ex_fuzzy/evolutionary_fit_regression.py:354, 490, 804`.
- Now: on Apple silicon these `@` products go to Accelerate, which is fast and needs no change for speed. Two
  consequences. (1) Its threads are outside `threadpoolctl` (HARN-02). The only pilot entries with CPU over wall
  above 1.000 belong to learners with such products (Mine+Search 1.013-1.014, RuleFit 1.012), but that is about
  10 ms on entries of 0.7 s: a link to BLAS threads is not established. (2) A BLAS product does not add in
  NumPy's order, and Accelerate, the OpenBLAS of the Linux wheels (what BURRITA would have; not checked) and
  different thread counts each round in their own way: a Mine+Search fit that turns on a near-tie can differ
  between the two machines with the same seed. No `@` product appears in `_fitness.py`, `_array_fitness.py`,
  `evolutionary_fit.py`, `ferl.py` or `ferl_deep.py`: the genetic classifier and FERL are not affected.
- Change: none for speed. Record the BLAS name and `VECLIB_MAXIMUM_THREADS` in every result (HARN-02), and fix the
  thread count. Whether a product that feeds a selection should become an ordered sum is for the audit of
  `_fuzzy_association.py`.
- Class: rounding-only (between machines and thread counts; nothing changes on one machine with one setting).
- Evidence: measured for the configuration (`numpy.show_config()`: blas and lapack `accelerate`; `otool -L` on
  both libraries) and the pilot ratios (`harn_pilot_cpu_ratio.py`); code reading for the products. Not measured: a
  difference between machines.
- Matters when: comparing Mine+Search results or timings between CACAHUETE and BURRITA, or between runs with
  different thread settings.
- Effort / risk: S.
- Verify: fit Mine+Search with one seed on both machines and compare rule forms.

Nothing found:
- pymoo: its compiled modules are in use. `from pymoo.functions import is_compiled; is_compiled()` returns `True`
  (7 extension modules under `pymoo/functions/compiled/`). The brief's import path, `pymoo.util.function_loader`,
  does not exist in pymoo 0.6.2. pymoo is not running its pure-Python fallbacks here. `environment()` does not
  record this; a source install of pymoo without a compiler would fall back with only a printed warning.
- Numba: not a dependency in `pyproject.toml`, not installed in the benchmark environment, imported nowhere in
  `ex_fuzzy/`; only `benchmarks/prototype_firing_backends.py` and `prototype_exact_compiled_reductions.py` use it,
  guarded by `find_spec`. D01-D03 of `SPEED_UP_REVIEW.md` stand: the exact Numba prototype was measured and not
  adopted, because production use needs parity across versions and platforms, CI for an optional compiled
  dependency and a start-up strategy. The harness adds one reason: under `--isolate` every unit is a fresh
  process, so a JIT would compile (or load its cache) 7,722 times, inside the first charged fit unless warmed up
  (HARN-08). An ahead-of-time kernel, as the FERL one, does not have that cost.
- Python-level settings: Python 3.12.16 with frozen standard-library modules; `.pyc` files present; nothing set
  that slows start-up. Interpreter start is 0.2 s and `import numpy` 0.35 s on an efficiency core.
- Dependencies: nothing pinned holds back a faster version. `requires-python >= 3.10` admits 3.10, which lacks the
  3.11 interpreter speedups; the benchmark runs 3.12.
- Categories 1 to 5: nothing else applies to a metadata file.

## ex_fuzzy/_ferl_kernels.pyx (46 lines, audited for how it is built and called)

Checked: category 3 and the compiler directives; read in full, with its two call sites in `ex_fuzzy/ferl.py`
(lines 1106 and 1252) and its wrapper (`ferl.py:997-1007`). The algorithm inside FERL's scans belongs to the FERL
audit.

Hot paths: `added_vote_argmax` runs once per split candidate scored by the CCI: a loop over n samples and K
classes, without the GIL.

### BUILD-03: the kernel's gain shrinks with the number of classes, and its wrapper is half the call on small folds
- Where: `ex_fuzzy/_ferl_kernels.pyx:34-45` (the loop, with two `isnan` tests per class and sample),
  `ex_fuzzy/ferl.py:999-1005` `_candidate_vote_codes` (`self._load_native_kernels()` and three
  `np.ascontiguousarray` calls per candidate), `ex_fuzzy/_ferl_backend.py:8` (`import_module` per call).
- Now: the vote step through the wrapper, against the NumPy path, is 2.9x faster at 533 x 2 classes, 4.1x at
  5,577 x 2, 4.6x at 40,533 x 2, 2.5-2.8x at 3 classes, 2.0-2.6x at 5, 1.6x at 905 x 8 and 1.0x at 5,577 x 8 and
  20,000 x 8. At 533 x 2 the kernel alone takes 8.3 microseconds and the wrapper adds 8.7 (51% of the call); from
  5,577 rows on the wrapper is under 20% (0-18% across the sizes tried, noise included).
- Change: resolve the kernel once per fit (line 648 already loads it) and keep the function for the duration of
  the fit; skip `ascontiguousarray` when the arrays are already contiguous float64. For many classes, the branchy
  inner loop is the limit: this belongs to the FERL kernel's own audit.
- Class: bit-identical.
- Evidence: measured, `build_kernel_wrapper.py` and `build_kernel_wrapper.py 479x5 905x8 5577x3 5577x5 5577x8
  20000x8` (identical codes in every case; efficiency cores, ratios provisional, one run gave 0.88x at 5,577 x 8).
- Matters when: FERL with `backend='cython'`; small folds for the wrapper, tasks with many classes (MIC, 8;
  anneal, 5) for the loop.
- Effort / risk: S; the estimator must stay picklable (do not keep the module on the instance after `fit`).
- Verify: same trees; time `_candidate_vote_codes` alone.

Nothing found:
- Directives: `boundscheck(False)` and `wraparound(False)` are set on the one function, the loop is in a `nogil`
  block, and the inputs are C-contiguous typed memoryviews. There is no division, so `cdivision` does not apply.
- Category 4: the loop holds no GIL, so candidates could be scored on threads, but each call is 8 to 1,100
  microseconds: thread start would cost more than the call. Not proposed.
- Categories 1, 2, 5 and 6: nothing found at the level of the build (importing the extension is not measurable
  next to FERL's own imports).

## docs/source/user-guide/training-performance.rst (339 lines)

Checked: read in full, as the statement of what users are told about speed today.

Hot paths: none (documentation).

### BUILD-04: the performance page covers the genetic classifier only
- Where: `docs/source/user-guide/training-performance.rst:1-14` (scope), `:250-273` ("When training is slower than
  expected").
- Now: the page explains the genetic classifier's exact fast paths, what enables each, `batch_size`, the dispatch
  profile, the EvoX device route and the switch that forces the reference path. It says nothing about FERL,
  DeepFERL or Mine+Search, about the compiled FERL backend (described in `ferl.rst:43-74` only), about BLAS and
  OpenMP thread settings, or about which BLAS is in use. A user who reads it to speed up FERL finds no lever.
- Change: add a short section: `FERL(backend='cython')` and how to get it (after BUILD-01, that it is on by
  default), with its measured range by number of classes (BUILD-03); the thread variables to set when running
  several fits at once, `VECLIB_MAXIMUM_THREADS` on macOS included.
- Class: bit-identical (documentation; the backend it points to gives identical trees).
- Evidence: code reading only.
- Matters when: FERL users; anyone running Ex-Fuzzy fits in parallel processes.
- Effort / risk: S.
- Verify: the documentation build.

Nothing found: nothing in the page is wrong for speed as far as this audit checked; its statements about the
genetic classifier were not re-measured (they belong to that learner's audit).
