# KEEL benchmark protocol

Results: [keel.md](keel.md) and the README figure (`keel.svg`).

## Method configuration

| Method | Configuration |
| --- | --- |
| Genetic Search Rules | `BaseFuzzyRulesClassifier(fuzzy_type=t1, nRules=30, nAnts=4)`, fitted with `n_gen=100, pop_size=100, patience=25, min_delta=1e-4` |
| Mine+Search, additive | `FuzzyRulesClassifier(rule_mode="additive")` with its defaults: `feature_selection="per_class"`, `max_features=8`, `n_linguistic_variables="auto"`, `nAnts=3`, `nRules=None` |
| Mine+Search, sufficient | The same, with `rule_mode="sufficient"` |
| FERL compact | `FERL(partition="quantile", max_rules=20, max_depth=5, min_improvement=0.01)`, fitted with `patience=3` |
| FERL medium | `FERL(split_mode="learned", learned_width="bootstrap", max_rules=150, max_depth=12, min_improvement=0.0)`, fitted with `patience=16` |
| FERL deep | `DeepFERL()` with library defaults: weighted-Gini learned splits, depth 12, `min_leaf_w=2.0`, 25 bootstrap replicates, bounded support |
| Logistic regression | `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))` |
| Decision tree | `DecisionTreeClassifier()` with library defaults |
| Random forest | `RandomForestClassifier(n_jobs=1)` with library defaults |
| Gradient boosting | `HistGradientBoostingClassifier()` with library defaults, except `early_stopping=False` in a fold where a class has a single training member (only `nursery`), where the default stratified validation split cannot be drawn |

- **Genetic Search Rules.** Only the search budget departs from the defaults, and it is the same for every
  dataset. The shipped defaults (70 generations, population 30, patience 10) stop too early: on `vehicle`
  they reached 0.42 accuracy where the budget above reached 0.62. The structural budget (30 rules, 4
  antecedent slots, Type-1 sets, three terms per variable) is the library default.
- **Mine+Search was configured on 20 of these datasets**: abalone, appendicitis, automobile, bands, breast,
  car, cleveland, crx, heart, marketing, optdigits, page-blocks, phoneme, pima, sonar, splice, vowel, wdbc,
  winequality-red and yeast, a seeded draw of 30% of each class-count and feature-count group. Only the
  other 47 are independent test data for it; its results on those 20 are optimistic.
- **FERL presets** are the compact, medium and deep operating points of the `fuzzy_greedy_tree` paper.
  Compact and medium mirror that repository's `fgrt-base` and `fgrt-performance` configurations, with the
  pipeline's defaults (20 rules, depth 5, minimum improvement 0.01, patience 3) written out, since
  Ex-Fuzzy's own `FERL` defaults to 15 rules. Deep is `DeepFERL`, the paper's standalone learned tree.
- **Logistic regression** is standardized because its solver struggles with the wide feature ranges of
  some datasets. The `fuzzy_greedy_tree` benchmark ran it on raw features.

## Protocol

- **Data.** Every dataset of the local KEEL collection, read by `benchmarks/keel_datasets.py`. Nominal
  attributes become the integer codes of their declared order; rows with KEEL's `?` marker are dropped and
  counted. No other encoding or feature selection, so every method sees the same columns.
- **Splits.** 5-fold `StratifiedKFold(shuffle=True, random_state=0)`, the same folds for every method; the
  estimator of fold `i` is seeded with `i`. One seed and one fold assignment: the bands in the figure span
  datasets, not repeated runs.
- **Numbers.** Test accuracy, balanced accuracy and macro F1 per fold, averaged over folds, then averaged
  (accuracy) or taken as the median (rules, time) over datasets. An Ex-Fuzzy abstention (`-1`, no rule
  fires) counts as an error.
- **Size.** Rules are the surviving rules of Ex-Fuzzy learners and the leaves of trees and FERL, summed over
  every tree of an ensemble; conditions are the antecedents over those rules (summed leaf depths for
  `DeepFERL`). Logistic regression records its parameter count and has no rule entry.
- **Time.** Seconds inside `fit` for one fold on shared cluster nodes (five Xeon models, one thread per
  task): an order-of-magnitude comparison only.
- **Coverage.** Only datasets with a result for every method are compared. `census` (142,521 rows) is
  excluded: the genetic learner had not finished one fold after an hour. All 670 other pairs completed.

## Caveats

- A fixed 30-rule budget is about one rule per class on `abalone` (28 classes), `letter` (26) and `kr-vs-k`
  (18). The genetic learner's mean accuracy is 0.791 on the 32 binary datasets, 0.714 on the 14 with three
  to five classes and 0.523 on the 21 with six or more, against 0.811, 0.818 and 0.758 for the decision
  tree. Scaling the rule budget with the number of classes has not been tried.
- The baselines run at their defaults: unlimited-depth trees, 100 unpruned trees in the forest, up to 100
  iterations of 31-leaf trees in boosting. None is interpretable at that size, which is what the size
  panel shows.
- Type-2 sets, rule mining and the EvoX backend are not measured here.

## Reproduce

The KEEL collection is not redistributed: download it from
[the KEEL dataset repository](https://sci2s.ugr.es/keel/datasets.php) and point `EX_FUZZY_KEEL_ROOT` at a
directory with one `<name>/<name>.dat` per dataset.

```bash
python -m pip install -e .
export EX_FUZZY_KEEL_ROOT=/path/to/keel_datasets
python benchmarks/benchmark_keel.py --dataset iris --method exfuzzy-ga   # one (dataset, method) pair
bash benchmarks/cluster/submit_keel.sh       # the grid on an Open Grid Engine cluster, one task per pair
python benchmarks/aggregate_keel.py --allow-partial   # publish docs/performance/keel.{json,md,svg}
python benchmarks/aggregate_keel.py --plot-only       # redraw the figure from keel.json
```

Without a cluster, loop over `benchmarks/benchmark_keel.py --task-index N`. Rerunning `submit_keel.sh`
without `FORCE=1` skips pairs that already have a result. `tests/test_keel_benchmark.py` covers parsing,
the task grid, size accounting and aggregation.
