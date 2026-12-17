=========
Changelog
=========

This document tracks all notable changes to Ex-Fuzzy.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[Unreleased]
============

Changed
-------
- **Training objectives in macro F1, not accuracy**: on skewed classes, accuracy is maximised by predicting the
  majority class, so these learners stopped with empty or two-rule models. Seeded fits change.

  - ``FuzzyRulesClassifier``'s genetic rule selection (Mine+Search) scores a rule subset by its training macro
    F1, less ``rule_penalty`` per selected rule per class. The penalty is now in macro F1.
  - ``FERL``'s Complete Classification Index (``target_metric='cci'``, the default) is the relative gain in
    training macro F1; it was the gain in accuracy. If the previous macro F1 is 0, the CCI is the new macro F1.
    ``fit_with_pruning`` picks its pruning level by validation macro F1.
  - ``DeepFERL(criterion='cci')`` cuts where the node's macro F1 gains most (floored at 0, Gini gain as the
    tie-break). The default ``criterion='gini'`` is unchanged and still matches ``fuzzy_greedy_tree``.
  - The genetic classifier already optimised macro F1; names and docs that called its objective accuracy now
    say quality or macro F1.
- **Saved rule classifiers are version 2**: ``rule_import.save_rule_classifier`` writes every model as
  version 2, with each rule's ``[feature, code]`` pairs and the model's ``rule_format``. A model with dense
  rules was written as version 1, with a code for every feature. ``load_rule_classifier`` reads versions 1, 2
  and 3 and gives back the saved format. A one-vs-rest model is still version 3. Versions of the library from
  before version 2 cannot read the new files of dense models.
- **Wide imports are sparse**: with ``rule_format='auto'`` (the default), an import with
  ``rule_import.AUTO_SPARSE_FEATURES`` (500) features or more stores its rules sparse
  (``rule_import.resolve_import_rule_format``). Firing, predictions and printed rules are unchanged. A
  version 1 file still loads dense at any width.
- **Fewer module attributes**: ``eval_rules`` no longer exposes ``accuracy_score``, ``f1_score``,
  ``precision_score``, ``recall_score``, ``confusion_matrix`` and ``pt``, and ``eval_tools`` no longer exposes
  ``pd`` and ``metrics``: they were the imported scikit-learn, SciPy and pandas objects, now imported where they
  are used. Import them from those libraries.

Performance
-----------
- **FERL**:

  - The CCI scan computes its baseline predictions' class codes and macro-F1 counts once, and recounts only
    the samples a candidate changes. A candidate costs 0.14-0.56 of the old accuracy CCI's cost.
  - ``_majority_class`` maps labels to indices with ``searchsorted`` instead of a Python loop, and both scans
    reuse the codes. A ``target_metric='purity'`` fit on 38,000 rows takes 9 s instead of 154 s.
  - With ``target_metric='purity'``, each node keeps its scan until it is split, so an iteration scans only
    the changed nodes, not the whole tree. A node's scan scores all fuzzy sets of a feature at once and
    computes the majority class only for the winning split.
  - The bound on the best coverage still reachable is computed only for a positive ``coverage_threshold``.
    At the default of 0 it can never stop the loop, yet it recomputed every membership on every iteration.
  - Every tree is identical to the bit with both criteria, with fixed, learned and Cython paths, with
    multiway splits, and with binary, multiclass and string labels. With split sampling (more than 50,000
    rows), purity fits draw fewer samples, so their seeded trees change.
- **FERL**, second round. Every tree and prediction is identical to the bit, with the three split settings,
  both backends, sampled splits, multiway splits and all prediction modes:

  - The growth loop no longer predicts the whole training set at every step; the result was never read.
  - The fixed CCI scan keeps, per node, what a candidate has that does not depend on the tree's votes, takes
    the known scores of a candidate without membership, and scores a candidate on the node's support only.
  - The Gini scan of a node that has just been split reuses the scores of its first scan.
  - Learned splits find their bootstrap cuts from counts, with one cumulative distribution per node. The
    random stream is unchanged.
  - Measured in CPU time at background priority, a fit takes 0.13 to 0.37 of its former time with the
    default CCI criterion, 0.34 to 0.83 with Gini, and 0.43 to 0.60 with learned splits and the bootstrap
    width. Timings on idle cores are pending.
- **FERL**, third round. Every tree and prediction is identical to the bit, with the three split settings,
  both backends, sampled splits, multiway splits and the four prediction modes:

  - The fixed CCI scan multiplies and sums the new candidates of a scan in blocks, and takes the weight of
    each class from one class-ordered pass; the class distribution and the Gini purity are read from those
    sums.
  - The Gini scan scores the candidates of a node in blocks across features, not feature by feature.
  - With ``consistent_cci`` and soft prediction, the baseline votes of a scan come from the memberships the
    nodes store, instead of predicting the training set at every growth step.
  - Measured in CPU time at background priority, a fit takes a further 0.73 to 0.91 of its time with the
    default CCI criterion (six fits) and 0.28 to 0.71 with Gini (three fits); learned splits gain 5 to 9%.
    Against the code before the three rounds, a fit takes 0.11 to 0.51 of its former time with CCI (16
    fits), 0.14 to 0.79 with Gini (9 fits) and 0.42 to 0.79 with learned splits (5 fits). Timings on idle
    cores are pending.
- **FERL**, prediction. Every prediction is identical to the bit, in the four prediction modes and the
  evidence outputs, with and without a mask:

  - The tree is walked once: a node's product of memberships is its parent's times one membership, and the
    membership of a (feature, set) is computed once per call. ``predict_proba`` is 1.5 to 2.4 times quicker
    in the soft modes and 1.9 to 3.7 times in the hard-gate and winner modes on 20,000 rows, ``predict_ds``
    1.3 to 1.6 times, a call on 200 rows 1.6 to 2.6 times (CPU time at background priority).
  - With ``backend='cython'`` the kernel module is resolved once per fit, not once per candidate: at most 3%
    of a fit.
- **FERL**, partitions and pruning. Every tree and prediction is identical to the bit:

  - ``fit_with_pruning`` keeps each node's weight, impurity and subtree sums for one pruning run: 6 to 19
    times faster on trees of 60 leaves.
  - With ``coverage_threshold`` above 0, the coverage bound reads the fit's own memberships while the tree
    grows: 1.3 times faster with CCI, 15.6 with Gini on credit-g. The default threshold of 0 never computes
    the bound.
  - MDLP partitions find their cuts from one prefix count of the classes per feature: 1.6 to 2.9 times faster
    on binary or tied features and real tasks, as before on continuous ones.
- **FERL**, fourth round. Every tree and prediction is identical to the bit:

  - With ``split_mode='fixed'`` and the CCI, each node keeps, per candidate, the change the candidate makes to
    the per-class counts of the tree's predictions, and corrects it only on the samples whose votes the last
    split changed, instead of rescoring every candidate of every node at every growth step. Without a
    coverage term, only the candidate the selection would end on goes through it.
  - Measured in CPU time at background priority, a fit takes 0.16 to 0.78 of its time with the benchmark's
    default settings (six tasks) and 0.09 to 0.26 with larger trees (six fits of 13 to 67 rules).
  - ``EXFUZZY_FERL_CHECK_INCREMENTAL=1`` makes every scan also rescore each candidate in full and assert that
    both agree: a check for debugging, off by default.
- **DeepFERL**: fits and predictions are identical to the bit, with both criteria, bootstrap and fixed widths,
  ties, string labels and missing values.

  - Each feature is sorted once and the orders are handed down the tree, instead of every node sorting its
    rows again.
  - A node's bootstrap resamples come from one cumulative distribution, and all its bootstrap cuts from one
    histogram of the draws: no resample is gathered or sorted. The random stream is unchanged.
  - All features of a node are searched in one batch.
  - Prediction sends a row only down the branches where it still carries weight.
  - Measured at background priority, a default fit takes 0.28 to 0.50 of its former time on three tasks of
    1,500 to 6,000 rows, and fits with other depths, criteria and numbers of resamples on 7,000 to 20,000
    rows take 0.24 to 0.70. Timings on idle cores are pending.
- **DeepFERL**, second round. Fits and every prediction are identical to the bit:

  - The leaf read-outs (``predict_ds`` with ``leaves_only``, ``predict_credal``, ``predict_set``,
    ``firing_strength``) collect the leaves alone and find them from the node names' prefixes, not by a
    pairwise scan of the names: 0.18 to 0.26 of their time on 3,000 rows. ``predict_proba`` is unchanged.
  - A node carries only its rows with weight, not weight vectors over the whole training set: a fit takes
    0.70 of its time on 20,000 rows, 0.87 on 60,000 rows at depth 8 and 0.91 on 3,000 rows.
  - ``ferl_deep`` imports the fitness module only for the first fit with the CCI criterion.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **BaseFuzzyRulesClassifier** (genetic search), scoring of a candidate. Every score, the search and the
  fitted model are identical to the bit:

  - Only the partitions of the features a candidate's rules read are decoded.
  - With Type-1 sets, optimised partitions and at least 100 rows, a candidate is scored on a table of rules
    by samples built from the membership rows its conditions read. What no candidate changes (the columns
    clipped to their domain, the memberships of categorical variables, the class masks) is kept for the fit.
  - After pruning, the surviving rules keep their scores; fits with fixed partitions gain from this too.
  - With optimised partitions a rule's firing row is kept from one candidate to the next, under its
    conditions and the genes of the partitions they read (at most 1,024 rows and 128 MiB, dropped when the
    fit ends). A partition's terms are decoded and normalised in one expression, and a candidate's
    conditions are decoded in fewer passes.
  - Measured in CPU time at background priority (one run per fit), a fit with optimised partitions takes
    0.22 to 0.52 of its former time on seventeen fits of 479 to 25,000 rows, 0.51 to 0.68 with a few short
    rules, 0.71 at 100 rows and 0.83 at 99; a fit with fixed partitions takes 0.81 to 0.92; Type-2 fits take
    what they took. Timings on idle cores are pending.
  - A candidate whose partition has all its genes equal emits the RuntimeWarning of a division of 0 by 0
    once per feature rather than once per term; the default warning filter shows it once either way.
- **Genetic search, other routes**. Every score, the search and the fitted model are identical to the bit:

  - General Type-2 fits consult the genotype cache before scoring a candidate (2.9 times faster), and the
    built-in objective computes a candidate's firing once instead of at each request (a further 1.1).
  - With ``runner=N`` the genotypes already scored are not handed to the pool, and checkpointed fits use the
    cache (1.5 to 1.9 times faster; the checkpoint files are byte for byte the same). A runner assigned to
    ``thread_runner`` by the caller is still handed every candidate.
  - Repeated rules of a decoded candidate are found by their bytes (decoding 2.1 times faster with 30 rules,
    7.8 with 200).
  - ``RuleMineClassifier`` and ``RuleFineTuneClassifier`` score a selection from the columns of one firing of
    the rule pool (2.97 times faster per candidate, a fit 1.64, 1.24 with Type-2 sets).
- **Genetic search, finalisation** (what the chosen candidate, every recorded incumbent and every Pareto-front
  member go through before they become a fitted model). The rule weights, accuracies, ``mcc``, ``acc``,
  probability weights and predictions are identical to the bit. On credit-g it takes a third of the time, on
  heloc 0.6 of it, and a whole 20-generation anytime fit on credit-g is 1.33 times faster:

  - A finalised model's evaluator keeps the training array the classifier keeps, not a copy of its own. This
    saves one copy of the data per Pareto-front member and per incumbent.
  - With searched partitions only the features the rules read are fuzzified (1.9 to 2.0 times faster on 1,500
    features).
  - Support and confidence are reduced once per finalisation instead of six times. The weights of a Type-1 rule
    that survives pruning are kept rather than computed again (a Type-2 rule is weighted again: summing an
    interval pair depends on the other rules).
  - Each rule's accuracy is counted from the winning rules found once, not with one scikit-learn call per rule
    (2.8 times faster on credit-g). ``evalRuleBase.classification_eval`` and ``add_full_evaluation`` take
    ``weights_done`` (default ``False``) for a caller that has just weighted the rules.
- **BaseFuzzyRulesRegressor** (genetic search), scoring of a candidate. Every score, the search, the fitted
  model and its predictions are identical to the bit, and so is the PyTorch objective:

  - The memberships are laid out once as a table of one row per term, and a rule's conditions are gathered
    as whole rows; a population is decoded in one pass.
  - Mamdani defuzzification folds the clipped output sets into a running maximum, so its memory no longer
    grows with the number of output sets.
  - In the ``sufficient`` mode with crisp consequents a sample is predicted from its strongest rule, without
    a samples by rules matrix.
  - A chromosome scored before in the same fit, in an earlier generation or earlier in the same population,
    is not scored again.
  - With ``unique_antecedents=True`` repeated rules are found from one integer per rule for the whole
    population.
  - Measured in CPU time at background priority, a fit with crisp consequents takes 0.31 to 0.58 of its
    former time on seven fits of 150 to 20,000 rows, and a fit with fuzzy consequents 0.69 to 0.88 on three.
    One step is not a gain everywhere: the running maximum is 1.23 to 1.41 times quicker on four shapes and
    0.95 to 0.97 times on 3,000 rows with 60 rules and 5 output sets. Timings on idle cores are pending.
  - The class attribute ``condition_gather_elements`` and the method ``_gathers_conditions`` of the regression
    problem are removed: the objective has one gather.
- **BaseFuzzyRulesRegressor**, prediction and the PyTorch objective; **Type-2 centroids**; **fuzzy cognitive
  maps**. Predictions, objective values, centroids and simulated states are identical to the bit:

  - ``predict`` validates its input once, not three times, and gathers the firing of product rules from a
    table of the conditions they read: 0.51 to 0.76 of its time with crisp consequents (one row to 100,000
    rows) and 0.75 to 0.90 with fuzzy consequents.
  - The PyTorch objective rounds the population once, skips the decode and the comparisons it does not use,
    and keeps the memberships so that a chunk of samples is a slice (on the device, in the same bytes):
    0.67 to 0.83 of its time on nine shapes.
  - ``compute_centroid_iv`` does what its two end points share once and does not sort a grid that is in
    order already: 0.68 to 0.85 of its time, and the construction of an interval Type-2 regression rule base
    0.68 to 0.83.
  - A cognitive map converts its connections once per run and labels only the state it returns: a map over a
    DataFrame runs in a twenty-third to a thirty-first of its time, one over an array in 0.80 to 1.0.
    ``import ex_fuzzy.cognitive_maps`` no longer loads pandas: 0.18 of the import time.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Inference**: memberships, firing strengths, predictions and rule text are identical to the bit, for
  Type-1 and interval Type-2 rule bases, dense, sparse and mixed, and for imported trees and forests:

  - Type-1 and interval Type-2 rule bases fire through one product of condition rows, left to right in
    feature order as before, each (feature, term) row read once for all the rules that use it. With 30 rules,
    Type-1 bases fire 1.7 to 3.9 times faster on 5,000 x 20 (1.0 to 1.3 on 500 x 1,700), interval Type-2
    bases 2.2 to 9.5 times (36 to 40 for dense rules on 1,700 features); imported trees and forests fire 1.8
    to 2.4 times faster on 20,000 rows when their leaf router is off.
  - The trapezoid membership writes its steps into two buffers (1.07 to 1.49 times faster), and a variable
    of plain trapezoids writes its terms into one table (a further 1.05 to 1.65).
  - A rule's text reads only the condition it names: printing the rules of an imported forest is 3.2 to 3.5
    times faster, of a tree 1.4 to 2.1.
  - Measured in CPU time at background priority; timings on idle cores are pending.
- **Evaluation and statistics** (``eval_rules``, ``permutation_test``, ``bootstrapping_test``,
  ``pattern_stability``, ``conformal``, ``persistence``, ``vis_rules``, ``eval_tools``). Every result, the
  attributes left on the rules and the draws of the random generators are identical to the bit:

  - Bootstrap intervals of rule support and confidence fire the rules once and resample the firing: 3.4 to
    6.7 times quicker.
  - The label permutation tests predict the original data once (2.1 to 3.6 times quicker; the rule-wise test
    4.4 to 10.2), and the column permutation tests permute memberships, not the data (1.5 to 2.2).
  - Random rules draw their antecedents in one call, and a null distribution computes each condition's
    membership once: ``generate_null_distribution`` is 5 to 9.8 times quicker.
  - ``rule_set_stability_summary`` derives the keys of each fit once: 1.3 to 1.4 times quicker with 2 fits,
    2.2 to 2.4 with 30.
  - Conformal prediction: ``calibrate`` fires the rule base once (1.4 to 1.6 times quicker); ``predict_set``
    counts the calibration scores for all the samples at once (3 times quicker with 67 rows, 10 to 25 from
    500 rows on); ``predict_set_with_rules`` builds its explanations for the rules that fire (3 to 13 times
    quicker from 67 rows on).
  - ``load_fuzzy_rules`` is 1.2 to 1.5 times quicker on printed models of 300 and 1,776 variables (a sparse
    load where every rule has a modifier clause takes what it took), ``matrix_rule_base_form`` 16 to 117
    times, ``filter_useless_columns`` 3 to 9 times from 11 columns on, and the report of ``eval_fuzzy_model``
    1.2 to 1.3 times.
  - Measured in CPU time at background priority on tasks of 133 to 3,000 rows; timings on idle cores are
    pending. Calls that took under a millisecond (one or two samples, two fits, four columns, a handful of
    loaded rules) take about what they took.
- **Rule protocol** (``rule_report``, ``rule_evidence``) and imported models. Reports, evidence, p-values and
  the random stream are identical to the bit:

  - ``rule_report`` fires the rules once. It fired them five or six times (ten for a one-vs-rest model of
    three members): for the firing matrix, the predictions, the probabilities, the support, the confidence
    and the winning rules.
  - ``rule_evidence`` counts the samples its significant rules cover from its first pass, instead of firing
    the model again.
  - The Monte Carlo test shuffles the labels themselves, and takes the firing columns of each group of rules
    once, not once per chunk of permutations.
  - An exact import of scikit-learn trees (a tree, a forest, bagging, boosting, AdaBoost) finds the rule a
    sample fires by descending the source trees, instead of evaluating every leaf as a rule. Fuzzy and
    snapped imports, loaded models and models whose rules were changed evaluate their rules as before.
  - Both functions take ``firing=``, the matrix ``RuleBasedClassifier.firing(X)`` returns, from a caller that
    already has it.
  - Measured in CPU time at background priority on 30 models, one run each: a report takes 0.08 to 0.45 of
    its former time for a tree of 30 to 400 leaves, 0.20 to 0.55 for an ensemble of trees, and 0.33 to 0.90
    for the other models (FERL, DeepFERL, Mine+Search, genetic, imodels, one-vs-rest); the evidence takes
    0.22 to 0.63, 0.53 to 0.81 and 0.71 to 0.97. Timings on idle cores are pending.
- **Rule protocol**, second round. Reports, evidence, null calibrations and stability results are identical
  to the bit:

  - Labels become class indexes by binary search over the sorted classes, not a dict lookup per sample: 0.26
    of the time on 20,000 rows. The dict stays for repeated classes and for dtypes on which NumPy's comparison
    could disagree with Python's.
  - ``rule_report`` counts the support and confidence of crisp rules with one matrix product, and reads the
    firing of fuzzy rules row by row, instead of a Python pass per rule. A report on 20,000 rows takes 0.37
    of its time for a 209-rule tree, 0.38 for a forest and 0.52 for gradient boosting.
  - ``rule_evidence`` reads each block of firing once and keeps crisp blocks as counts: 0.68 of the time for
    a tree and 0.78 for gradient boosting.
  - ``null_calibration`` fires each refit once for its evidence and its prediction: 0.82 of the time for
    DeepFERL.
  - ``model_set_stability`` fires each fit once, and compares two imports of scikit-learn trees by counting
    the samples their rules share when that is cheaper than the product of their firing. On 20,000 rows it
    takes 0.06 of its time for a 209-rule tree and 0.6 for gradient boosting and a forest.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Rule import** (``as_rule_classifier``, the importers, saving and loading). Imported models, their
  firing, predictions, printed rules and the models loaded back are identical to the bit, and so is the
  saved text in its new version 2 form:

  - An exact import walks a tree with one dict of bounds, not a new dict per node. The gradient boosting
    importer reads each stage through the fitted tree. Importing a tree, a forest or gradient boosting takes
    0.5 to 0.6 of its former time.
  - A snapped import computes a variable's memberships once per feature, not once per interval: 0.6 of the
    time for a 400-leaf tree and 0.8 for gradient boosting.
  - The fuzzy importers (``import_ferl``, ``import_deep_ferl``, ``additive_fuzzy_rule_classifier``) key
    their terms by the set's kind and parameters, not by its saved text: 0.65 to 0.7 of the time for
    DeepFERL and 0.87 for FERL.
  - Wide imports are sparse (see Changed). At 1,700 features, counting the conditions of a 304-rule model
    takes a quarter of the time and saving and loading it a sixth; ``predict_proba`` and ``rule_report`` of
    a 46-rule model take under half.
  - Saving writes each rule's conditions, not a code per feature. A one-vs-rest model's members are no
    longer written to text and parsed back. At 1,700 features, saving and loading a dense model takes 0.6
    to 0.7 of the time, a one-vs-rest model 0.56, and the file of a dense model is a fifth of its size.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Rule import**, second round. Firing, predictions, reports and evidence are identical to the bit:

  - The rule form of a fuzzy tree evaluates each factor shared by several terms once per call, and each
    shared product of factors once: the rule form of a DeepFERL of depth 12 fires in 0.55 of its time and
    predicts probabilities in 0.58. FERL rule forms take what they took.
  - A one-vs-rest model of crisp members copies its union's firing from its members' columns instead of
    firing the union again: ``rule_report`` takes 0.76 to 0.88 of its time on models of trees and RuleFit,
    ``rule_evidence`` 0.87 to 0.93.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Evaluation**, second round, the **rule-mixture search** and **imports**. Every result is identical to
  the bit:

  - Rule support and confidence are computed a consequent at a time from 8 rules on: 0.65 to 0.77 of their
    time with 8 to 30 rules, Type-1 and interval Type-2; ``add_rule_weights`` 0.71, the bootstraps of support
    and confidence 0.66.
  - A mixture search (``mixture_search=True``) does not decode again a chromosome whose rule base the
    objective's memo holds: a fit takes 0.87 to 0.94 of its time with 30 generations, 0.95 with 12.
  - ``eval_rules``, ``utils`` and ``bootstrapping_test`` no longer load scikit-learn or SciPy when imported
    (0.28 to 0.30 of the import time); ``fuzzy_sets``, and with it ``rules``, ``persistence`` and ``vis_rules``,
    no longer loads pandas (0.20 to 0.23 of the import time); ``evolutionary_fit_regression`` no longer loads
    ``sklearn.metrics`` (0.93).
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Rule bases, partitions and general Type-2 sets**. Every result is identical to the bit:

  - A deep copy of a model keeps its rule bases sharing one list of antecedents, so its predictions fuzzify the
    data once, as the original's do: ``predict`` on a copy is 2.2 to 2.5 times quicker with 20 features, 1.17
    with 170.
  - ``detect_categorical_mask`` reads a numeric array with NumPy and reads a column in full only if its first
    64 rows could be categorical: 8 to 600 times quicker; ``construct_partitions`` as a whole 2.4 to 2.9.
  - Quantile partitions call ``np.percentile`` when nothing is NaN or infinite: 1.8 to 4.5 times quicker
    (within noise on 80,000 x 10).
  - General Type-2 sets evaluate each secondary set once and index their alpha cuts as one table: construction
    4.4 to 11 times quicker, ``membership`` 2.6 to 3.8, the firing of general Type-2 rule bases 1.2.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **Rule mining and evidence combination**: mined rule bases, candidate pools and combined evidence are
  identical to the bit:

  - ``prune_rules_confidence_lift`` computes the supports of all the rules of a length at once, and Type-1
    mining reuses the class supports its itemset search computed: ``multiclass_mine_rulebase`` takes 0.23 to
    0.44 of its time.
  - ``rule_search`` extends each frequent itemset's per-sample minimum by one feature at a time, and the
    memberships are evaluated once for all classes: a further 0.47 to 0.58. A ``RuleMineClassifier`` fit
    takes 0.21 to 0.37 of its time.
  - The pruned candidate search (``nAnts`` of 4 and more) looks sub-rules up in a table and keeps no firing
    for rules that nothing extends: 0.89 to 1.0 of its time.
  - ``combine_evidence`` reads the tree from dictionaries of node names, forms its products node by node
    above 2**20 elements, reuses the hybrid rule's shared chains and no longer builds the samples by nodes by
    classes array for the mixture rule. On 300 rows and 1,000 nodes the incremental rules take 0.13 of their
    time, the hybrid rule 0.20, the mixture rule 0.08 and the cautious rule 0.74; Dempster's rule on 5,000
    rows 0.33, and on small inputs what it took.
  - Measured in CPU time at background priority. Timings on idle cores are pending.
- **FuzzyRulesClassifier** (mine, then select): the selected rules, their weights and the predictions are
  identical to the bit, in both rule modes.

  - The selection search scores a rule mask from its selected rules only, instead of multiplying every mask
    by the whole samples-by-rules matrix. Problems under a few hundred samples keep the dense product, which
    is faster there.
  - A mask is scored once per search, and samples that fire the pool identically are scored as one.
  - The pre-screen copies a class's positive columns once, not once per pick.
  - With per-class features, a two-class task has its features scored once: for a continuous column the
    second class's mutual information is the first's, so it is reused, and only discrete columns are computed
    again.
  - Mining runs once per distinct set of class features, and where a set belongs to one class it stores that
    class's rules only.
  - Measured at background priority, the search takes 0.04 to 0.16 of its former time on four tasks of 500
    to 8,000 rows, and a default fit 0.13 to 0.36 of its former time on six tasks of 400 to 8,000 rows
    (0.68 to 0.73 on a wide task where mutual information dominates). Under 250 rows a fit takes about
    what it took. With the feature scores and the shared mining, a default fit then takes 0.57 of that time
    on three two-class tasks (CPU time) and 0.50 with sixteen features per class; a three-class task shows
    nothing measurable. Mining for one class takes 0.49 to 0.94 of the mining time.
    Timings on idle cores are pending.

Fixed
-----
- **imodels rules that always hold**: importing a RuleFit or SkopeRules model with a tree that did not split
  (imodels writes its only leaf as ``X_0 == X_0``) raised ``TypeError``. Its weight now goes to the intercept.
- **Stability of fits on shared partitions**: ``pattern_stability.check_shared_variables`` (and with it
  ``rule_set_stability_summary`` and the symbolic level of the stability protocol) took categorical sets,
  whose parameters read as NaN, as different from themselves, so fits on the same partitions of a task with
  categorical variables never shared their variables; it raised ``AttributeError`` for interval and general
  Type-2 sets. A set is now compared by its class and what defines it (a set of a class of one's own by its
  ``membership_parameters``), and an ordinal condition or compound term must cover the same terms in every
  fit that has it, since rules are compared by its name. A set the check cannot describe raises
  ``UndescribedSetError`` (a ``ValueError``) naming it.
- **Random rules of the bootstrap tests**: ``bootstrapping_test.generate_random_rules`` read the first
  variable's number of terms for every variable, so ``generate_null_distribution`` and
  ``p_bootstrapping_rules_validation`` raised ``IndexError`` when a later variable had fewer terms, and drew
  from too few terms when it had more. Each antecedent is drawn below its own variable's count; with equal
  counts the draws are those of before.
- **Loading compound conditions**: when ``persistence.load_fuzzy_rules`` gave a variable its ordinal
  conditions part way through a text, a compound condition read earlier kept a code that then meant
  ``at least`` a term, and two rules could be merged. Those codes are renumbered.
- **Bootstrap statistics of a DataFrame**: ``evalRuleBase.bootstrap_support_rules`` and
  ``bootstrap_confidence_rules``, and the confidence intervals built on them, raised ``KeyError`` when ``X``
  was a DataFrame, because the rows drawn indexed the frame itself. They give the statistics of its values.
- **Type-2 centroids**: ``centroid.consequent_centroid_r`` / ``_l`` and ``compute_centroid_t2_r`` / ``_l``
  iterated until two estimates were equal as floats, with nothing bounding the loop. On ordinary Type-2 rule
  bases the estimates cycled and ``RuleBaseT2.inference`` never returned, and for rule centroids that are not
  sorted the value was not the Karnik-Mendel bound. The end points are now computed directly, by sorting the
  centroids and evaluating every switch point. Values change where the old iteration was wrong; where it
  converged they may move in the last bits.
- **FERL's node list**: the list of nodes that prediction reads was not dropped when the root received its
  prediction at the end of a fit, nor when a tree was pruned or restored. After a fit that stopped without a
  further split, ``prediction_mode='winner'`` predicted the label -1 for every sample that only the root
  covers, and ``'hard_gate'`` gave those rows uniform probabilities; in the ``'soft_gate'``, ``'hard_gate'``
  and ``'winner'`` modes ``fit_with_pruning`` scored its alphas on nodes that were no longer in the tree and
  could choose another alpha. The list is now dropped wherever the tree changes, and when a model is
  unpickled. The default ``'soft'`` mode is unchanged to the bit (fits, pruned fits and predictions), and so
  are unpruned fits read in ``'soft_gate'``.
- **``FERL.fit_with_pruning``**: the model it left was not the full tree pruned at the alpha it returned, and
  ``tree_rules`` did not equal its number of leaves. The backup of the full tree was pruned in place by every
  alpha tried, so the last step started from what the alphas before had left, and the tree's dictionary held
  other node objects than the tree. The model returned is now the full tree pruned at the returned alpha, its
  validation score is the returned one and ``tree_rules`` counts its leaves; this changes the result wherever
  the best alpha was not the last one tried. Plain fits are unchanged to the bit.
- **FERL learned splits in the other prediction modes**: ``split_mode='learned'`` raised a ``TypeError`` during
  the fit when ``prediction_mode`` was ``'soft_gate'``, ``'hard_gate'`` or ``'winner'``, or when
  ``consistent_cci=False``. Learned splits are now chosen on the soft vote in every mode (the gain in the
  training macro F1 of the additive soft vote), and the prediction mode only decides how the finished tree is
  read: a learned tree fitted in any mode is the tree fitted with ``prediction_mode='soft'``. With
  ``multiway_splits=True`` (formerly an ``IndexError``), and with ``learned_width='bootstrap'`` and
  ``learned_n_boot`` below 2 (formerly the root alone, without a word), learned splits now raise a
  ``ValueError``. ``predict_all_leaves_matrix`` returns the predictions of the leaves in the type of the
  labels; it failed on string labels and cut labels such as 0.5 down to 0.
- **FERL leaf memberships of other data**: ``predict_all_leaves`` and ``predict_all_leaves_matrix`` reused the
  membership table of the first array they saw for any later array of the same shape, and for an array changed
  in place; a fit after such a call could train on the table of other data. The table is now kept only during
  a fit, for the array the fit trains on.
- **``mixture_search`` with optimised partitions**: the memo of the mixture objective was keyed on the rules
  alone, so a candidate with the same rules over other fuzzy sets received another candidate's score (64 of
  124 memo hits in a short fit, by up to 0.013 in macro F1). The key now holds the fuzzy sets the rules read.
  Seeded fits with ``linguistic_variables`` given are unchanged to the bit; seeded fits with optimised
  partitions change.

[3.5.0] - 2026-11-10
====================

Added
-----
- **Ordinal conditions**: ``ordinal_conditions=True`` on ``BaseFuzzyRulesClassifier`` (winning-rule and
  mixture inference, also with ``mixture_search``) and ``BaseFuzzyRulesRegressor`` (and on ``FitRuleBase`` and
  ``FitRuleBaseRegression``) lets a rule state ``x IS at least t`` or ``x IS at most t`` over the terms of a
  variable, ordered as listed from low to high, besides a single term. A variable with ``n`` terms offers the
  ``n`` single terms plus ``at least t_j`` and ``at most t_j`` for ``j = 1 ... n - 2`` (``3n - 4`` conditions;
  the vacuous ``at least t_0`` and the duplicates of a single term are not offered). The membership is the
  bounded sum ``min(1, sum of the memberships of the terms covered)``, a shouldered trapezoid on a strong
  partition; it works for Type-1 and interval Type-2 sets, categorical variables keep single terms, and general
  Type-2 sets and ``candidate_rules`` are refused. The search widens the term gene to the condition codes (no
  gene is added), so mutation, crossover, sampling, the array, population, streamed and PyTorch objectives (on
  fixed partitions) and duplicate-rule detection handle it, and a set of terms has one code. Rules print
  ``IS at least Fair`` / ``IS at most Fair``; ``rules.rule_conditions`` (``RuleSimple.conditions``) reads the
  operator (``is``, ``at_least``, ``at_most``) and term without parsing text; text rules and variables
  (``persistence``), pickles, ``print_mixture``, the regression rules, ``rules_to_latex`` and the
  ``pattern_stability`` rule keys handle it. Off by default: the encoding, rules, printing, files and every
  seeded fit are those of 3.4.0 (a test replays nine recorded fits). The search space grows, so give it a larger
  budget when comparing (``docs/source/ordinal_conditions.rst``,
  ``benchmarks/benchmark_ordinal_conditions.py``)
- **Per-variable ordinal conditions and named compound terms**: ``ordinal_conditions`` also accepts a
  collection of features (names or indexes) that get ``at least`` / ``at most`` while the others keep single
  terms, for example to leave a cyclic clock variable out. The new ``compound_terms={feature: [(name,
  [terms])...]}`` adds one condition per entry, ``x IS <name>``, whose membership is the bounded sum of the
  listed terms, which need not be contiguous (a union that wraps around midnight is two shoulders). Entries are
  validated (at least 2 distinct terms, not all of them, no repeated set, no ordinal duplicate, a name that is
  unique within its variable), work with or without ordinal conditions through the same codes, rows and
  evaluators, print by their name, are read as ``Condition(operator='any_of', terms=..., name=...)`` and
  round-trip through the rule and variable text and pickle. Same estimators; refused with ``candidate_rules``.
  Off by default and then bit-identical to 3.4.0

[3.4.0] - 2026-11-09
====================

Added
-----
- **Mixture of rules**: ``BaseFuzzyRulesClassifier(inference='mixture')`` lets every rule contribute to the
  decision: the score of class c is ``b_c + sum_r W[r, c] * firing_r`` and the prediction its argmax. After
  the genetic search (unchanged), the weights and biases are fitted on the training samples by L2-regularised
  multinomial logistic regression on the rule firing strengths (``mixture_C``), unconstrained or
  non-negative (``mixture_non_negative``). ``fit_mixture`` fits them for the rules of an existing model;
  ``mixture_scores``, ``mixture_contributions`` and ``print_mixture`` (each rule with its weight per class,
  its strongest class and the biases) read them; ``predict_proba`` returns the softmax of the scores, the
  probabilities of a fitted model, not calibrated ones. ``mixture_search=True`` also scores each candidate of
  the search by the macro F1 of its own fitted mixture (much slower), after pruning it by the rules' role in
  that mixture (``mixture_pruning='mixture'``: a rule whose largest centred contribution over the training
  samples is at most ``mixture_prune_threshold`` is deleted, so a rule that only suppresses some classes stays;
  ``'winning_rule'`` prunes as a winning-rule model). Pickling keeps the weights. Off by
  default: the winning-rule path, its objective and every seeded fit are unchanged
  (``docs/source/rule_mixture.rst``)
- **Regression**: ``BaseFuzzyRulesRegressor(unique_antecedents=True)`` keeps only
  the first of several rules that share the same antecedents. The genetic search
  often fills part of the ``nRules`` budget with such repeats, which in additive
  mode act as one rule with the mean consequent and in sufficient mode never
  speak. The option applies to the NumPy and PyTorch objectives and to the fitted
  rule base. It is off by default and then leaves every objective value, seeded
  fit and prediction unchanged
- **Partitions from breakpoints**: ``utils.construct_breakpoint_partition``
  builds a Type-1 trapezoidal variable from user-given band boundaries (for
  example the official bands of an index), with shoulders at the ends of the
  domain and a linear crossover of a chosen width around each boundary, so rules
  can use a domain vocabulary instead of quantile terms
- **Pattern stability**: rule-set stability diagnostics for classification rule
  bases. ``pattern_stabilizer.rule_set_stability`` runs the existing resampled
  fits, which must share their ``linguistic_variables``, and returns the
  selection frequency of each rule (identified by its sorted
  ``(variable, term)`` pairs and class), the pairwise Jaccard of the rule sets
  (mean, sd, min, max) and, given ``pi``, the consensus rules selected in at
  least that share of the fits. The pure functions ``rule_keys``,
  ``selection_frequencies``, ``pairwise_jaccard``, ``consensus_keys``,
  ``check_shared_variables`` and ``rule_set_stability_summary`` work on any
  list of ``MasterRuleBase``, and ``consensus_rule_base`` builds a rule base
  from consensus keys with the dominance scores recomputed on the given data.
  A frequency is a count of fits, not a probability. Existing methods and
  outputs are unchanged
- **Pruning tolerance**: ``MasterRuleBase.pruning_tolerance`` records the
  tolerance of the last ``purge_rules`` call, so a fitted or stored model says
  which dominance-score threshold produced its rules (``None`` if it was never
  purged). Fitted classifiers carry their ``tolerance``; ``copy`` and pickling
  keep it. The text format of ``persistence`` does not store it
- **Training sets too large for memory**: ``BaseFuzzyRulesClassifier(batch_size=n)``
  (also a ``fit`` argument) computes each candidate's firing strengths for ``n``
  training samples at a time instead of all at once. Every candidate is still
  scored on all the samples and gets exactly the same score, so seeded fits are
  identical with and without it: per-rule sums are added in NumPy's own order,
  which is checked when the fit starts. On 2,000,000 samples with 30 rules the
  peak memory of scoring a Type-1 candidate fell from about 1,000 MB to 95 MB
  (``batch_size=100_000``) for 8-16% more time. Needs the built-in loss and
  Type-1 or interval Type-2 sets; population batching and the GPU objective
  stay off while it streams
- **Growing training subset**: ``BaseFuzzyRulesClassifier(initial_data_fraction=x)``
  (also a ``fit`` argument) scores the first generation of the pymoo search on a
  share ``x`` of the training samples and grows it linearly, on stratified
  subsets that each hold the previous one, to all of them by ``full_data_at`` of
  the generations (half by default). Candidates keep the scores of the subsets
  they were scored on until the data is complete; the population is then
  re-scored on every sample, and the result and early stopping only compare
  full-data scores. Off by default, since it changes seeded fits

Changed
-------
- **Smaller fitted models**: ``optimization_result_`` of genetic classifiers and
  regressors no longer keeps pymoo's problem, which held the training samples
  and their memberships (about 200 bytes per row for a regressor), so pickled
  models no longer grow with the training set: a regressor fitted on 20,000
  rows went from 4.2 MB to 16 kB. The population, evaluator counters, best
  solution and ``performance``/``performance_`` are kept; only
  ``optimization_result_['algorithm'].problem`` (and ``['res']``) is now
  ``None``. Predictions and fitted rules are unchanged. A classifier still
  stores its training matrix in ``X`` and ``eval_performance``
- **Samples that fire no rule**: with ``allow_unknown=False`` (the default) a
  sample whose association degrees are all 0 took the class of the first rule
  (the argmax of an all-zero row), had winning rule 0 in
  ``explainable_predict``, and counted as a win of that rule when the genetic
  search computed rule accuracies for pruning. It is now won by no rule
  (winning rule -1, association degree 0) and predicted as the most frequent
  class of the training data, both at prediction and in every evaluator of the
  genetic objective, and ``predict_proba`` gives it the training class
  distribution instead of a uniform one. Fitted rule bases keep that
  distribution in ``MasterRuleBase.class_priors``; ``copy`` and pickling keep
  it, the text format of ``persistence`` does not, and a rule base without it
  falls back to consequent 0. ``allow_unknown=True`` still predicts -1 (or
  ``'Unknown'``). Seeded fits on data with uncovered samples change

Removed
-------
- **Temporal fuzzy sets**: the ``temporal`` module (``temporalFS``,
  ``temporalFuzzyVariable``, ``temporalMasterRuleBase``,
  ``TemporalFuzzyRulesClassifier``, ``eval_temporal_fuzzy_model`` and the
  ``TMP_FUZZY_SETS`` and ``NEW_FUZZY_SETS`` aliases), the ``FUZZY_SETS``
  members ``temporal``, ``temporal_t2`` and ``temporal_gt2``, and the ``utils``
  helpers that built temporal variables and split data by time
  (``construct_conditional_frequencies``, ``classify_temp``, ``assign_time``,
  ``create_tempVariables``, ``create_multi_tempVariables``, ``temporal_cuts``
  and ``temporal_assemble``). ``evalRuleBase`` loses its ``time_moments``
  argument, so ``precomputed_truth`` is now its fourth parameter. Objects
  pickled with temporal sets no longer load

Fixed
-----
- **Explained predictions**: ``explainable_predict`` returned the largest rule
  *firing strength* in ``association_degree`` instead of the association degree
  of the winning rule (firing strength times its score or weight, as
  ``compute_association_degrees`` reports). The confidence interval, which is
  scaled by that degree, changes with it. The degree is now always a
  ``(n_samples, 1)`` column; for interval type-2 and general type-2 rule bases it
  was an ``(n_samples, 2)`` array of interval bounds
- **Genetic classifier**: with partitions of different sizes, the term gene of
  rule slot ``j`` was bounded by the term count of feature ``j``, although the
  slot may hold any feature. A feature with more terms than the first ``nAnts``
  features could never use its extra terms. Every term gene is now bounded by
  the largest partition, and the decoders map a gene onto the terms of the
  feature the slot holds (see the next entry). With equal term counts the bounds,
  searches and results are bit-for-bit unchanged; with unequal counts the search
  space and so seeded results change
- **Genetic classifier**: with partitions of different sizes, a term gene above
  the term count of the feature its slot holds was clipped to that feature's
  last term, so under uniform sampling the last term of every smaller variable
  was over-represented (with genes 0 to 4, the last of three terms got 3 of 5
  values and the last of four terms got 2 of 5, against 1 of 5 for the rest).
  A gene ``g`` now selects term ``(g * n) // M`` of a variable with ``n`` terms,
  where ``M`` is the largest term count: the map is order preserving, reaches
  every term, gives each term ``floor(M / n)`` or ``ceil(M / n)`` gene values and
  is the identity when ``n == M``. The object decoder, the array and population
  evaluators, the PyTorch objective and ``encode_rulebase`` (which now writes the
  first gene of each term) use it. With equal term counts the decoding, searches
  and results are bit-for-bit unchanged; with unequal counts seeded results
  change again before any release. A gene beyond the bound is still clipped
  to the last term

[3.3.1] - 2026-10-26
====================

Changed
-------
- **Packaging**: the metadata declares the license as the SPDX expression
  ``AGPL-3.0-or-later`` and ships the ``LICENSE`` file, replacing the
  deprecated license table and classifier. Building from source needs
  setuptools 77 or later

Fixed
-----
- **Pickling**: genetic classifiers fitted with the pymoo backend load with
  ``pickle`` in a new process. They keep pymoo's algorithm, whose problem is a
  ``PymooProblemWrapper``, and that class was built only on first use, so
  loading failed with ``AttributeError`` until something else had built it

[3.3.0] - 2026-10-02
====================

Added
-----
- **Pareto search**: ``BaseFuzzyRulesClassifier(algorithm='nsga2')`` runs
  pymoo's NSGA-II on two objectives, the macro F1 with the class-coverage
  penalty and the share of conditions used, and keeps the Pareto front in
  ``pareto_front_``. ``fit`` selects its most accurate solution and
  ``select_pareto_solution`` switches to another. On 61 KEEL datasets, in a
  prototype comparison with the MCC objective, the most accurate NSGA-II
  solution had 46% fewer conditions and 37% fewer rules than the genetic
  algorithm's, for 0.010 lower test accuracy. It needs the pymoo backend and
  the built-in loss, and also selects from candidate rules

Changed
-------
- **Genetic objective**: the search maximizes the macro F1 of the pruned rule
  base on the training data instead of its Matthews correlation coefficient,
  minus two small penalties: ``beta`` times the share of classes without rules
  (default 0.05) and ``alpha`` times the share of the possible antecedent
  conditions, ``nRules * nAnts``, that the rule base uses (default 0.03).
  ``reparametrize_loss(alpha, beta)`` sets these two weights; the rule-length
  and effective-rule terms it used to add are gone. On the 43 KEEL datasets
  with at most 2,500 samples, optimizing macro F1 instead of MCC raised the
  mean test macro F1 by 0.020 and halved how often a class was left without
  rules, while the mean test MCC fell by 0.018. With the default penalties,
  rule bases on the same datasets had 21% fewer conditions and 14% fewer rules
  than without them, at the same test macro F1. Rule selection from mined
  candidates (``fit`` with ``candidate_rules``) optimizes the same objective and
  now prunes rules during the search. Seeded fits, fitted models and
  ``performance`` differ from earlier versions, and a rule base without rules
  scores ``-beta`` instead of 0
- **Tournament selection**: the pymoo backend runs tournaments of
  ``tournament_size`` candidates (default 3). pymoo's GA ignored the setting
  and always ran binary tournaments, so seeded fits of the classifier and of
  the regressor, which asks for tournaments of 3, change. Ties go to the first
  candidate of a tournament, whose candidates are drawn at random

Fixed
-----
- The core concepts guide described a multi-objective search and a two-stage
  workflow through functions that do not exist; it now shows the objective,
  ``reparametrize_loss`` and rule selection through ``fit``
- The extending guide named a ``new_loss`` method; it is ``customized_loss``

[3.2.0] - 2026-09-16
====================

Changed
-------
- **Rule text without statistics loads**: the ``WITH`` clause of a printed
  rule lists whichever of ``DS``, ``ACC`` and ``WGHT`` the rule has, and
  ``load_fuzzy_rules`` accepts any subset of them, a missing ``WITH`` clause,
  and ignores a ``THEN`` clause, so rules printed before evaluation round-trip
- ``RuleMineClassifier`` and ``RuleFineTuneClassifier`` take ``n_gen``,
  ``pop_size``, ``patience`` and ``random_state`` in their constructors,
  with the same fit-time overrides as ``BaseFuzzyRulesClassifier``
- **Lazy package import**: ``import ex_fuzzy`` no longer imports every
  submodule; submodules and the top-level classes load on first access, which
  takes the import from about two seconds to a few milliseconds
- **Docstrings** follow the Google style throughout, with triple double quotes
- **Demos**: seven executed notebooks replace the previous notebooks and
  scripts. They cover getting started, scikit-learn pipelines and grid search
  on the Titanic data, rules and partitions by hand, controlling the search
  and comparing every classifier, regression on California housing,
  conformal and evidential uncertainty, and robustness.
  ``Demos/run_notebooks.py`` refreshes their outputs
- **Search settings are constructor parameters**: ``n_gen``, ``pop_size``,
  ``patience``, ``min_delta``, ``random_state``, ``var_prob``, ``sbx_eta``,
  ``mutation_eta`` and ``tournament_size`` can be given to
  ``BaseFuzzyRulesClassifier``, so ``clone`` and ``GridSearchCV`` see them.
  Passing them to ``fit`` overrides them for that fit only, as before
- ``ds_mode`` accepts the names ``'dominance'``, ``'unweighted'`` and
  ``'optimized'`` besides ``0``, ``1`` and ``2``, and rejects anything else in
  the classifier, ``FitRuleBase`` and ``MasterRuleBase``
- ``explainable_predict`` returns an ``ExplainedPrediction`` named tuple with
  the fields ``prediction``, ``winning_rule``, ``association_degree`` and
  ``confidence_interval``; it still unpacks as a four-tuple
- **Conformal prediction uses the fitted labels**: calibration encodes them
  through ``classes_``, and prediction sets, p-values, rule contributions,
  calibration info and coverage reports are keyed by label
- ``RuleMineClassifier`` passes its ``nAnts`` to the inner classifier
- The ``runner`` parameter documents that threads disable the fit-local
  caches, so serial fits are usually faster
- **Rule mining**: the itemset search prunes with the Apriori property
  (min t-norm support never grows when an item is added) and the confidence
  and lift pruning computes the memberships once per variable. The candidate
  rules, their order and the pruned rule bases are identical
- **Packaging**: metadata moved to ``pyproject.toml`` with
  ``requires-python >= 3.10``, the AGPL license, and classifiers for Python
  3.10 to 3.13; ``setup.py`` only builds the optional native FERL extension.
  CI tests Python 3.10 to 3.13 and runs the EvoX backend tests on CPU
- **Import time**: matplotlib is imported when a plot is drawn, not when the
  package is imported
- **Warnings and errors**: the classifier reports the backend fallback,
  antecedent clamping and unsupported checkpoints with ``warnings.warn``
  instead of printing; incoherent interval fuzzy sets, missing dominance
  scores, empty rule lists and temporal sets without a fixed time raise
  ``ValueError`` instead of ``AssertionError``; ``FuzzyEvaluator.get_metric``
  raises instead of returning an error string
- **Names**: ``MasterRuleBase.compute_firing_strengths`` and
  ``BaseFuzzyRulesClassifier.reparametrize_loss`` are the spelled names;
  the former misspellings remain as deprecated aliases
- **Docs**: the duplicate Getting Started page was removed, the step-by-step
  pages form a Tutorial section, the multiprocessing advice was replaced by
  what speeds up a fit, and the README points at the documentation site
- **Package layout**: the package now lives in ``ex_fuzzy/`` at the
  repository root instead of ``ex_fuzzy/ex_fuzzy/``, and the outer re-export
  shim is gone. Modules import each other with relative imports only, without
  ``try/except ImportError`` fallbacks, and the tests, benchmarks and demos
  import through the package. ``FUZZY_SETS`` uses the default enum equality
  and hashing again, since every module now exists once per process.
  Reinstall with ``pip install -e .`` after updating a checkout
- **Type-1 rule-base inference** computes the centroid of every sample with
  one matrix-vector product instead of a per-sample loop. Outputs agree with
  the former computation to about 1e-12 relative
- **BaseFuzzyRulesClassifier is a scikit-learn estimator**: the constructor
  keeps every argument under its own name, so ``get_params``, ``clone``,
  ``repr``, ``cross_val_score`` and ``Pipeline`` work. ``fit`` returns the
  classifier and sets ``classes_`` and ``n_features_in_``. Labels are encoded
  as consequent indexes for the search and ``predict`` returns the labels the
  classifier was fitted with, so ``score`` works with string labels and
  integer labels need not be ``0..n_classes-1``. Samples with no firing rule
  predict ``-1`` for numeric labels and ``'Unknown'`` otherwise. Classifiers
  built from precomputed rules still predict consequent indexes. The
  ``backend`` parameter also accepts a backend instance
- **Prediction computes memberships and firing once**: a ``MasterRuleBase``
  evaluates the antecedent memberships once for all its rule bases instead of
  once per rule base, and the winning-rule prediction no longer computes the
  firing strengths twice. Predictions are unchanged; the winning-rule
  predictions of a rule base are now integer arrays
- **Rule evaluation computes firing once**: the ``evalRuleBase`` weight,
  accuracy and metric methods share one firing computation per call instead
  of recomputing it for support, confidence and dominance. Results are
  unchanged
- **Rule identity**: ``RuleSimple`` equality and hashing now depend on the
  antecedents, consequent and modifiers only, not on the score, weight or
  accuracy attached later. Rule-base construction therefore removes rules
  with equal antecedents even when their weights differ, keeping the first
  one. This changes ``ds_mode=2`` searches whose candidates repeat an
  antecedent pattern in one class; the array evaluator applies the same rule
- **RuleMineClassifier and RuleFineTuneClassifier are scikit-learn
  estimators**: constructor arguments are stored under their own names and the
  inner classifiers are built when ``fit`` is called, so ``clone`` and
  cross-validation work. ``fit`` sets ``classes_`` and ``n_features_in_``, and
  ``predict`` returns the fitted labels. The ``fl_classifier``,
  ``fl_classifier1`` and ``fl_classifier2`` attributes remain available after
  ``fit``
- **ConformalFuzzyClassifier** takes the wrapped classifier as ``estimator``
  (``clf_or_nRules`` is still accepted), which ``get_params`` and ``clone``
  see; ``clf`` remains as an alias. ``fit`` now also fits a wrapped classifier
  that has not been fitted yet
- **TemporalFuzzyRulesClassifier** gained ``predict(X, time_moments)``,
  and its ``fit`` returns the classifier

Fixed
-----
- ``FERL`` failed to predict string labels, and could have truncated labels
  longer than the root's, because its prediction arrays were typed by the
  first label; they now take the dtype of ``classes_``
- With optimized partitions, numerical columns of a mixed DataFrame (as an
  imputer returns it) got a domain of 0 to their number of distinct values
  instead of their minimum and maximum
- The pattern stability report printed a fraction of the trials as a
  percentage
- Conformal prediction scored test samples with the membership nonconformity
  whatever ``score_type`` was calibrated with, so the ``entropy`` sets did not
  reach their coverage; prediction now uses the calibrated score type
- Missing or infinite feature values were silently assigned class 0, because
  NaN firing strengths made ``argmax`` pick the first rule, and gave NaN
  probabilities. ``fit`` and the prediction methods now reject them with a
  ``ValueError`` naming the columns
- Conformal calibration crashed with string labels and mis-indexed integer
  labels that do not start at 0
- Categorical fuzzy sets now define ``domain`` and ``membership_parameters``
  as ``None``, so ``fuzzyVariable.domain()`` no longer raises for a
  categorical variable, and membership computation no longer relies on a
  swallowed exception to skip the domain clipping
- ``load_fuzzy_rules`` parses the ``IF``, ``IS``, ``AND`` and ``WITH``
  keywords as whole words, so variable and label names containing them (for
  example DISTANCE or WITHIN) load correctly, and rule text without
  ``Rules for`` headers loads as a single rule base instead of failing
- ``multiclass_mine_rulebase`` pruned rules by comparing the labels with the
  rule base indexes, which failed for string labels and silently mismatched
  integer labels that do not start at 0; the labels are now encoded in the
  order the rule bases are built
- ``RuleMineClassifier`` mined its candidate rules on freshly built
  partitions and ignored the ``linguistic_variables`` it was given; it now
  mines on the partitions it predicts with
- ``BaseFuzzyRulesClassifier.score`` returned 0 for string labels because
  ``predict`` returned class indexes
- General Type-2 rule bases with ``ds_mode=2`` failed to predict because the
  rule weights were not broadcast over the interval axis

[3.1.0] - 2026-09-15
====================

Added
-----
- **EvoX GPU classification fitness**: On a CUDA device the EvoX backend can
  score whole generations of the built-in Type-1 classification objective with
  an exact PyTorch implementation, for fixed or optimized partitions. Each fit
  checks it against the CPU on a few candidates of its first generation and
  then uses it only where it measures faster, so results are unchanged

Changed
-------
- **EvoX classification speed**: EvoX fits use the fit-local fitness and firing
  caches and population batching, and score chromosomes repeated within a
  generation once. Results are unchanged
- **Final model evaluation**: Classification fits reuse the selected fuzzy
  memberships and firing strengths while calculating rule weights, pruning,
  and final metrics. The temporary arrays are released before resampling or
  fit return, and the final model is unchanged
- The fitness cache holds four populations of chromosomes (at least 256)
- **pymoo is imported only when used**: importing Ex-Fuzzy and EvoX fits no
  longer import pymoo. ``FitRuleBase``, ``FitRuleBaseRegression`` and
  ``ExploreRuleBases`` no longer subclass pymoo's ``Problem``; the PyMoo backend
  and the temporal classifier wrap them when they run. To pass one to pymoo
  directly, wrap it with ``evolutionary_backends.as_pymoo_problem``

Fixed
-----
- The batched population evaluator added the ``alpha`` size penalty when every
  surviving rule scored exactly the tolerance; the reference adds none
- Pattern stability usage charts show "No variable usage" instead of failing
  when no variable is used

Removed
-------
- The unused NetworkX rule-graph visualization and ``viz`` installation extra.
  Text/LaTeX rule output and fuzzy-partition plotting remain available.

[3.0.0] - 2026-09-14
====================

Added
-----
- **FERL**: Native Fast Evidential Rule Learning with compact or learned fuzzy
  splits, soft rule aggregation, Dempster--Shafer belief/plausibility,
  ignorance, prediction sets, missing-feature masks, and MDLP partitioning
- **FERL Demo and Documentation**: Runnable Iris example, user guide, and API
  reference
- **DeepFERL**: Deep evidential rule trees grown recursively with weighted-Gini
  learned soft splits and a leaves-only soft vote, with bounded-support
  out-of-distribution handling, missing-feature masks, and the same evidential
  outputs as FERL. Ports ``LearnedFuzzyTree`` (FERL-deep) from
  ``fuzzy_greedy_tree`` and reproduces its trees and predictions
- **FERL evidence**: The ``"mixture"`` combination rule, now shared with
  DeepFERL through a common evidence module
- **FuzzyRulesClassifier**: Rebuilt as a FARC-HD-style fuzzy association rule
  classifier. It caps features by relevance, mines candidate rules on fixed
  partitions, prescreens them by covering subgroup discovery, and selects a
  compact certainty-factor-weighted rule base with a vectorized genetic
  algorithm. It is a proper scikit-learn estimator; the earlier constructor
  and ``fit`` arguments still work. Rules combine additively or
  sufficiently (``rule_mode``), as in Ex-Fuzzy regression. Rules with four
  or five conditions are mined with Apriori-style support pruning, which keeps
  the same candidates as exhaustive enumeration
- **Fuzzy Regression**: Scikit-learn-compatible Type-1 rule learning for
  continuous targets with crisp Takagi-Sugeno and fuzzy Mamdani consequents
- **GPU-Accelerated Regression**: EvoX/PyTorch population evaluation for both
  regression consequent types and additive or sufficient rule modes
- **Regression Runtime Metadata**: Fitted estimators expose ``backend_``,
  ``optimization_device_``, ``gpu_accelerated_``, and generation status
- **EvoX Backend Support**: GPU-accelerated evolutionary optimization using EvoX and PyTorch
- **Automatic Memory Management**: Batch processing for large datasets to prevent out-of-memory errors
- **Performance Improvements**: 2-10x speedup for large datasets with GPU acceleration
- **Backend Selection**: Easy switching between PyMoo (CPU) and EvoX (GPU) backends
- Comprehensive test suite with 100% statement and branch coverage
- Modern documentation website with PyData theme
- Interactive examples with Jupyter notebooks
- GitHub Actions CI/CD pipeline
- Type hints throughout the codebase
- Performance benchmarking suite

Changed
-------
- **Fuzzy Tree Learning**: The experimental prototype implementations were
  replaced by the public :class:`ex_fuzzy.FERL` estimator
- **FERL validation**: ``split_mode="learned"`` with ``target_metric="purity"``
  now raises ``ValueError`` instead of silently ignoring the learned splits, and
  an unknown ``target_metric`` is rejected
- **FERL evidence**: An unknown ``rule`` in ``predict_ds`` and related methods
  now raises ``ValueError`` instead of silently using Dempster's rule
- **Rule mining**: ``rule_mining`` accepts NumPy arrays as well as DataFrames,
  reading columns by position, so ``RuleMineClassifier`` no longer requires a
  DataFrame
- **RuleFineTuneClassifier**: Builds partitions before mining when none are
  given, and predicts with its second-stage model; both steps previously
  failed. ``fit`` returns the estimator for all rule-mining classifiers
- **Evolutionary Optimization**: Vectorized fitness evaluation for significant speedups
- **Memory Efficiency**: Automatic batching prevents memory overflow on large datasets
- **GPU Utilization**: Seamless GPU/CPU switching based on hardware availability
- Improved API consistency across all modules
- Better error messages and exception handling
- Enhanced visualization capabilities
- Optimized memory usage for large datasets

Fixed
-----
- Unknown classification consequents no longer cause invalid one-hot indices
  during CUDA population evaluation
- Bug in fuzzy set membership calculation
- Memory leak in evolutionary optimization
- Incorrect rule dominance score calculation
- Threading issues in parallel processing

Deprecated
----------
- Old maintenance module (mnt.*) - will be removed in v2.0
- Legacy configuration format - use new YAML format

[1.0.0] - 2023-12-15
====================

Added
-----
- Complete fuzzy logic inference system
- Evolutionary optimization for rule discovery
- Pattern stability analysis tools
- Comprehensive visualization suite
- Type-1 and Type-2 fuzzy set support
- Multi-objective optimization capabilities
- Rule mining and analysis tools
- Model persistence and serialization

Changed
-------
- Complete API redesign for better usability
- Improved performance with vectorized operations
- Enhanced documentation and examples
- Better integration with scikit-learn

Fixed
-----
- Various numerical stability issues
- Compatibility with newer Python versions
- Edge cases in fuzzy set operations

[0.9.0] - 2023-06-20
====================

Added
-----
- Initial pattern stability analysis
- Basic visualization tools
- Evolutionary algorithm optimization
- Type-1 fuzzy sets implementation

Changed
-------
- Refactored core fuzzy logic engine
- Improved rule representation
- Better handling of categorical variables

Fixed
-----
- Issues with rule evaluation
- Memory usage optimization
- Threading synchronization

[0.8.0] - 2023-03-15
====================

Added
-----
- Basic fuzzy classification system
- Rule-based inference engine
- Simple optimization algorithms
- Core fuzzy set operations

Changed
-------
- Initial stable API design
- Basic documentation structure

[0.7.0] - 2023-01-10
====================

Added
-----
- Initial release
- Basic fuzzy logic capabilities
- Simple rule representation
- Experimental optimization

Migration Guides
================

Migrating from 0.9.x to 1.0.0
-----------------------------

**API Changes:**

.. code-block:: python

   # Old way (0.9.x)
   from ex_fuzzy import FuzzyClassifier
   classifier = FuzzyClassifier(rules=10, antecedents=4)
   
   # New way (1.0.x)
   from ex_fuzzy.evolutionary_fit import BaseFuzzyRulesClassifier
   classifier = BaseFuzzyRulesClassifier(nRules=10, nAnts=4)

**Configuration Changes:**

.. code-block:: python

   # Old way (0.9.x)
   classifier.set_config('tolerance', 0.1)
   
   # New way (1.0.x)
   classifier = BaseFuzzyRulesClassifier(tolerance=0.1)

**Visualization Changes:**

.. code-block:: python

   # Old way (0.9.x)
   classifier.plot_rules()
   
   # New way (1.0.x)
   from ex_fuzzy.eval_tools import FuzzyEvaluator
   evaluator = FuzzyEvaluator(classifier)
   evaluator.eval_fuzzy_model(X_train, y_train, X_test, y_test, plot_rules=True)

Breaking Changes
================

Version 1.0.0
-------------

- **Removed** deprecated `mnt` module
- **Changed** main classifier import path
- **Renamed** several configuration parameters
- **Modified** visualization API for consistency

Version 0.9.0
-------------

- **Changed** rule representation format
- **Removed** experimental features
- **Updated** optimization algorithm interface

Notable Improvements
====================

Performance Improvements
------------------------

**Version 1.0.0:**
- 40% faster rule evaluation
- 60% reduction in memory usage
- 3x improvement in optimization speed
- Better scaling for large datasets

**Version 0.9.0:**
- 25% faster fuzzy set operations
- Improved numerical stability
- Better caching mechanisms

Documentation Improvements
--------------------------

**Version 1.0.0:**
- Complete documentation overhaul
- Interactive examples and tutorials
- Comprehensive API reference
- Best practices guide

**Version 0.9.0:**
- Added user guide
- Basic examples and tutorials
- API documentation improvements

Acknowledgments
===============

We thank all contributors who made these releases possible:

**Version 1.0.0 Contributors:**
- Javier Fumanal Idocin - Lead developer
- Community contributors - Bug reports and feature requests
- Beta testers - Early feedback and testing

**Version 0.9.0 Contributors:**
- Initial development team
- Academic collaborators
- Open source community
