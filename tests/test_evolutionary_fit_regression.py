"""Tests for the vectorized Type-1 fuzzy regression optimizer."""

import builtins
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_regression
from sklearn.exceptions import NotFittedError
from sklearn.metrics import r2_score


from ex_fuzzy import evolutionary_fit_regression as evr
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules
from ex_fuzzy import utils


def _partitions(X):
    return utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)


def _unequal_partitions():
    feature_0 = fs.fuzzyVariable(
        "x0",
        [
            fs.FS("low", [0.0, 0.0, 0.3, 0.7], [0.0, 1.0]),
            fs.FS("high", [0.3, 0.7, 1.0, 1.0], [0.0, 1.0]),
        ],
    )
    feature_1 = fs.fuzzyVariable(
        "x1",
        [
            fs.FS("low", [0.0, 0.0, 0.2, 0.5], [0.0, 1.0]),
            fs.FS("medium", [0.2, 0.4, 0.6, 0.8], [0.0, 1.0]),
            fs.FS("high", [0.5, 0.8, 1.0, 1.0], [0.0, 1.0]),
        ],
    )
    return [feature_0, feature_1]


class TestFastPredictionEquivalence:
    def test_decoded_rulebase_matches_fast_path_with_duplicate_rules(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6]])
        y = np.array([0.0, 5.0, 10.0])
        problem = evr.FitRuleBaseRegression(X, y, 3, 1, _partitions(X))

        # The first two rules deliberately have identical antecedents but distinct
        # consequents. They must remain separate because their repeated firing
        # changes the group's weight relative to the third rule.
        chromosome = np.array([0, 0, 1, 0, 0, 2, 0, 100, 50])
        fast = problem._fast_predict(chromosome)
        decoded = problem._construct_ruleBase(chromosome)

        assert len(decoded) == 3
        np.testing.assert_allclose(decoded.predict(X), fast, rtol=1e-12, atol=1e-12)

    def test_decoded_rulebase_matches_repeated_feature_and_invalid_term_semantics(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6], [0.7, 0.1]])
        y = np.array([-2.0, 0.0, 4.0, 3.0])
        problem = evr.FitRuleBaseRegression(X, y, 2, 2, _unequal_partitions())

        # Rule 0 selects feature 0 twice; the last slot wins. Rule 1 includes a
        # term that is invalid for feature 0, which is consistently treated as
        # don't-care by both paths.
        chromosome = np.array([0, 0, 1, 0, 0, 1, 1, 2, 20, 80])
        fast = problem._fast_predict(chromosome)
        decoded = problem._construct_ruleBase(chromosome)

        np.testing.assert_allclose(decoded.predict(X), fast, rtol=1e-12, atol=1e-12)

    def test_all_dont_care_uses_mean_fallback_in_both_paths(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6]])
        y = np.array([1.0, 4.0, 10.0])
        problem = evr.FitRuleBaseRegression(X, y, 2, 1, _partitions(X))
        chromosome = np.array([0, 1, -1, -1, 0, 100])

        decoded = problem._construct_ruleBase(chromosome)
        expected = np.full(X.shape[0], np.mean(y))
        assert len(decoded) == 0
        np.testing.assert_allclose(problem._fast_predict(chromosome), expected)
        np.testing.assert_allclose(decoded.predict(X), expected)

    def test_population_objective_is_negative_full_training_r2(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6]])
        y = np.array([0.0, 5.0, 10.0])
        problem = evr.FitRuleBaseRegression(X, y, 2, 1, _partitions(X))
        chromosome = np.array([0, 1, 0, 2, 10, 90])
        prediction = problem._fast_predict(chromosome)
        output = {}

        problem._evaluate(chromosome[None, :], output)

        assert output["F"].shape == (1, 1)
        assert output["F"][0, 0] == pytest.approx(-r2_score(y, prediction))

    def test_random_valid_chromosomes_match_decoded_predictions(self):
        rng = np.random.default_rng(19)
        X = rng.uniform(0.0, 1.0, size=(25, 3))
        y = 3.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
        problem = evr.FitRuleBaseRegression(X, y, 6, 3, _partitions(X))

        for _ in range(40):
            chromosome = rng.integers(problem.xl, problem.xu + 1)
            fast = problem._fast_predict(chromosome)
            decoded = problem._construct_ruleBase(chromosome).predict(X)
            np.testing.assert_allclose(decoded, fast, rtol=1e-12, atol=1e-12)


class TestTorchPopulationEvaluation:
    def test_output_sets_with_vertical_edges_stay_defined_for_targets_in_the_thousands(self):
        """In float32, d + 1e-4 == d from |y| of about 2,048: the output curves divided by zero."""
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(5)
        X = rng.uniform(-1.0, 1.0, size=(40, 3))
        y = 6000.0 + 1500.0 * X[:, 0] - 800.0 * X[:, 1]
        problem = evr.FitRuleBaseRegression(X, y, nRules=6, nAnts=2, linguistic_variables=_partitions(X),
                                            consequent_type="fuzzy", tolerance=0.05)
        population = rng.integers(problem.xl, problem.xu + 1, size=(12, problem.n_var))
        universe = torch.linspace(float(y.min()), float(y.max()), 101)
        curves = problem._torch_output_curves(torch.as_tensor(population), universe, torch)
        assert torch.isfinite(curves).all()
        expected = {}
        problem._evaluate(population, expected)
        found = problem._evaluate_torch_population(population, device="cpu")
        assert np.isfinite(found.numpy()).all()
        np.testing.assert_allclose(found.numpy(), expected["F"].reshape(-1), rtol=1e-4, atol=1e-3)

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    @pytest.mark.parametrize("rule_mode", ["additive", "sufficient"])
    def test_torch_objective_matches_numpy_with_forced_chunks(
        self, consequent_type, rule_mode
    ):
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(123)
        X = rng.uniform(-1.0, 1.0, size=(29, 4))
        y = 3.0 * X[:, 0] - 2.0 * X[:, 2] + 0.5
        problem = evr.FitRuleBaseRegression(
            X,
            y,
            nRules=7,
            nAnts=3,
            linguistic_variables=_partitions(X),
            consequent_type=consequent_type,
            rule_mode=rule_mode,
            tolerance=0.05,
        )
        population = rng.integers(
            problem.xl, problem.xu + 1, size=(9, problem.n_var)
        )
        numpy_output = {}
        problem._evaluate(population, numpy_output)

        torch_output = problem._evaluate_torch_population(
            population,
            device="cpu",
            population_batch_size=3,
            sample_batch_size=7,
        )

        assert torch_output.device.type == "cpu"
        np.testing.assert_allclose(
            torch_output.numpy(),
            numpy_output["F"].reshape(-1),
            rtol=2e-5,
            atol=2e-5,
        )

    def test_cuda_objective_matches_numpy(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available")
        rng = np.random.default_rng(321)
        X = rng.uniform(0.0, 1.0, size=(31, 3))
        y = X[:, 0] - 4.0 * X[:, 2]
        problem = evr.FitRuleBaseRegression(
            X, y, 6, 2, _partitions(X), consequent_type="fuzzy"
        )
        population = rng.integers(
            problem.xl, problem.xu + 1, size=(8, problem.n_var)
        )
        numpy_output = {}
        problem._evaluate(population, numpy_output)

        cuda_output = problem._evaluate_torch_population(
            population,
            device="cuda",
            population_batch_size=2,
            sample_batch_size=11,
        )

        assert cuda_output.device.type == "cuda"
        np.testing.assert_allclose(
            cuda_output.cpu().numpy(),
            numpy_output["F"].reshape(-1),
            rtol=2e-5,
            atol=2e-5,
        )


class TestRuleBaseT1Regression:
    def test_empty_rulebase_fallback_and_rule_validation(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        linguistic_variables = _partitions(X)
        rulebase = evr.RuleBaseT1Regression(
            linguistic_variables, [], np.array([]), y_mean=1.25
        )
        np.testing.assert_allclose(rulebase.predict(X), [1.25, 1.25])
        assert rulebase.fuzzy_type() == fs.FUZZY_SETS.t1

        with pytest.raises(ValueError, match="same length"):
            evr.RuleBaseT1Regression(
                linguistic_variables, [rules.RuleSimple([0, 0])], np.array([])
            )

    def test_print_rules_includes_scalar_consequents(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        linguistic_variables = _partitions(X)
        rulebase = evr.RuleBaseT1Regression(
            linguistic_variables,
            [rules.RuleSimple([0, -1])],
            np.array([3.25]),
            y_mean=2.0,
        )
        text = rulebase.print_rules(return_rules=True)
        assert "Rule 1: IF" in text
        assert "THEN output = 3.2500" in text


class TestBaseFuzzyRulesRegressor:
    @pytest.fixture
    def dataset(self):
        return make_regression(
            n_samples=50, n_features=3, n_informative=3, noise=0.1, random_state=7
        )

    def test_fit_predict_score_and_public_metadata(self, dataset):
        X, y = dataset
        frame = pd.DataFrame(X, columns=["a", "b", "c"])
        regressor = evr.BaseFuzzyRulesRegressor(nRules=5, nAnts=2)

        returned = regressor.fit(frame, y, n_gen=2, pop_size=8, random_state=7)
        prediction = regressor.predict(frame.iloc[:6])

        assert returned is regressor
        assert prediction.shape == (6,)
        assert np.all(np.isfinite(prediction))
        assert np.isfinite(regressor.score(frame, y))
        assert regressor.n_features_in_ == 3
        assert regressor.n_ants_ == 2
        assert list(regressor.feature_names_in_) == ["a", "b", "c"]
        assert regressor.performance == regressor.performance_
        assert regressor.get_rulebase() is regressor.rule_base
        assert regressor.optimization_result_ is not None

        with pytest.raises(ValueError, match="columns must match"):
            regressor.predict(frame[["b", "a", "c"]])

    def test_estimator_is_cloneable_and_fit_does_not_mutate_nants(self):
        X = np.linspace(0.0, 1.0, 20).reshape(-1, 1)
        y = 2.0 * X[:, 0] + 1.0
        regressor = evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=4)
        cloned = clone(regressor)

        regressor.fit(X, y, n_gen=1, pop_size=6, random_state=3)

        assert cloned.get_params() == evr.BaseFuzzyRulesRegressor(
            nRules=3, nAnts=4
        ).get_params()
        assert regressor.nAnts == 4
        assert regressor.n_ants_ == 1

    def test_predict_before_fit_and_wrong_feature_count_are_rejected(self, dataset):
        X, y = dataset
        regressor = evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=2)
        with pytest.raises(NotFittedError):
            regressor.predict(X)

        regressor.fit(X, y, n_gen=1, pop_size=6, random_state=2)
        with pytest.raises(ValueError, match="expects 3"):
            regressor.predict(X[:, :2])

    def test_type2_and_mismatched_linguistic_variables_are_rejected(self, dataset):
        X, y = dataset
        with pytest.raises(ValueError, match="only Type-1"):
            evr.BaseFuzzyRulesRegressor(fuzzy_type=fs.FUZZY_SETS.t2).fit(
                X, y, n_gen=1, pop_size=4
            )

        with pytest.raises(ValueError, match="one linguistic variable per feature"):
            evr.BaseFuzzyRulesRegressor(
                linguistic_variables=_partitions(X)[:2]
            ).fit(X, y, n_gen=1, pop_size=4)

    def test_constant_target_produces_constant_finite_predictions(self):
        X = np.linspace(0.0, 1.0, 30).reshape(10, 3)
        y = np.full(10, 4.5)
        regressor = evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=2)

        regressor.fit(X, y, n_gen=1, pop_size=6, random_state=5)
        prediction = regressor.predict(X)

        np.testing.assert_allclose(prediction, y)
        assert regressor.score(X, y) == pytest.approx(1.0)

    def test_default_backend_metadata_is_pymoo(self, dataset):
        X, y = dataset
        regressor = evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=2)

        regressor.fit(X, y, n_gen=1, pop_size=6, random_state=5)

        assert regressor.backend == "pymoo"
        assert regressor.backend_ == "pymoo"
        assert regressor.optimization_device_ == "cpu"
        assert regressor.gpu_accelerated_ is False

    def test_evox_backend_trains_regressor(self, dataset):
        torch = pytest.importorskip("torch")
        try:
            __import__("evox")
        except Exception as exc:
            pytest.skip(f"EvoX cannot be imported: {exc}")
        X, y = dataset
        regressor = evr.BaseFuzzyRulesRegressor(
            nRules=5, nAnts=2, backend="evox"
        )

        regressor.fit(X, y, n_gen=2, pop_size=8, random_state=5)

        assert regressor.backend_ == "evox"
        assert regressor.optimization_device_ == (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        assert regressor.gpu_accelerated_ is torch.cuda.is_available()
        assert np.all(np.isfinite(regressor.predict(X[:5])))

    def test_unknown_backend_is_rejected(self, dataset):
        X, y = dataset
        with pytest.raises(ValueError, match="Unknown backend"):
            evr.BaseFuzzyRulesRegressor(
                nRules=3, nAnts=2, backend="not-a-backend"
            ).fit(X, y, n_gen=1, pop_size=6)


def _naive_mamdani(firing, consequent_ix, output_curves, universe, fallback):
    """Reference max-min Mamdani inference, looping exactly as the textbook states it.

    Deliberately does not share the grouping shortcut used by the library, so
    it is an independent check of that optimization.
    """
    predictions = np.zeros(firing.shape[0])
    for sample in range(firing.shape[0]):
        aggregated = np.zeros(universe.shape[0])
        for rule in range(firing.shape[1]):
            clipped = np.minimum(output_curves[consequent_ix[rule]], firing[sample, rule])
            aggregated = np.maximum(aggregated, clipped)
        mass = aggregated.sum()
        predictions[sample] = (
            (universe * aggregated).sum() / mass if mass > 1e-10 else fallback
        )
    return predictions


class TestMamdaniConsequents:
    def _problem(self, X, y, nRules=5, nAnts=2, n_output_lvs=3):
        return evr.FitRuleBaseRegression(
            X, y, nRules, nAnts, _partitions(X),
            consequent_type="fuzzy", n_output_lvs=n_output_lvs,
        )

    def test_fast_path_matches_decoded_rulebase_over_random_chromosomes(self):
        rng = np.random.default_rng(5)
        X = rng.uniform(0.0, 1.0, size=(30, 3))
        y = 2.0 * X[:, 0] - X[:, 1]
        problem = self._problem(X, y, nRules=6, nAnts=3)

        for _ in range(40):
            chromosome = rng.integers(problem.xl, problem.xu + 1)
            fast = problem._fast_predict(chromosome)
            decoded = problem._construct_ruleBase(chromosome).predict(X)
            np.testing.assert_allclose(decoded, fast, rtol=1e-12, atol=1e-12)

    def test_grouped_aggregation_matches_naive_rule_by_rule_inference(self):
        rng = np.random.default_rng(23)
        X = rng.uniform(0.0, 1.0, size=(20, 3))
        y = X[:, 0] + X[:, 2]
        problem = self._problem(X, y, nRules=7, nAnts=2, n_output_lvs=4)
        X_new = rng.uniform(-0.2, 1.2, size=(15, 3))

        for _ in range(25):
            chromosome = rng.integers(problem.xl, problem.xu + 1)
            rulebase = problem._construct_ruleBase(chromosome)
            if len(rulebase) == 0:
                continue
            firing = rulebase.compute_rule_antecedent_memberships(X_new)
            consequent_ix = np.array([int(r.consequent) for r in rulebase.rules])
            expected = _naive_mamdani(
                firing, consequent_ix, rulebase._output_curves,
                rulebase.universe, float(rulebase.y_mean),
            )
            np.testing.assert_allclose(
                rulebase.predict(X_new), expected, rtol=1e-12, atol=1e-12
            )

    def test_decoded_output_sets_are_always_ordered_trapezoids_in_target_range(self):
        rng = np.random.default_rng(31)
        X = rng.uniform(0.0, 1.0, size=(15, 2))
        y = rng.uniform(-4.0, 9.0, size=15)
        problem = self._problem(X, y, n_output_lvs=4)

        for _ in range(30):
            params = problem._decode_output_sets(rng.integers(problem.xl, problem.xu + 1))
            assert params.shape == (4, 4)
            assert np.all(np.diff(params, axis=1) >= 0)
            assert np.all(params >= y.min() - 1e-12)
            assert np.all(params <= y.max() + 1e-12)

    def test_all_dont_care_rules_fall_back_to_the_target_mean(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6]])
        y = np.array([1.0, 4.0, 10.0])
        problem = evr.FitRuleBaseRegression(
            X, y, 2, 1, _partitions(X), consequent_type="fuzzy", n_output_lvs=2
        )
        chromosome = np.concatenate([[0, 1], [-1, -1], [0, 1], np.full(8, 50)])

        decoded = problem._construct_ruleBase(chromosome)
        expected = np.full(X.shape[0], np.mean(y))
        assert len(decoded) == 0
        np.testing.assert_allclose(problem._fast_predict(chromosome), expected)
        np.testing.assert_allclose(decoded.predict(X), expected)

    def test_fit_produces_linguistic_rules_and_beats_the_mean_baseline(self):
        rng = np.random.default_rng(3)
        X = rng.uniform(0.0, 1.0, size=(120, 2))
        y = 5.0 * X[:, 0] + 2.0 * X[:, 1]
        regressor = evr.BaseFuzzyRulesRegressor(
            nRules=12, nAnts=2, consequent_type="fuzzy", n_output_lvs=4
        )

        regressor.fit(X, y, n_gen=30, pop_size=30, random_state=0)
        text = regressor.print_rules(return_rules=True)

        assert isinstance(regressor.get_rulebase(), evr.RuleBaseT1MamdaniRegression)
        assert "THEN output IS Output_" in text
        assert regressor.score(X, y) > 0.5
        assert np.all(np.isfinite(regressor.predict(X)))

    def test_invalid_mamdani_settings_are_rejected(self):
        X = np.linspace(0.0, 1.0, 30).reshape(15, 2)
        y = X[:, 0] * 3.0

        with pytest.raises(ValueError, match="consequent_type must be"):
            evr.BaseFuzzyRulesRegressor(consequent_type="mamdani").fit(
                X, y, n_gen=1, pop_size=4
            )
        with pytest.raises(ValueError, match="n_output_lvs must be"):
            evr.BaseFuzzyRulesRegressor(consequent_type="fuzzy", n_output_lvs=1).fit(
                X, y, n_gen=1, pop_size=4
            )

    def test_rulebase_rejects_a_rule_naming_a_missing_output_set(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        linguistic_variables = _partitions(X)
        output_sets = [fs.FS("Output_0", [0.0, 1.0, 2.0, 3.0], [0.0, 3.0])]

        with pytest.raises(ValueError, match="does not exist"):
            evr.RuleBaseT1MamdaniRegression(
                linguistic_variables,
                [rules.RuleSimple([0, -1], consequent=2)],
                output_sets,
                y_mean=1.5,
            )

    def test_estimator_clones_with_the_new_parameters(self):
        regressor = evr.BaseFuzzyRulesRegressor(
            nRules=4, consequent_type="fuzzy", n_output_lvs=5, n_universe_points=51
        )
        params = clone(regressor).get_params()
        assert params["consequent_type"] == "fuzzy"
        assert params["n_output_lvs"] == 5
        assert params["n_universe_points"] == 51


class TestRuleModes:
    def test_sufficient_mode_keeps_only_the_strongest_rule(self):
        firing = np.array([[0.2, 0.9, 0.5], [0.0, 0.0, 0.0], [0.7, 0.1, 0.7]])

        additive = evr._apply_rule_mode(firing, "additive", 0.0)
        sufficient = evr._apply_rule_mode(firing, "sufficient", 0.0)

        np.testing.assert_allclose(additive, firing)
        # Ties resolve to the first index, matching numpy argmax.
        np.testing.assert_allclose(
            sufficient, [[0.0, 0.9, 0.0], [0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]
        )

    def test_tolerance_silences_rules_that_are_too_weak(self):
        firing = np.array([[0.05, 0.02], [0.4, 0.1]])

        result = evr._apply_rule_mode(firing, "sufficient", 0.1)

        np.testing.assert_allclose(result, [[0.0, 0.0], [0.4, 0.0]])

        empty = np.empty((2, 0))
        assert evr._apply_rule_mode(empty, "sufficient", 0.1) is empty

    def test_crisp_sufficient_predictions_come_from_a_single_consequent(self):
        rng = np.random.default_rng(8)
        X = rng.uniform(0.0, 1.0, size=(40, 2))
        y = 3.0 * X[:, 0]
        regressor = evr.BaseFuzzyRulesRegressor(
            nRules=6, nAnts=2, rule_mode="sufficient", tolerance=0.0
        )

        regressor.fit(X, y, n_gen=10, pop_size=10, random_state=1)
        prediction = regressor.predict(X)

        allowed = set(np.round(regressor.rule_base.scalar_consequents, 9))
        allowed.add(round(float(regressor.y_mean_), 9))
        assert set(np.round(prediction, 9)) <= allowed

    def test_weak_firing_falls_back_to_the_target_mean(self):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        linguistic_variables = _partitions(X)
        rulebase = evr.RuleBaseT1Regression(
            linguistic_variables,
            [rules.RuleSimple([0, -1])],
            np.array([9.0]),
            y_mean=2.0,
            rule_mode="sufficient",
            tolerance=1.1,  # above any possible membership, so nothing can fire
        )
        np.testing.assert_allclose(rulebase.predict(X), [2.0, 2.0])

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    def test_fast_path_matches_decoded_rulebase_in_sufficient_mode(self, consequent_type):
        rng = np.random.default_rng(12)
        X = rng.uniform(0.0, 1.0, size=(25, 3))
        y = X[:, 0] - 2.0 * X[:, 2]
        problem = evr.FitRuleBaseRegression(
            X, y, 5, 2, _partitions(X),
            consequent_type=consequent_type, rule_mode="sufficient", tolerance=0.05,
        )

        for _ in range(30):
            chromosome = rng.integers(problem.xl, problem.xu + 1)
            fast = problem._fast_predict(chromosome)
            decoded = problem._construct_ruleBase(chromosome).predict(X)
            np.testing.assert_allclose(decoded, fast, rtol=1e-12, atol=1e-12)

    def test_invalid_rule_mode_and_tolerance_are_rejected(self):
        X = np.linspace(0.0, 1.0, 30).reshape(15, 2)
        y = X[:, 0] * 2.0

        with pytest.raises(ValueError, match="rule_mode must be"):
            evr.BaseFuzzyRulesRegressor(rule_mode="winner").fit(X, y, n_gen=1, pop_size=4)
        with pytest.raises(ValueError, match="tolerance must be non-negative"):
            evr.BaseFuzzyRulesRegressor(tolerance=-0.1).fit(X, y, n_gen=1, pop_size=4)


class TestRegressionValidationAndHelperEdges:
    @pytest.mark.parametrize(
        "value, message",
        [
            (np.array([1.0]), "two-dimensional"),
            (np.empty((0, 1)), "at least one sample"),
            (np.empty((1, 0)), "at least one sample"),
            (np.array([[np.nan]]), "finite numeric"),
        ],
    )
    def test_input_array_validation(self, value, message):
        with pytest.raises(ValueError, match=message):
            evr._as_2d_float_array(value)

    def test_target_array_validation_and_column_flattening(self):
        np.testing.assert_array_equal(
            evr._as_1d_float_array(np.array([[1.0], [2.0]])), [1.0, 2.0]
        )
        invalid = [
            (np.array([[1.0, 2.0]]), None, "one-dimensional"),
            (np.array([]), None, "at least one target"),
            (np.array([1.0]), 2, "inconsistent sample counts"),
            (np.array([np.inf]), None, "finite numeric"),
        ]
        for target, expected_samples, message in invalid:
            with pytest.raises(ValueError, match=message):
                evr._as_1d_float_array(target, expected_samples=expected_samples)

    def test_linguistic_variable_validation(self):
        class Variable:
            def __init__(self, names, fuzzy_type):
                self._names = names
                self._fuzzy_type = fuzzy_type

            def linguistic_variable_names(self):
                return self._names

            def fuzzy_type(self):
                return self._fuzzy_type

        with pytest.raises(ValueError, match="At least one"):
            evr._validate_linguistic_variables([], 0)
        with pytest.raises(ValueError, match="got 0"):
            evr._validate_linguistic_variables(None, 1)
        with pytest.raises(ValueError, match="contains no fuzzy sets"):
            evr._validate_linguistic_variables([Variable([], fs.FUZZY_SETS.t1)], 1)
        with pytest.raises(ValueError, match="only Type-1"):
            evr._validate_linguistic_variables([Variable(["set"], fs.FUZZY_SETS.t2)], 1)

    def test_rulebase_protocol_validation_modifiers_and_printing(self, capsys):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        partitions = _partitions(X)
        with pytest.raises(ValueError, match="antecedents; expected"):
            evr.RuleBaseT1Regression(
                partitions, [rules.RuleSimple([0])], np.array([1.0])
            )
        with pytest.raises(ValueError, match="invalid term index"):
            evr.RuleBaseT1Regression(
                partitions, [rules.RuleSimple([99, -1])], np.array([1.0])
            )
        with pytest.raises(ValueError, match="one-dimensional"):
            evr.RuleBaseT1Regression(partitions, [], np.empty((0, 1)))
        with pytest.raises(ValueError, match="finite values"):
            evr.RuleBaseT1Regression(
                partitions, [rules.RuleSimple([0, -1])], np.array([np.nan])
            )

        inactive = rules.RuleSimple([-1, -1])
        modified = rules.RuleSimple([0, -1], modifiers=np.array([2.0, -1.0]))
        rulebase = evr.RuleBaseT1Regression(
            partitions, [inactive, modified], np.array([1.0, 2.0])
        )
        cached = rulebase.compute_antecedents_memberships(X)
        firing = rulebase.compute_rule_antecedent_memberships(X, cached)
        assert np.all(firing[:, 0] == 0.0)
        np.testing.assert_allclose(firing[:, 1], cached[0][0] ** 2)
        with pytest.raises(ValueError, match="one entry per feature"):
            rulebase.compute_rule_antecedent_memberships(X, cached[:1])
        assert rulebase.get_rules() == [inactive, modified]
        assert rulebase[1] is modified
        assert list(rulebase) == [inactive, modified]

        assert rulebase.print_rules() is None
        assert "THEN output" in capsys.readouterr().out

    def test_mamdani_constructor_universe_and_print_edges(self, capsys):
        X = np.array([[0.1, 0.2], [0.4, 0.8]])
        partitions = _partitions(X)
        with pytest.raises(ValueError, match="At least one output"):
            evr.RuleBaseT1MamdaniRegression(partitions, [], [])

        output_set = fs.FS("same", [1.0, 1.0, 1.0, 1.0], [1.0, 1.0])
        with pytest.raises(ValueError, match="at least two"):
            evr.RuleBaseT1MamdaniRegression(
                partitions, [], [output_set], n_universe_points=1
            )
        constant = evr.RuleBaseT1MamdaniRegression(
            partitions,
            [rules.RuleSimple([0, -1], consequent=0)],
            [output_set],
        )
        np.testing.assert_array_equal(constant.universe, [1.0])
        assert constant.print_rules() is None
        assert "THEN output IS same" in capsys.readouterr().out

    def test_problem_parameter_membership_and_chromosome_validation(self):
        X = np.array([[0.0, 0.2], [0.5, 0.7], [1.0, 0.9]])
        y = np.array([0.0, 1.0, 2.0])
        partitions = _partitions(X)
        invalid = [
            ({"nRules": 0, "nAnts": 1}, "nRules"),
            ({"nRules": 1, "nAnts": 0}, "nAnts must"),
            ({"nRules": 1, "nAnts": 3}, "cannot exceed"),
            ({"nRules": 1, "nAnts": 1, "consequent_type": "other"}, "consequent_type"),
            ({"nRules": 1, "nAnts": 1, "consequent_type": "fuzzy", "n_output_lvs": 1}, "n_output_lvs"),
            ({"nRules": 1, "nAnts": 1, "consequent_type": "fuzzy", "n_universe_points": 1}, "n_universe_points"),
            ({"nRules": 1, "nAnts": 1, "y_min": 2.0, "y_max": 1.0}, "y_min"),
        ]
        for kwargs, message in invalid:
            with pytest.raises(ValueError, match=message):
                evr.FitRuleBaseRegression(X, y, linguistic_variables=partitions, **kwargs)

        class BadMembershipVariable:
            def __init__(self, memberships):
                self.memberships = memberships

            def linguistic_variable_names(self):
                return ["only"]

            def fuzzy_type(self):
                return fs.FUZZY_SETS.t1

            def compute_memberships(self, values):
                return self.memberships

        for memberships, message in [
            (np.zeros((1, 2)), "have shape"),
            (np.array([[0.0, np.nan, 1.0]]), "non-finite"),
        ]:
            bad = [BadMembershipVariable(memberships), partitions[1]]
            with pytest.raises(ValueError, match=message):
                evr.FitRuleBaseRegression(X, y, 1, 1, bad)

        problem = evr.FitRuleBaseRegression(X, y, 1, 1, partitions)
        with pytest.raises(ValueError, match="chromosome must have shape"):
            problem._rule_term_matrix(np.zeros(2))
        output = {}
        problem._evaluate(np.zeros(problem.n_var), output)
        assert output["F"].shape == (1, 1)

    def test_torch_error_shape_cache_and_constant_target_paths(self, monkeypatch):
        torch = pytest.importorskip("torch")
        X = np.array([[0.0, 0.2], [0.5, 0.7], [1.0, 0.9]])
        y = np.array([0.0, 1.0, 2.0])
        problem = evr.FitRuleBaseRegression(X, y, 2, 1, _partitions(X))

        chromosome = np.zeros(problem.n_var)
        chromosome[2:4] = -1
        terms = problem._torch_rule_terms(torch.tensor(chromosome)[None, :], torch)
        assert torch.all(terms == problem._dont_care)

        first = problem._torch_tensors(torch.device("cpu"), torch)
        assert problem._torch_tensors(torch.device("cpu"), torch) is first
        assert problem._evaluate_torch_population(
            torch.tensor(chromosome), device="cpu"
        ).shape == (1,)
        with pytest.raises(ValueError, match="population must have shape"):
            problem._evaluate_torch_population(
                torch.zeros((2, problem.n_var - 1)), device="cpu"
            )

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10_000_000, 20_000_000))
        assert all(size >= 1 for size in problem._torch_chunk_sizes(3, "cuda"))

        def no_memory_info(device):
            raise RuntimeError("unavailable")

        monkeypatch.setattr(torch.cuda, "mem_get_info", no_memory_info)
        assert all(size >= 1 for size in problem._torch_chunk_sizes(3, "cuda"))

        constant = evr.FitRuleBaseRegression(
            X, np.full(3, 4.0), 1, 1, _partitions(X)
        )
        constant_gene = np.zeros(constant.n_var)
        constant._evaluate_torch_population(constant_gene, device="cpu")
        assert constant._fitness(np.zeros(3)) == 0.0

        original_import = builtins.__import__

        def without_torch(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("missing torch")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_torch)
        with pytest.raises(ImportError, match="PyTorch is required"):
            problem._evaluate_torch_population(chromosome)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"nRules": 0}, "nRules"),
            ({"nAnts": 0}, "nAnts"),
            ({"n_linguistic_variables": 0}, "n_linguistic_variables"),
            ({"consequent_type": "fuzzy", "n_universe_points": 1}, "n_universe_points"),
        ],
    )
    def test_estimator_parameter_validation(self, kwargs, message):
        X = np.arange(12.0).reshape(6, 2)
        y = np.arange(6.0)
        with pytest.raises(ValueError, match=message):
            evr.BaseFuzzyRulesRegressor(**kwargs).fit(X, y, n_gen=1, pop_size=4)

        valid = evr.BaseFuzzyRulesRegressor(nRules=2, nAnts=1)
        with pytest.raises(ValueError, match="n_gen"):
            valid.fit(X, y, n_gen=0, pop_size=4)
        with pytest.raises(ValueError, match="pop_size"):
            valid.fit(X, y, n_gen=1, pop_size=1)

    def test_verbose_fit_and_invalid_optimizer_result(self, monkeypatch, capsys):
        X = np.linspace(0.0, 1.0, 8)[:, None]
        y = 2.0 * X[:, 0]
        verbose = evr.BaseFuzzyRulesRegressor(nRules=2, nAnts=3, verbose=True)
        verbose.fit(X, y, n_gen=1, pop_size=4, random_state=0)
        output = capsys.readouterr().out
        assert "nAnts exceeds" in output
        assert "Final:" in output

        class InvalidBackend:
            def optimize(self, **kwargs):
                return {"X": None, "F": None}

        monkeypatch.setattr(evr.ev_backends, "get_backend", lambda name: InvalidBackend())
        with pytest.raises(RuntimeError, match="did not return a valid solution"):
            evr.BaseFuzzyRulesRegressor(nRules=2, nAnts=1).fit(
                X, y, n_gen=1, pop_size=4
            )


def _antecedent_sets(rulebase):
    return [tuple(rule.antecedents) for rule in rulebase.rules]


class TestUniqueAntecedents:
    """``unique_antecedents`` keeps the first of several rules with the same antecedents."""

    X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.6]])
    Y = np.array([0.0, 5.0, 10.0])
    # Rules 0 and 1 share their antecedents (feature 0, term 0) but not their consequents.
    DUPLICATE = np.array([0, 0, 1, 0, 0, 2, 0, 100, 50])

    def _problem(self, unique, **kwargs):
        return evr.FitRuleBaseRegression(
            self.X, self.Y, 3, 1, _partitions(self.X), unique_antecedents=unique, **kwargs
        )

    def test_default_keeps_repeats_and_flag_drops_all_but_the_first(self):
        default, unique = self._problem(False), self._problem(True)

        assert len(default._construct_ruleBase(self.DUPLICATE)) == 3
        decoded = unique._construct_ruleBase(self.DUPLICATE)
        assert len(decoded) == 2
        assert len(set(_antecedent_sets(decoded))) == 2
        # The kept rule is the first one, with the first one's consequent (0), not the mean (50).
        np.testing.assert_allclose(decoded.scalar_consequents, [self.Y.min(), 5.0])
        np.testing.assert_allclose(
            unique._fast_predict(self.DUPLICATE), decoded.predict(self.X), rtol=1e-12, atol=1e-12
        )
        assert not np.array_equal(
            default._fast_predict(self.DUPLICATE), unique._fast_predict(self.DUPLICATE)
        )

    def test_objective_is_bit_identical_without_repeats(self):
        rng = np.random.default_rng(8)
        X = rng.uniform(0.0, 1.0, size=(40, 4))
        y = X[:, 0] - 2.0 * X[:, 3]
        default = evr.FitRuleBaseRegression(X, y, 4, 2, _partitions(X))
        unique = evr.FitRuleBaseRegression(X, y, 4, 2, _partitions(X), unique_antecedents=True)
        compared = 0
        while compared < 30:
            chromosome = rng.integers(default.xl, default.xu + 1)
            terms = default._rule_term_matrix(chromosome)
            if len({tuple(row) for row in terms}) < len(terms):
                continue
            first, second = {}, {}
            default._evaluate(chromosome[None, :], first)
            unique._evaluate(chromosome[None, :], second)
            assert first["F"].tobytes() == second["F"].tobytes()
            compared += 1

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    @pytest.mark.parametrize("rule_mode", ["additive", "sufficient"])
    def test_decoded_rulebase_matches_fast_path_and_has_distinct_antecedents(
        self, consequent_type, rule_mode
    ):
        rng = np.random.default_rng(14)
        X = rng.uniform(0.0, 1.0, size=(30, 2))
        y = X[:, 0] - X[:, 1]
        problem = evr.FitRuleBaseRegression(
            X, y, 8, 1, _partitions(X), consequent_type=consequent_type,
            rule_mode=rule_mode, tolerance=0.05, unique_antecedents=True,
        )
        repeated = 0
        for _ in range(60):
            chromosome = rng.integers(problem.xl, problem.xu + 1)
            decoded = problem._construct_ruleBase(chromosome)
            sets = _antecedent_sets(decoded)
            assert len(sets) == len(set(sets))
            terms = problem._rule_term_matrix(chromosome)
            active = terms[np.any(terms != problem._dont_care, axis=1)]
            repeated += len(active) - len(sets)
            np.testing.assert_allclose(
                decoded.predict(X), problem._fast_predict(chromosome), rtol=1e-12, atol=1e-12
            )
        assert repeated > 0  # the random chromosomes did contain repeats to drop

    def test_sufficient_mode_predictions_do_not_change(self):
        # Later repeats never speak in sufficient mode, so dropping them is exact.
        default = self._problem(False, rule_mode="sufficient", tolerance=0.01)
        unique = self._problem(True, rule_mode="sufficient", tolerance=0.01)
        np.testing.assert_array_equal(
            default._fast_predict(self.DUPLICATE), unique._fast_predict(self.DUPLICATE)
        )

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    @pytest.mark.parametrize("rule_mode", ["additive", "sufficient"])
    def test_torch_objective_matches_numpy(self, consequent_type, rule_mode):
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(77)
        X = rng.uniform(-1.0, 1.0, size=(29, 3))
        y = 3.0 * X[:, 0] - 2.0 * X[:, 2]
        problem = evr.FitRuleBaseRegression(
            X, y, 8, 1, _partitions(X), consequent_type=consequent_type,
            rule_mode=rule_mode, tolerance=0.05, unique_antecedents=True,
        )
        population = rng.integers(problem.xl, problem.xu + 1, size=(12, problem.n_var))
        numpy_output = {}
        problem._evaluate(population, numpy_output)

        torch_output = problem._evaluate_torch_population(
            population, device="cpu", population_batch_size=5, sample_batch_size=9
        )

        np.testing.assert_allclose(
            torch_output.numpy(), numpy_output["F"].reshape(-1), rtol=2e-5, atol=2e-5
        )

    def test_estimator_parameter_validation_and_clone(self):
        X = np.arange(12.0).reshape(6, 2)
        with pytest.raises(ValueError, match="unique_antecedents"):
            evr.BaseFuzzyRulesRegressor(nRules=2, nAnts=1, unique_antecedents="yes").fit(
                X, np.arange(6.0), n_gen=1, pop_size=4
            )
        regressor = evr.BaseFuzzyRulesRegressor(unique_antecedents=True)
        assert evr.BaseFuzzyRulesRegressor().unique_antecedents is False
        assert clone(regressor).unique_antecedents is True

    @pytest.mark.parametrize("rule_mode", ["additive", "sufficient"])
    def test_fitted_model_has_distinct_antecedents_and_exact_performance(self, rule_mode):
        # Two features with three terms each and 12 rule slots: repeats are very likely without the flag.
        rng = np.random.default_rng(2)
        X = rng.uniform(0.0, 1.0, size=(150, 2))
        y = np.sin(3.0 * X[:, 0]) + X[:, 1]
        regressor = evr.BaseFuzzyRulesRegressor(
            nRules=12, nAnts=1, rule_mode=rule_mode, tolerance=0.02, unique_antecedents=True
        ).fit(X, y, n_gen=15, pop_size=20, random_state=0)

        sets = _antecedent_sets(regressor.get_rulebase())
        assert len(sets) == len(set(sets))
        assert regressor.performance_ == pytest.approx(r2_score(y, regressor.predict(X)), abs=1e-12)


def _slow_firing(problem, chromosome):
    """Firing strengths and active mask of one chromosome, rule by rule, from the stated chromosome semantics."""
    genes = np.rint(chromosome).astype(int)
    n_rules, n_ants, n_features = problem.nRules, problem.nAnts, problem.X.shape[1]
    features = np.clip(genes[: n_rules * n_ants], 0, n_features - 1).reshape(n_rules, n_ants)
    terms = genes[n_rules * n_ants : 2 * n_rules * n_ants].reshape(n_rules, n_ants)
    memberships = [np.asarray(v.compute_memberships(problem.X[:, j])) for j, v in enumerate(problem.lvs)]
    firing = np.zeros((problem.X.shape[0], n_rules))
    chosen_by_rule = []
    for rule in range(n_rules):
        chosen = {}
        for slot in range(n_ants):  # an invalid slot writes nothing, the last valid slot of a feature wins
            feature, term = features[rule, slot], terms[rule, slot]
            if 0 <= term < problem.n_lv[feature]:
                chosen[feature] = term
        chosen_by_rule.append(tuple(sorted(chosen.items())))
        if chosen:
            column = np.ones(problem.X.shape[0])
            for feature, term in sorted(chosen.items()):  # increasing feature order, as np.prod does
                column = column * memberships[feature][term]
            firing[:, rule] = column
    active = np.array([bool(chosen) for chosen in chosen_by_rule])
    if problem.unique_antecedents:
        seen = set()
        for rule, chosen in enumerate(chosen_by_rule):
            active[rule] &= chosen not in seen
            seen.add(chosen)
        firing[:, ~active] = 0.0
    return firing, active


def _slow_crisp_prediction(problem, chromosome):
    """The crisp prediction, with every sum and product spelled out: rule columns added left to right."""
    genes = np.rint(chromosome).astype(int)
    firing, active = _slow_firing(problem, genes)
    consequents = problem._decode_consequents(genes)
    if problem.rule_mode == "sufficient":
        weights = np.zeros_like(firing)
        for sample in range(firing.shape[0]):
            winner = int(np.argmax(firing[sample]))  # the first strongest rule
            if firing[sample, winner] > problem.tolerance:
                weights[sample, winner] = firing[sample, winner]
        firing = weights
    total = firing[:, 0].copy()
    for rule in range(1, firing.shape[1]):
        total = total + firing[:, rule]
    prediction = np.full(firing.shape[0], problem.y_mean)
    covered = total > 1e-10
    if covered.any():
        weighted = np.ascontiguousarray(firing)[covered] @ consequents
        low, high = consequents[active].min(), consequents[active].max()
        prediction[covered] = np.clip(weighted / total[covered], low, high)
    return prediction


class TestSearchObjectiveAgainstSlowReference:
    """The vectorized objective equals a spelled-out computation bit for bit (the layouts and orders count)."""

    @staticmethod
    def _problem(n, n_features, n_rules=30, n_ants=4, **kwargs):
        rng = np.random.default_rng(100 + n + n_features)
        X = rng.uniform(size=(n, n_features))
        y = np.sin(3 * X[:, 0]) + X[:, -1] + 0.1 * rng.normal(size=n)
        return evr.FitRuleBaseRegression(X, y, n_rules, min(n_ants, n_features), _partitions(X), **kwargs)

    @pytest.mark.parametrize("n, n_features", [(1000, 8), (7, 3), (200, 40)])
    @pytest.mark.parametrize("unique", [False, True])
    def test_additive_crisp_prediction_is_the_slow_one(self, n, n_features, unique):
        problem = self._problem(n, n_features, unique_antecedents=unique)
        rng = np.random.default_rng(1)
        for chromosome in rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(12, problem.n_var)):
            fast = problem._fast_predict(chromosome)
            assert fast.tobytes() == _slow_crisp_prediction(problem, chromosome).tobytes()

    @pytest.mark.parametrize("tolerance", [0.0, 0.05, 0.3])
    def test_sufficient_crisp_prediction_is_the_slow_one(self, tolerance):
        problem = self._problem(300, 6, rule_mode="sufficient", tolerance=tolerance)
        rng = np.random.default_rng(2)
        for chromosome in rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(20, problem.n_var)):
            fast = problem._fast_predict(chromosome)
            assert fast.tobytes() == _slow_crisp_prediction(problem, chromosome).tobytes()

    def test_gathered_firing_is_the_transposed_buffer_of_the_slow_product(self):
        problem = self._problem(500, 5, n_rules=9, n_ants=3)
        rng = np.random.default_rng(3)
        for chromosome in rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(10, problem.n_var)):
            conditions = problem._rule_conditions(chromosome)
            firing = problem._condition_firing(conditions)
            slow, _ = _slow_firing(problem, chromosome)
            active = problem._condition_active_mask(conditions)
            assert firing.flags.f_contiguous and not firing.flags.c_contiguous
            assert firing[:, active].tobytes() == slow[:, active].tobytes()


class TestPopulationDecode:
    """Decoding and scoring a whole population gives what decoding and scoring each candidate alone gives."""

    @staticmethod
    def _problem(**kwargs):
        rng = np.random.default_rng(31)
        X = rng.uniform(size=(150, 6))
        y = np.cos(2 * X[:, 0]) + X[:, 3]
        return evr.FitRuleBaseRegression(X, y, 12, 3, _partitions(X), **kwargs)

    @staticmethod
    def _mixed_population(problem, count=24, seed=0):
        """Random chromosomes, some with few conditions per rule, some without any, some with repeated features."""
        rng = np.random.default_rng(seed)
        population = rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(count, problem.n_var))
        slots = problem.nRules * problem.nAnts
        population[0, slots : 2 * slots] = -1                                  # no active rule
        population[1, slots + 1 : 2 * slots : problem.nAnts] = -1              # one valid slot per rule at most
        population[1, slots + 2 : 2 * slots : problem.nAnts] = -1
        population[2, : slots] = 0                                             # one feature chosen in every slot
        population[3] = population[4]                                          # a repeated candidate
        return population

    @pytest.mark.parametrize("unique", [False, True])
    def test_population_decode_equals_the_decode_of_each_candidate(self, unique):
        problem = self._problem(unique_antecedents=unique)
        population = self._mixed_population(problem)
        decoded = problem._decode(problem._rounded_population(population))
        for ix, chromosome in enumerate(population):
            conditions = problem._rule_conditions(chromosome)
            width = conditions.features.shape[1]
            present = conditions.features >= 0
            alone = (np.where(present, conditions.features, 0) * problem._table_stride
                     + np.where(present, conditions.codes, problem._dont_care))
            assert decoded.widths[ix] == width
            np.testing.assert_array_equal(decoded.table_rows[ix, :width].T, alone)
            np.testing.assert_array_equal(decoded.active[ix], problem._condition_active_mask(conditions))

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    @pytest.mark.parametrize("rule_mode", ["additive", "sufficient"])
    def test_scoring_a_population_equals_scoring_each_candidate_alone(self, consequent_type, rule_mode):
        problem = self._problem(consequent_type=consequent_type, rule_mode=rule_mode, tolerance=0.1)
        population = self._mixed_population(problem, seed=5)
        whole = {}
        problem._evaluate(population, whole)
        for ix, chromosome in enumerate(population):
            alone = {}
            problem._evaluate(chromosome[None, :], alone)
            assert alone["F"].tobytes() == whole["F"][ix : ix + 1].tobytes()
            assert problem._fitness(problem._fast_predict(chromosome)) == -whole["F"][ix, 0]
        shuffled = {}
        order = np.random.default_rng(6).permutation(len(population))
        problem._evaluate(population[order], shuffled)
        assert shuffled["F"].tobytes() == whole["F"][order].tobytes()

    def test_population_shapes_and_errors_are_those_of_the_loop_over_candidates(self):
        problem = self._problem()
        out = {}
        problem._evaluate(np.zeros((0, problem.n_var)), out)
        assert out["F"].shape == (0, 1)
        problem._evaluate(np.zeros(problem.n_var), out)
        assert out["F"].shape == (1, 1)
        for wrong in (np.zeros(problem.n_var + 1), np.zeros((3, problem.n_var - 1)), np.zeros((2, 2, problem.n_var))):
            with pytest.raises(ValueError, match="chromosome must have shape"):
                problem._evaluate(wrong, {})
        with pytest.raises(ValueError, match="chromosome must have shape"):
            problem._fast_predict(np.zeros((2, problem.n_var)))


def _slow_mamdani(firing, consequent_ix, output_curves, universe, fallback):
    """Max-min Mamdani centroids with the whole samples x sets x universe block, as the module first wrote it."""
    set_firing = np.zeros((firing.shape[0], output_curves.shape[0]))
    for set_ix in range(output_curves.shape[0]):
        members = consequent_ix == set_ix
        if members.any():
            set_firing[:, set_ix] = firing[:, members].max(axis=1)
    aggregated = np.minimum(output_curves[None, :, :], set_firing[:, :, None]).max(axis=1)
    mass = aggregated.sum(axis=1)
    prediction = np.full(firing.shape[0], fallback)
    covered = mass > 1e-10
    prediction[covered] = (aggregated[covered] @ universe) / mass[covered]
    return prediction


class TestMamdaniRunningMaximum:
    """The aggregation by a running maximum over the output sets equals the block it replaced."""

    @pytest.mark.parametrize("n_samples, n_universe", [(1, 5), (50, 1), (400, 101), (3, 2)])
    def test_equals_the_block_formulation_bit_for_bit(self, n_samples, n_universe):
        rng = np.random.default_rng(n_samples + n_universe)
        universe = np.linspace(-2.0, 7.0, n_universe)
        for trial in range(30):
            n_rules, n_sets = int(rng.integers(1, 12)), int(rng.integers(2, 6))
            curves = np.clip(rng.uniform(-0.3, 1.3, size=(n_sets, n_universe)), 0.0, 1.0)
            curves[rng.random(curves.shape) < 0.3] = 0.0
            firing = rng.uniform(size=(n_samples, n_rules))
            firing[rng.random(firing.shape) < 0.5] = 0.0     # silent samples and silent rules
            if trial % 5 == 0:
                firing[:] = 0.0                              # nothing fires: every sample keeps the fallback
            if trial % 7 == 0:
                firing = np.asfortranarray(firing)           # the layout the objective hands over
            consequent_ix = rng.integers(0, n_sets, size=n_rules)
            if trial % 3 == 0:
                consequent_ix[:] = consequent_ix[0]          # sets that no rule names
            fast = evr._mamdani_defuzzify(firing, consequent_ix, curves, universe, 1.5)
            assert fast.tobytes() == _slow_mamdani(firing, consequent_ix, curves, universe, 1.5).tobytes()

    def test_no_rules_gives_the_fallback(self):
        curves = np.array([[0.0, 1.0, 0.0]])
        result = evr._mamdani_defuzzify(np.zeros((4, 0)), np.zeros(0, dtype=int), curves, np.arange(3.0), 2.5)
        np.testing.assert_array_equal(result, np.full(4, 2.5))


class TestSufficientModeWithoutTheWinnerMatrix:
    """Sufficient mode keeps the strongest rule of a sample as two vectors instead of a samples x rules matrix."""

    @pytest.mark.parametrize("layout", ["C", "F"])
    def test_product_of_a_one_winner_row_is_the_rounded_product(self, layout):
        # What the vector form rests on: a BLAS product of a row with one non-zero and exact zeros is the one
        # rounded product, whatever order the library sums in. Compared with NumPy's own matrix product here, on
        # shapes the objective meets and on awkward ones, so a BLAS that summed such rows differently fails.
        rng = np.random.default_rng(0)
        for n_rows in (1, 2, 3, 7, 8, 9, 31, 100, 1000, 5000):
            for n_rules in (1, 2, 3, 4, 5, 8, 9, 16, 17, 30, 31, 64):
                weights = np.zeros((n_rows, n_rules), order=layout)
                winner = rng.integers(0, n_rules, size=n_rows)
                peak = rng.uniform(1e-9, 1.0, size=n_rows) ** rng.integers(1, 4)
                weights[np.arange(n_rows), winner] = peak
                weights[rng.random(n_rows) < 0.2] = 0.0
                kept = weights.any(axis=1)
                consequents = rng.normal(scale=rng.choice([1e-3, 1.0, 1e5]), size=n_rules)
                consequents[rng.random(n_rules) < 0.2] = 0.0
                product = np.ascontiguousarray(weights)[kept] @ consequents
                expected = weights[np.arange(n_rows), winner][kept] * consequents[winner[kept]]
                assert product.tobytes() == expected.tobytes()

    def test_the_division_by_the_peak_is_kept(self):
        # (peak * c) / peak is not always c: the prediction must be the quotient, bit for bit.
        rng = np.random.default_rng(4)
        peak = c = None
        for _ in range(1000):
            peak, c = rng.uniform(0.01, 1.0), rng.uniform(1.0, 9.0)
            if (peak * c) / peak != c:
                break
        assert (peak * c) / peak != c
        X = np.array([[0.2], [0.7]])
        problem = evr.FitRuleBaseRegression(
            X, np.array([1.0, 9.0]), 3, 1, _partitions(X), rule_mode="sufficient", tolerance=0.0
        )
        firing = np.zeros((2, 3), order="F")                     # samples x rules, F-ordered like the objective's
        firing[0, 1] = peak
        prediction = problem._sufficient_prediction(
            firing, np.array([0.0, c, 100.0]), np.array([True, True, True])
        )
        assert prediction[0] == (peak * c) / peak != c
        assert prediction[1] == problem.y_mean

    @pytest.mark.parametrize("value", [-0.0, 0.0, 3.5])
    @pytest.mark.parametrize("n_rules", [1, 2, 3, 30])
    def test_a_constant_target_keeps_the_signs_of_the_winner_matrix(self, value, n_rules):
        # Consequents of a constant target can be -0.0, and the sign of a zero BLAS sum depends on the shape.
        rng = np.random.default_rng(n_rules)
        X = rng.uniform(size=(40, 3))
        problem = evr.FitRuleBaseRegression(
            X, np.full(40, value), n_rules, 2, _partitions(X), rule_mode="sufficient", tolerance=0.0
        )
        for chromosome in rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(10, problem.n_var)):
            assert problem._fast_predict(chromosome).tobytes() == _slow_crisp_prediction(problem, chromosome).tobytes()

    def test_samples_below_the_tolerance_or_without_a_winner_keep_the_mean(self):
        X = np.array([[0.2], [0.7], [0.4]])
        problem = evr.FitRuleBaseRegression(
            X, np.array([1.0, 9.0, 4.0]), 2, 1, _partitions(X), rule_mode="sufficient", tolerance=0.3
        )
        firing = np.asfortranarray(np.array([[0.2, 0.1], [0.0, 0.9], [0.0, 0.0]]))
        prediction = problem._sufficient_prediction(firing, np.array([2.0, 5.0]), np.array([True, True]))
        np.testing.assert_array_equal(prediction, [problem.y_mean, 5.0, problem.y_mean])

    def test_the_prediction_is_clipped_to_the_consequents_of_the_active_rules_alone(self):
        # (peak * c) / peak can land one step above or below c. The clip brings it back to c when c is the largest
        # and the smallest consequent among the active rules, also when rules that are not active hold consequents
        # beyond it: the bounds are those of the active rules.
        rng = np.random.default_rng(6)
        c = 7.3
        peak = rng.uniform(0.01, 1.0, size=4000)
        quotient = (peak * c) / peak
        assert np.any(quotient > c) and np.any(quotient < c)
        X = rng.uniform(size=(len(peak), 1))
        problem = evr.FitRuleBaseRegression(
            X, rng.uniform(1.0, 9.0, size=len(peak)), 3, 1, _partitions(X), rule_mode="sufficient", tolerance=0.0
        )
        firing = np.zeros((len(peak), 3), order="F")
        firing[:, 1] = peak
        prediction = problem._sufficient_prediction(
            firing, np.array([-50.0, c, 100.0]), np.array([False, True, False])
        )
        np.testing.assert_array_equal(prediction, np.full(len(peak), c))


class TestGenotypeMemo:
    """Chromosomes scored before, in earlier generations or earlier in the same population, are not scored again."""

    @staticmethod
    def _small_problem(**kwargs):
        rng = np.random.default_rng(12)
        X = rng.uniform(size=(60, 3))
        y = X[:, 0] - X[:, 2] + 0.1 * rng.normal(size=60)
        return evr.FitRuleBaseRegression(X, y, 3, 1, _partitions(X), **kwargs)

    def test_repeats_are_answered_from_memory_with_the_same_bytes(self, monkeypatch):
        problem = self._small_problem()
        rng = np.random.default_rng(0)
        distinct = rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(6, problem.n_var))
        population = distinct[[0, 1, 0, 2, 2, 3, 0, 4, 5, 1]]
        expected = {}
        problem._evaluate(population, expected)

        calls = []
        original = evr.FitRuleBaseRegression._fitness
        monkeypatch.setattr(evr.FitRuleBaseRegression, "_fitness",
                            lambda self, prediction: calls.append(1) or original(self, prediction))
        with problem._memo_scope(len(population)):
            first, second = {}, {}
            problem._evaluate(population, first)
            assert len(calls) == 6                                 # one per distinct chromosome
            problem._evaluate(population[::-1], second)
            assert len(calls) == 6                                 # all remembered
        assert first["F"].tobytes() == expected["F"].tobytes()
        assert second["F"].tobytes() == expected["F"][::-1].tobytes()

    def test_rounding_makes_equal_keys(self):
        problem = self._small_problem()
        gene = np.array([0, 1, 2, 0, 0, 1, 10, 20, 30], dtype=float)
        nudged = gene + np.array([0.2, -0.3, 0.1, 0.0, 0.4, -0.4, 0.3, -0.2, 0.1])
        with problem._memo_scope(2):
            out = {}
            problem._evaluate(np.array([gene, nudged]), out)
            assert len(problem._memo.entries) == 1
            assert out["F"][0, 0] == out["F"][1, 0]

    def test_memory_is_bounded_and_least_recently_used(self):
        memo = evr._GenotypeMemo(2)
        memo.put(b"a", 1.0)
        memo.put(b"b", 2.0)
        assert memo.get(b"a") == 1.0
        memo.put(b"c", 3.0)
        assert memo.get(b"b") is None and memo.get(b"a") == 1.0 and memo.get(b"c") == 3.0
        assert memo.get(b"missing") is None
        memo.put(b"zero", 0.0)
        assert memo.get(b"zero") == 0.0                            # a stored 0.0 is a hit, not a miss

    @pytest.mark.parametrize("consequent_type, rule_mode", [("crisp", "additive"), ("fuzzy", "sufficient")])
    def test_a_fit_gives_the_same_model_and_scores_less_with_the_memory(self, monkeypatch, consequent_type, rule_mode):
        rng = np.random.default_rng(3)
        X = rng.uniform(size=(80, 2))
        y = X[:, 0] ** 2 + X[:, 1]
        scored, recorded = [], []
        original_fitness = evr.FitRuleBaseRegression._fitness
        original_evaluate = evr.FitRuleBaseRegression._evaluate

        def counting(self, prediction):
            scored.append(1)
            return original_fitness(self, prediction)

        def recording(self, population, out, *args, **kwargs):
            original_evaluate(self, population, out, *args, **kwargs)
            recorded.append(np.array(out["F"]))

        monkeypatch.setattr(evr.FitRuleBaseRegression, "_fitness", counting)
        monkeypatch.setattr(evr.FitRuleBaseRegression, "_evaluate", recording)

        def fit():
            scored.clear()
            recorded.clear()
            model = evr.BaseFuzzyRulesRegressor(nRules=2, nAnts=1, consequent_type=consequent_type,
                                                rule_mode=rule_mode, tolerance=0.05)
            model.fit(X, y, n_gen=25, pop_size=16, random_state=1)
            return model, len(scored), [f.tobytes() for f in recorded], sum(len(f) for f in recorded)

        remembered = fit()
        monkeypatch.setattr(evr.FitRuleBaseRegression, "_memo_scope", contextmanager(lambda self, size: iter([self])))
        plain = fit()
        assert remembered[0].best_chromosome_.tobytes() == plain[0].best_chromosome_.tobytes()
        assert remembered[0].performance_ == plain[0].performance_
        assert remembered[2] == plain[2]                            # every population's objective values
        assert plain[1] == plain[3] == remembered[3] and remembered[1] < plain[1]

    def test_memory_is_gone_after_a_fit_and_after_an_error(self, monkeypatch):
        seen = []
        original = evr.FitRuleBaseRegression._memo_scope

        def watching(self, population_size):
            seen.append(self)
            return original(self, population_size)

        monkeypatch.setattr(evr.FitRuleBaseRegression, "_memo_scope", watching)
        X = np.random.default_rng(5).uniform(size=(40, 3))
        y = X[:, 0]
        model = evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=2).fit(X, y, n_gen=3, pop_size=6, random_state=0)
        assert seen[0]._memo is None
        assert not any(isinstance(value, evr._GenotypeMemo) for value in vars(model).values())

        calls = []
        original_decode = evr.FitRuleBaseRegression._decode

        def failing(self, rounded):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("scoring failed")
            return original_decode(self, rounded)

        monkeypatch.setattr(evr.FitRuleBaseRegression, "_decode", failing)
        with pytest.raises(RuntimeError, match="scoring failed"):
            evr.BaseFuzzyRulesRegressor(nRules=3, nAnts=2).fit(X, y, n_gen=5, pop_size=6, random_state=0)
        assert seen[1]._memo is None

    def test_the_torch_objective_does_not_use_it(self):
        torch = pytest.importorskip("torch")
        problem = self._small_problem()
        population = np.random.default_rng(7).integers(
            problem.xl.astype(int), problem.xu.astype(int) + 1, size=(5, problem.n_var)
        )
        with problem._memo_scope(5):
            problem._evaluate_torch_population(torch.as_tensor(population), device="cpu")
            assert len(problem._memo.entries) == 0


class TestRepeatedRulesFromIntegerKeys:
    """Repeated rules of a whole population are found from one integer per rule, as comparing the rules says."""

    @staticmethod
    def _slow_repeated(features, codes):
        """Rule r repeats an earlier rule when every slot (feature and code) equals that of some r' < r."""
        repeated = np.zeros(features.shape[:2], dtype=bool)
        for candidate in range(features.shape[0]):
            for rule in range(features.shape[1]):
                for earlier in range(rule):
                    if (np.array_equal(features[candidate, rule], features[candidate, earlier])
                            and np.array_equal(codes[candidate, rule], codes[candidate, earlier])):
                        repeated[candidate, rule] = True
        return repeated

    @pytest.mark.parametrize("n_features,stride,width", [(3, 4, 2), (8, 4, 4), (40, 6, 3), (2, 2, 1), (5, 3, 6)])
    def test_equals_the_pairwise_comparison_of_rules(self, n_features, stride, width):
        rng = np.random.default_rng(width)
        found = 0
        for n_rules in (1, 2, 3, 12, 30):
            # Few distinct features and codes, so rules repeat often; empty slots (-1) fill the tail of a rule.
            features = rng.integers(0, min(n_features, 3), size=(9, n_rules, width))
            codes = rng.integers(0, min(stride, 2), size=(9, n_rules, width))
            empty = rng.random(features.shape) < 0.4
            empty = np.maximum.accumulate(empty, axis=2)
            features[empty], codes[empty] = -1, -1
            keys = evr._repeated_rules_per_candidate(features, codes, stride, n_features)
            np.testing.assert_array_equal(keys, self._slow_repeated(features, codes))
            found += keys.sum()
        assert found > 0

    def test_a_rule_is_repeated_whatever_comes_between_its_copies(self):
        features = np.array([[[1, -1], [0, 2], [1, -1], [0, 2], [1, -1], [2, -1]]])
        codes = np.array([[[0, -1], [1, 0], [0, -1], [1, 0], [1, -1], [0, -1]]])
        repeated = evr._repeated_rules_per_candidate(features, codes, 3, 4)
        np.testing.assert_array_equal(repeated, [[False, False, True, True, False, False]])

    def test_the_same_code_on_another_feature_or_a_longer_rule_is_not_a_repeat(self):
        features = np.array([[[0, -1], [1, -1], [0, 1], [0, -1]]])
        codes = np.array([[[2, -1], [2, -1], [2, 0], [2, -1]]])
        repeated = evr._repeated_rules_per_candidate(features, codes, 3, 4)
        np.testing.assert_array_equal(repeated, [[False, False, False, True]])

    def test_a_population_without_candidates_or_with_one_rule(self):
        for shape in ((0, 5, 2), (4, 1, 2), (0, 1, 1)):
            features = np.full(shape, 0)
            repeated = evr._repeated_rules_per_candidate(features, features, 3, 4)
            assert repeated.shape == shape[:2] and not repeated.any()

    def test_the_row_by_row_fallback_gives_the_same_marks(self):
        # radix ** width would overflow an int64: the keys cannot be used, and each candidate is compared by rows.
        n_features, stride, width = 400, 5, 8
        rng = np.random.default_rng(0)
        features = rng.integers(0, 2, size=(6, 10, width))
        codes = rng.integers(0, 2, size=(6, 10, width))
        features[:, :, 4:], codes[:, :, 4:] = -1, -1
        assert (n_features * stride + 1) ** width >= 2 ** 62
        repeated = evr._repeated_rules_per_candidate(features, codes, stride, n_features)
        np.testing.assert_array_equal(repeated, self._slow_repeated(features, codes))
        assert repeated.any()

    def test_rules_whose_wide_keys_would_wrap_to_one_integer_are_not_repeats(self):
        # With a radix of 64 and twelve slots the power of the first slot is 2 ** 66, which is 0 in 64 bits: keys
        # left to wrap would not see the first slot, and two rules that differ only there would count as one.
        n_features, stride, width = 21, 3, 12
        radix = n_features * stride + 1
        assert radix == 64 and radix ** (width - 1) % 2 ** 64 == 0
        tail = np.arange(2, width + 1)
        features = np.array([[np.r_[0, tail], np.r_[1, tail], np.r_[0, tail]]])
        codes = np.zeros_like(features)
        repeated = evr._repeated_rules_per_candidate(features, codes, stride, n_features)
        np.testing.assert_array_equal(repeated, [[False, False, True]])

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    def test_decoded_activity_of_a_population_is_the_one_of_each_candidate(self, consequent_type):
        rng = np.random.default_rng(3)
        X = rng.uniform(size=(80, 5))
        problem = evr.FitRuleBaseRegression(
            X, X[:, 0] - X[:, 2], 14, 3, _partitions(X), consequent_type=consequent_type, unique_antecedents=True
        )
        population = rng.integers(problem.xl.astype(int), problem.xu.astype(int) + 1, size=(20, problem.n_var))
        slots = problem.nRules * problem.nAnts
        # Rules 0..6 are copies of rule 0 in half the candidates (as the search produces near its optimum).
        for candidate in range(0, 20, 2):
            for rule in range(1, 7):
                for block in (0, slots):
                    population[candidate, block + rule * problem.nAnts : block + (rule + 1) * problem.nAnts] = \
                        population[candidate, block : block + problem.nAnts]
        decoded = problem._decode(problem._rounded_population(population))
        for ix, chromosome in enumerate(population):
            conditions = problem._rule_conditions(chromosome)
            np.testing.assert_array_equal(decoded.active[ix], problem._condition_active_mask(conditions))
        assert (~decoded.active[::2]).sum() > 0


def _loop_firing(rulebase, X):
    """The firing of every rule one condition at a time: a ones array, a column per condition, ``np.prod`` of the row."""
    cached = rulebase.compute_antecedents_memberships(X)
    firing = np.zeros((X.shape[0], len(rulebase.rules)))
    for ix, rule in enumerate(rulebase.rules):
        features, terms = evr._conditions_of(rule)
        if len(features) == 0:
            continue
        membership = np.ones((X.shape[0], len(features)))
        for column, (feature, term) in enumerate(zip(features, terms)):
            membership[:, column] = cached[feature][term]
        firing[:, ix] = np.prod(membership, axis=1)
    return firing


def _random_rulebase(n_features, n_rules, max_conditions, seed, sparse=False, n_samples=300, **kwargs):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n_samples, n_features))
    partitions = _partitions(X)
    rule_list = []
    for _ in range(n_rules):
        antecedents = -np.ones(n_features, dtype=int)
        chosen = rng.choice(n_features, size=int(rng.integers(0, max_conditions + 1)), replace=False)
        antecedents[chosen] = rng.integers(0, 3, size=len(chosen))
        rule = rules.RuleSimple(antecedents.tolist())
        rule_list.append(rule.as_sparse() if sparse else rule)
    consequents = rng.uniform(0, 10, size=n_rules)
    return X, evr.RuleBaseT1Regression(partitions, rule_list, consequents, y_mean=4.0, **kwargs)


class TestPredictGathersItsFiring:
    """``predict`` multiplies the memberships it gathers from a table, as the loop over the conditions did."""

    @pytest.mark.parametrize("sparse", [False, True])
    @pytest.mark.parametrize("n_features, max_conditions", [(6, 1), (6, 3), (12, 12), (70, 60)])
    def test_firing_equals_the_product_of_each_rows_conditions_bit_for_bit(self, n_features, max_conditions, sparse):
        X, rulebase = _random_rulebase(n_features, 25, max_conditions, seed=n_features, sparse=sparse)
        firing = rulebase.compute_rule_antecedent_memberships(X)
        reference = _loop_firing(rulebase, X)
        counts = [len(evr._conditions_of(rule)[0]) for rule in rulebase.rules]
        assert len(set(counts)) > 1 or max_conditions == 1  # rules of different lengths
        assert firing.flags.c_contiguous and firing.shape == reference.shape
        assert firing.tobytes() == reference.tobytes()

    def test_rules_without_conditions_do_not_fire_whatever_comes_between_them(self):
        X, rulebase = _random_rulebase(5, 12, 4, seed=7)
        rulebase.rules[0] = rules.RuleSimple([-1] * 5)
        rulebase.rules[5] = rules.RuleSimple([-1] * 5)
        firing = rulebase.compute_rule_antecedent_memberships(X)
        assert not firing[:, [0, 5]].any()
        assert firing.tobytes() == _loop_firing(rulebase, X).tobytes()
        rulebase.rules = [rules.RuleSimple([-1] * 5)] * 3
        assert not rulebase.compute_rule_antecedent_memberships(X).any()
        assert rulebase.compute_rule_antecedent_memberships(X).shape == (X.shape[0], 3)

    def test_the_gather_is_the_product_in_the_order_of_the_conditions(self):
        # Three or more factors: a product in another order differs in the last bit for some rows.
        X, rulebase = _random_rulebase(8, 6, 8, seed=11)
        rulebase.rules = [rules.RuleSimple([0, 1, 2, 0, 1, 2, 0, 1])] * 2 + rulebase.rules
        firing = rulebase.compute_rule_antecedent_memberships(X)
        cached = rulebase.compute_antecedents_memberships(X)
        row = np.asarray(cached[0][0]) * cached[1][1] * cached[2][2] * cached[3][0] * cached[4][1] * cached[5][2]
        reverse = np.asarray(cached[5][2]) * cached[4][1] * cached[3][0] * cached[2][2] * cached[1][1] * cached[0][0]
        assert (row != reverse).any()
        np.testing.assert_array_equal(firing[:, 0], np.prod(np.stack(
            [cached[f][t] for f, t in enumerate([0, 1, 2, 0, 1, 2, 0, 1])], axis=1), axis=1))

    def test_modifiers_other_t_norms_and_supplied_memberships_keep_the_loop(self):
        X, rulebase = _random_rulebase(6, 10, 4, seed=3)
        cached = rulebase.compute_antecedents_memberships(X)
        plain = rulebase.compute_rule_antecedent_memberships(X)
        assert rulebase.compute_rule_antecedent_memberships(X, cached).tobytes() == plain.tobytes()

        rulebase.rules[0] = rules.RuleSimple([0, 1, -1, -1, -1, -1], modifiers=np.ones(6))
        rulebase.rules[1] = rules.RuleSimple([0, 1, -1, -1, -1, -1], modifiers=-np.ones(6))
        unity = rulebase.compute_rule_antecedent_memberships(X)
        assert rulebase._multiplies_plainly([evr._conditions_of(rule) for rule in rulebase.rules])  # 1 and -1: none
        assert unity.tobytes() == _loop_firing(rulebase, X).tobytes()

        squared = rules.RuleSimple([0, 1, -1, -1, -1, -1], modifiers=np.array([2.0, 1, 1, 1, 1, 1]))
        rulebase.rules[2] = squared
        assert not rulebase._multiplies_plainly([evr._conditions_of(rule) for rule in rulebase.rules])
        np.testing.assert_array_equal(rulebase.compute_rule_antecedent_memberships(X)[:, 2],
                                      np.asarray(cached[0][0]) ** 2 * cached[1][1])
        rulebase.rules[2] = rules.RuleSimple([-1] * 6)

        rulebase.tnorm = np.min
        minimum = rulebase.compute_rule_antecedent_memberships(X)
        compared = 0
        for ix, rule in enumerate(rulebase.rules):
            features, terms = evr._conditions_of(rule)
            if len(features) >= 2:
                column = np.min(np.stack([cached[f][t] for f, t in zip(features, terms)], axis=1), axis=1)
                np.testing.assert_array_equal(minimum[:, ix], column)
                assert (minimum[:, ix] != plain[:, ix]).any()
                compared += 1
        assert compared >= 2

    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    def test_a_fitted_estimator_predicts_what_its_rule_base_infers(self, consequent_type):
        rng = np.random.default_rng(5)
        X = rng.uniform(size=(150, 5))
        y = X[:, 0] + np.sin(5 * X[:, 1])
        model = evr.BaseFuzzyRulesRegressor(nRules=12, nAnts=3, consequent_type=consequent_type)
        model.fit(X, y, n_gen=4, pop_size=10, random_state=1)
        held = rng.uniform(-0.5, 1.5, size=(40, 5))
        assert model.predict(held).tobytes() == model.rule_base.inference(held).tobytes()
        assert model.predict(held).tobytes() == model.rule_base._infer(held).tobytes()

    def test_the_input_is_validated_once_by_the_estimator_and_each_public_method(self, monkeypatch):
        rng = np.random.default_rng(6)
        X = rng.uniform(size=(60, 4))
        model = evr.BaseFuzzyRulesRegressor(nRules=6, nAnts=2).fit(X, X[:, 0], n_gen=2, pop_size=6, random_state=0)
        mamdani = evr.BaseFuzzyRulesRegressor(nRules=6, nAnts=2, consequent_type="fuzzy").fit(
            X, X[:, 0], n_gen=2, pop_size=6, random_state=0
        )
        calls = []
        original = evr._as_2d_float_array

        def counting(values, **kwargs):
            calls.append(kwargs)
            return original(values, **kwargs)

        monkeypatch.setattr(evr, "_as_2d_float_array", counting)
        for fitted in (model, mamdani):
            for call in (fitted.predict, fitted.rule_base.inference, fitted.rule_base.predict,
                         fitted.rule_base.compute_rule_antecedent_memberships):
                calls.clear()
                call(X)
                assert len(calls) == 1
        calls.clear()
        model.score(X, X[:, 0])
        assert len(calls) == 1

    def test_public_methods_still_refuse_what_the_validation_refuses(self):
        X, rulebase = _random_rulebase(4, 5, 3, seed=1)
        for call in (rulebase.inference, rulebase.predict, rulebase.compute_rule_antecedent_memberships):
            with pytest.raises(ValueError, match="finite"):
                call(np.where(np.eye(len(X), 4, dtype=bool), np.nan, X))
            with pytest.raises(ValueError, match="expects"):
                call(X[:, :3])
            with pytest.raises(ValueError, match="two-dimensional"):
                call(X[0])


class TestTorchObjectiveSkipsWorkItDoesNotUse:
    """The PyTorch objective: no unused comparison, one decode per route, one rounding, a contiguous gather source."""

    @staticmethod
    def _problem(n=60, n_features=6, y=None, **kwargs):
        rng = np.random.default_rng(n + n_features)
        X = rng.uniform(size=(n, n_features))
        target = X[:, 0] + np.sin(4 * X[:, 1]) if y is None else y
        return evr.FitRuleBaseRegression(X, target, 9, 3, _partitions(X), **kwargs)

    @staticmethod
    def _population(problem, size=24, seed=0):
        rng = np.random.default_rng(seed)
        slots = problem.nRules * problem.nAnts
        population = rng.integers(problem.xl.astype(int) - 2, problem.xu.astype(int) + 3, size=(size, problem.n_var))
        population[:, slots:2 * slots][rng.random((size, slots)) < 0.5] = -1
        population[0, slots:2 * slots] = -1  # no condition at all
        return population.astype(float) + np.where(rng.random(population.shape) < 0.1, 0.4, 0.0)

    @pytest.mark.parametrize("kwargs", [{}, {"ordinal_conditions": True}, {"rule_format": "sparse"}])
    def test_the_dense_terms_name_the_rules_with_a_condition_as_the_decoded_conditions_do(self, kwargs):
        torch = pytest.importorskip("torch")
        problem = self._problem(**kwargs)
        population = torch.as_tensor(self._population(problem))
        terms = problem._torch_rule_terms(population, torch)
        kept, _, _ = problem._torch_rule_conditions(population, torch)
        assert torch.equal((terms != problem._dont_care).any(dim=2), kept.any(dim=2))
        assert not (terms != problem._dont_care).any(dim=2)[0].any()

    def test_the_decoders_of_rounded_genes_are_the_rounding_decoders_without_the_rounding(self):
        torch = pytest.importorskip("torch")
        problem = self._problem()
        population = torch.as_tensor(self._population(problem))
        rounded = torch.round(population).long()
        assert torch.equal(problem._torch_rule_terms(population, torch), problem._torch_terms_of_rounded(rounded, torch))
        for found, expected in zip(problem._torch_rule_conditions(population, torch),
                                   problem._torch_conditions_of_rounded(rounded, torch)):
            assert torch.equal(found, expected)

    @pytest.mark.parametrize("rule_format", ["dense", "sparse"])
    @pytest.mark.parametrize("consequent_type", ["crisp", "fuzzy"])
    def test_the_batch_is_rounded_once_per_population_batch(self, monkeypatch, rule_format, consequent_type):
        torch = pytest.importorskip("torch")
        problem = self._problem(rule_format=rule_format, consequent_type=consequent_type)
        population = torch.as_tensor(self._population(problem))
        calls = []
        original = torch.round
        monkeypatch.setattr(torch, "round", lambda *a, **k: calls.append(1) or original(*a, **k))
        problem._evaluate_torch_population(population, device="cpu", population_batch_size=8)
        # One rounding per batch, and the output curves of a fuzzy consequent round their own breakpoints.
        assert len(calls) == 3 * (2 if consequent_type == "fuzzy" else 1)

    def test_the_membership_tensor_holds_the_same_values_with_samples_last(self):
        torch = pytest.importorskip("torch")
        problem = self._problem(n=50)
        tensor = problem._torch_tensors(torch.device("cpu"), torch)["membership"]
        n_samples, n_features, stride = 50, 6, problem._table_stride
        before = torch.as_tensor(np.ascontiguousarray(problem._membership_array), dtype=torch.float32)
        assert before.shape == (n_samples, n_features, stride)
        assert tensor.shape == (n_features, stride, n_samples) and tensor.is_contiguous()
        assert tensor.numel() * tensor.element_size() == before.numel() * before.element_size()
        assert torch.equal(tensor, before.permute(1, 2, 0))
        # A chunk of samples is a window of each row, and gathers the values of the chunk's samples.
        features, terms = torch.randint(0, n_features, (7, 5)), torch.randint(0, stride, (7, 5))
        assert torch.equal(tensor[:, :, 10:33][features, terms], before[10:33].permute(1, 2, 0)[features, terms])

    def test_the_match_with_a_constant_target_is_compared_only_for_a_constant_target(self, monkeypatch):
        torch = pytest.importorskip("torch")
        calls = []
        original = torch.isclose
        monkeypatch.setattr(torch, "isclose", lambda *a, **k: calls.append(1) or original(*a, **k))
        varying = self._problem()
        varying._evaluate_torch_population(torch.as_tensor(self._population(varying)), device="cpu",
                                           sample_batch_size=25)
        assert calls == []

        constant = self._problem(y=np.full(60, 4.0))
        scores = constant._evaluate_torch_population(torch.as_tensor(self._population(constant)), device="cpu",
                                                     sample_batch_size=25)
        assert len(calls) == 3  # three chunks of samples, one batch
        assert torch.equal(scores, -torch.ones(24))

    @pytest.mark.parametrize("rule_format", ["dense", "sparse"])
    def test_chunks_of_any_size_score_the_same_candidates(self, rule_format):
        torch = pytest.importorskip("torch")
        problem = self._problem(rule_format=rule_format, unique_antecedents=True)
        population = torch.as_tensor(self._population(problem))
        whole = problem._evaluate_torch_population(population, device="cpu")
        for batch, chunk in ((1, None), (5, 11), (24, 60)):
            chunked = problem._evaluate_torch_population(
                population, device="cpu", population_batch_size=batch, sample_batch_size=chunk
            )
            np.testing.assert_allclose(chunked.numpy(), whole.numpy(), rtol=1e-5, atol=1e-6)
