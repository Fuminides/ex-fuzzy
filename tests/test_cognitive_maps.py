"""Tests for fuzzy cognitive map simulation and attractor analysis."""

import numpy as np
import pandas as pd
import pytest

from ex_fuzzy import cognitive_maps as cm


# Concept 0 excites 1, 1 excites 2, 2 excites 0: a three-step limit cycle.
CYCLE = np.array([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
# Every concept excites itself: any binary state is a fixed point.
IDENTITY = np.eye(3)


def test_threshold_maps_connections_to_trivalent_values():
    connections = np.array([[0.9, -0.9, 0.2], [-0.2, 0.5, -0.51]])
    expected = np.array([[1, -1, 0], [0, 0, -1]])
    np.testing.assert_array_equal(cm._threshold_modules(connections, 0.5), expected)


def test_step_and_simulate_follow_the_cycle():
    fcm = cm.FuzzyCognitiveMap(CYCLE)
    np.testing.assert_array_equal(fcm.state, np.zeros(3))
    assert fcm.var_names() is None

    np.testing.assert_array_equal(fcm.set_and_step(np.array([1, 0, 0])), [0, 1, 0])
    np.testing.assert_array_equal(fcm.step(), [0, 0, 1])
    np.testing.assert_array_equal(fcm.set_and_simulate(np.array([1, 0, 0]), 3), [1, 0, 0])
    np.testing.assert_array_equal(fcm.simulate(0), [1, 0, 0])

    fcm.clear_state()
    np.testing.assert_array_equal(fcm.state, np.zeros(3))


def test_negative_connections_propagate_inhibition():
    fcm = cm.FuzzyCognitiveMap(np.array([[0, -1.0], [0, 0]]))
    np.testing.assert_array_equal(fcm.set_and_step(np.array([1, 0])), [0, -1])


def test_dataframe_connections_label_the_states():
    frame = pd.DataFrame(CYCLE, columns=list('abc'), index=list('abc'))
    fcm = cm.FuzzyCognitiveMap(frame, threshold=0.2)
    assert fcm.var_names() == ['a', 'b', 'c']

    state = fcm.set_and_step(pd.Series([1, 0, 0], index=list('abc')))
    assert isinstance(state, pd.Series)
    assert list(state.index) == ['a', 'b', 'c']
    np.testing.assert_array_equal(state.to_numpy(), [0, 1, 0])
    pd.testing.assert_series_equal(fcm.simulate(2), pd.Series([1, 0, 0], index=list('abc')), check_dtype=False)


def test_adding_maps_sums_connections_and_keeps_threshold():
    first = cm.FuzzyCognitiveMap(CYCLE, threshold=0.7)
    second = cm.FuzzyCognitiveMap(IDENTITY)

    combined = first + second
    np.testing.assert_array_equal(combined.connections, CYCLE + IDENTITY)
    assert combined.threshold == 0.7

    first.add(second)
    np.testing.assert_array_equal(first.connections, CYCLE + IDENTITY)


def test_attractor_and_period_detection():
    fixed = [np.array([1, 0])] * 4
    assert cm._look_attractors(fixed)[0]
    np.testing.assert_array_equal(cm._look_attractors(fixed)[1][0], [1, 0])

    cycle = [np.array([1, 0]), np.array([0, 1])] * 3
    assert cm._look_attractors(cycle) == (False, [])
    period = cm._look_periods(cycle)
    assert len(period) == 2
    np.testing.assert_array_equal(period[1], [0, 1])

    aperiodic = [np.array([ix]) for ix in range(6)]
    assert cm._look_periods(aperiodic) is None
    assert cm._look_periods(cycle * 2, max_period_len=1) is None


def test_look_pattern_states_finds_fixed_points_and_cycles():
    fixed = cm.FuzzyCognitiveMap(IDENTITY)
    fixed.set_state(np.array([1, 0, 1]))
    pattern = cm.look_pattern_states(fixed, sim_steps=2, pattern_len=5)
    assert len(pattern) == 1
    np.testing.assert_array_equal(pattern[0], [1, 0, 1])

    cycle = cm.FuzzyCognitiveMap(CYCLE)
    cycle.set_state(np.array([1, 0, 0]))
    pattern = cm.look_pattern_states(cycle, sim_steps=1, pattern_len=9)
    assert len(pattern) == 3

    cycle.set_state(np.array([1, 0, 0]))
    assert cm.look_pattern_states(cycle, sim_steps=0, pattern_len=9, max_period_size=2) is None


def test_study_and_report_attractors():
    np.random.seed(0)
    attractors = cm.study_attractors_FCM(cm.FuzzyCognitiveMap(IDENTITY), max_steps=2, random_inits=6)
    assert 1 <= len(attractors) <= 6
    for init_state, pattern in attractors.items():
        assert isinstance(init_state, tuple)
        np.testing.assert_array_equal(pattern[0], init_state)

    patterns, states = cm.attractors_report({
        (0, 0): None,
        (1, 0): [np.array([1, 0])],
        (0, 1): [np.array([1, 0]), np.array([0, 1])],
    })
    assert patterns['Chaotic'] == pytest.approx(1 / 3)
    assert sum(patterns.values()) == pytest.approx(1.0)
    assert states[str(np.array([1, 0]))] == pytest.approx(2 / 3)
    assert states[str(np.array([0, 1]))] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------------------------------------------
# REG-27: the loops convert the connections once per call and label no state they throw away.
# ---------------------------------------------------------------------------------------------------------------

def _reference_step(state, connections, threshold):
    """One step, spelled out: the product of the state with the connections, then the trivalent threshold."""
    activation = np.asarray(state) @ np.asarray(connections)
    # the sign times 1 or 0, so a negative activation under the threshold is a negative zero, as in the library
    return np.array([np.sign(value) * (1.0 if abs(value) > threshold else 0.0) for value in activation],
                    dtype=activation.dtype)


def _reference_trajectory(state, connections, threshold, steps):
    states = []
    for _ in range(steps):
        state = _reference_step(state, connections, threshold)
        states.append(state)
    return states


def _maps_that_land_on_the_threshold():
    rng = np.random.default_rng(4)
    quarters = rng.integers(-2, 3, size=(10, 10)) * 0.25     # sums of 0.25 and 0.5 land exactly on 0.5
    halves = rng.choice([0.0, 0.5, -0.5, 0.25, 1.0], size=(10, 10))
    dense = rng.uniform(-1, 1, size=(12, 12)) * (rng.uniform(size=(12, 12)) < 0.4)
    return [quarters, halves, dense, np.eye(4), CYCLE]


def _frame(matrix):
    names = [f'c{i}' for i in range(matrix.shape[0])]
    return pd.DataFrame(matrix, columns=names, index=names)


@pytest.mark.parametrize('as_frame', [False, True])
@pytest.mark.parametrize('threshold', [0.5, 0.25, 0.0])
def test_simulate_and_step_follow_the_reference_trajectory_bit_for_bit(as_frame, threshold):
    for matrix in _maps_that_land_on_the_threshold():
        n = matrix.shape[0]
        start = np.random.default_rng(n).integers(0, 2, n).astype(float)
        expected = _reference_trajectory(start, matrix, threshold, 12)
        connections = _frame(matrix) if as_frame else matrix
        stepped = cm.FuzzyCognitiveMap(connections, threshold)
        stepped.set_state(start.copy())
        for ix, state in enumerate(expected):
            assert np.asarray(stepped.step()).tobytes() == state.tobytes()
            simulated = cm.FuzzyCognitiveMap(connections, threshold)
            assert np.asarray(simulated.set_and_simulate(start.copy(), ix + 1)).tobytes() == state.tobytes()
            assert simulated.state.tobytes() == state.tobytes()


@pytest.mark.parametrize('as_frame', [False, True])
def test_look_pattern_states_records_the_reference_states(as_frame):
    for matrix in _maps_that_land_on_the_threshold():
        n = matrix.shape[0]
        start = np.random.default_rng(n + 1).integers(0, 2, n).astype(float)
        trajectory = _reference_trajectory(start, matrix, 0.5, 3 + 12)
        fcm = cm.FuzzyCognitiveMap(_frame(matrix) if as_frame else matrix)
        fcm.set_state(start.copy())
        pattern = cm.look_pattern_states(fcm, sim_steps=3, pattern_len=12, max_period_size=6)
        recorded = trajectory[3:]
        expected_fixed, expected_period = cm._look_attractors(recorded)
        expected = expected_period if expected_fixed else cm._look_periods(recorded, 2, 6)
        if expected is None:
            assert pattern is None
        else:
            assert [state.tobytes() for state in pattern] == [state.tobytes() for state in expected]
        assert fcm.state.tobytes() == trajectory[-1].tobytes()


@pytest.mark.parametrize('as_frame', [False, True])
def test_study_attractors_draws_what_it_always_drew_and_finds_the_reference_attractors(as_frame):
    matrix = _maps_that_land_on_the_threshold()[0]
    fcm = cm.FuzzyCognitiveMap(_frame(matrix) if as_frame else matrix)
    np.random.seed(11)
    attractors = cm.study_attractors_FCM(fcm, max_steps=15, random_inits=7)
    after = np.random.get_state()

    np.random.seed(11)
    draws = [np.random.randint(0, 2, matrix.shape[0]) for _ in range(7)]
    expected_after = np.random.get_state()
    assert after[1].tobytes() == expected_after[1].tobytes() and after[2:] == expected_after[2:]
    assert list(attractors) == list(dict.fromkeys(tuple(draw) for draw in draws))
    for draw in draws:
        trajectory = _reference_trajectory(draw, matrix, 0.5, 15 + 50)[15:]
        fixed, period = cm._look_attractors(trajectory)
        expected = period if fixed else cm._look_periods(trajectory, 2, 50)
        found = attractors[tuple(draw)]
        assert (found is None) == (expected is None)
        if expected is not None:
            assert [s.tobytes() for s in found] == [s.tobytes() for s in expected]


def _reference_pattern(start, matrix, sim_steps, pattern_len, max_period=50):
    trajectory = _reference_trajectory(start, matrix, 0.5, sim_steps + pattern_len)[sim_steps:]
    fixed, period = cm._look_attractors(trajectory)
    return period if fixed else cm._look_periods(trajectory, 2, max_period)


def _same_states(found, expected):
    if expected is None or found is None:
        return found is None and expected is None
    return [state.tobytes() for state in found] == [state.tobytes() for state in expected]


def test_the_connections_are_read_again_by_each_call_not_kept_by_the_map():
    first, second = _maps_that_land_on_the_threshold()[0], _maps_that_land_on_the_threshold()[1]
    for wrap in (lambda m: m, _frame):
        fcm = cm.FuzzyCognitiveMap(wrap(first))
        start = np.arange(10) % 2 * 1.0
        fcm.set_state(start.copy())
        fcm.simulate(4)
        fcm.connections = wrap(second)           # reassigned between calls
        fcm.set_state(start.copy())
        assert np.asarray(fcm.simulate(6)).tobytes() == _reference_trajectory(start, second, 0.5, 6)[-1].tobytes()
        fcm.set_state(start.copy())
        assert _same_states(cm.look_pattern_states(fcm, sim_steps=2, pattern_len=9),
                            _reference_pattern(start, second, 2, 9))
        fcm.connections = wrap(first)
        fcm.set_state(start.copy())
        assert _same_states(cm.look_pattern_states(fcm, sim_steps=2, pattern_len=9),
                            _reference_pattern(start, first, 2, 9))
        fcm.add(cm.FuzzyCognitiveMap(wrap(second)))     # connections replaced by their sum
        fcm.set_state(start.copy())
        assert np.asarray(fcm.simulate(5)).tobytes() == _reference_trajectory(start, first + second, 0.5, 5)[-1].tobytes()


class _CountingFrame(pd.DataFrame):
    """A frame that counts how often it is turned into an array."""
    conversions = 0

    @property
    def _constructor(self):
        return _CountingFrame

    def __array__(self, *args, **kwargs):
        type(self).conversions += 1
        return super().__array__(*args, **kwargs)


def test_a_run_converts_the_connections_once_and_labels_the_state_once_or_never(monkeypatch):
    matrix = _maps_that_land_on_the_threshold()[2]
    frame = _CountingFrame(matrix, columns=[f'c{i}' for i in range(12)])
    formatted = []
    original = cm.FuzzyCognitiveMap._format_state
    monkeypatch.setattr(cm.FuzzyCognitiveMap, '_format_state',
                        lambda self: formatted.append(1) or original(self))
    fcm = cm.FuzzyCognitiveMap(frame)

    fcm.set_state(np.ones(12))
    _CountingFrame.conversions = 0
    fcm.simulate(40)
    assert (_CountingFrame.conversions, len(formatted)) == (1, 1)

    formatted.clear()
    _CountingFrame.conversions = 0
    cm.look_pattern_states(fcm, sim_steps=10, pattern_len=20)
    assert (_CountingFrame.conversions, len(formatted)) == (1, 0)

    formatted.clear()
    _CountingFrame.conversions = 0
    cm.study_attractors_FCM(fcm, max_steps=5, random_inits=3)
    assert (_CountingFrame.conversions, len(formatted)) == (3, 0)   # once per look_pattern_states call

    formatted.clear()
    _CountingFrame.conversions = 0
    state = fcm.step()
    assert (_CountingFrame.conversions, len(formatted)) == (1, 1) and isinstance(state, pd.Series)


def test_a_step_stores_a_new_array_so_recorded_states_stay_as_they_were():
    fcm = cm.FuzzyCognitiveMap(CYCLE)
    fcm.set_state(np.array([1.0, 0, 0]))
    seen = []
    for _ in range(4):
        fcm._advance()
        seen.append(fcm.state)
    assert len({id(state) for state in seen}) == 4
    np.testing.assert_array_equal(seen, [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    pattern = cm.look_pattern_states(fcm, sim_steps=0, pattern_len=6)
    assert len({id(state) for state in pattern}) == 3 and len(pattern) == 3
    fcm.simulate(5)
    np.testing.assert_array_equal(pattern, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    # the state a caller sets is not changed in place either
    start = np.array([0.0, 1.0, 0.0])
    fcm.set_state(start)
    fcm.simulate(3)
    np.testing.assert_array_equal(start, [0, 1, 0])


def test_a_map_whose_step_is_overridden_is_still_stepped_by_its_own_step():
    class Counting(cm.FuzzyCognitiveMap):
        calls = 0

        def step(self):
            Counting.calls += 1
            return super().step()

    fcm = Counting(CYCLE)
    fcm.set_state(np.array([1.0, 0, 0]))
    fcm.simulate(4)
    cm.look_pattern_states(fcm, sim_steps=3, pattern_len=5)
    assert Counting.calls == 4 + 3 + 5

    plain = cm.FuzzyCognitiveMap(CYCLE)
    calls = []
    plain.step = lambda: calls.append(1) or cm.FuzzyCognitiveMap.step(plain)
    plain.simulate(3)
    cm.look_pattern_states(plain, sim_steps=1, pattern_len=2)
    assert len(calls) == 3 + 1 + 2


def test_a_map_with_names_labels_only_what_it_returns():
    fcm = cm.FuzzyCognitiveMap(_frame(CYCLE), threshold=0.2)
    fcm.set_state(np.array([1.0, 0, 0]))
    out = fcm.simulate(2)
    assert isinstance(out, pd.Series) and list(out.index) == ['c0', 'c1', 'c2']
    assert isinstance(fcm.state, np.ndarray)
    pattern = cm.look_pattern_states(fcm, sim_steps=1, pattern_len=6)
    assert all(isinstance(state, np.ndarray) for state in pattern) and len(pattern) == 3


# ---------------------------------------------------------------------------------------------------------------
# REG-29: pandas is imported only where a labelled state is built.
# ---------------------------------------------------------------------------------------------------------------

def _run_in_a_fresh_interpreter(source, tmp_path):
    import os
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    return subprocess.run([sys.executable, '-c', textwrap.dedent(source)], cwd=tmp_path, env=env,
                          check=True, capture_output=True, text=True)


def test_the_module_and_maps_of_plain_arrays_do_not_import_pandas(tmp_path):
    _run_in_a_fresh_interpreter("""
        import sys
        import numpy as np
        import ex_fuzzy
        assert 'pandas' not in sys.modules
        from ex_fuzzy import cognitive_maps as cm
        assert 'pandas' not in sys.modules, 'importing the module loaded pandas'

        fcm = cm.FuzzyCognitiveMap(np.array([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]]))
        fcm.set_and_simulate(np.array([1, 0, 0]), 4)
        cm.look_pattern_states(fcm, sim_steps=2, pattern_len=9)
        cm.study_attractors_FCM(fcm, max_steps=3, random_inits=2)
        cm.attractors_report({(0, 0): None})
        assert fcm.var_names() is None
        assert 'pandas' not in sys.modules, 'a map without names loaded pandas'
    """, tmp_path)


def test_a_map_with_names_labels_its_states_with_pandas(tmp_path):
    _run_in_a_fresh_interpreter("""
        import numpy as np
        import pandas as pd
        from ex_fuzzy import cognitive_maps as cm

        frame = pd.DataFrame(np.eye(3), columns=list('abc'), index=list('abc'))
        state = cm.FuzzyCognitiveMap(frame).set_and_step(np.array([1, 0, 1]))
        assert isinstance(state, pd.Series) and list(state.index) == ['a', 'b', 'c']
    """, tmp_path)
