"""
Tests of the exact fast routes of ex_fuzzy.rule_protocol. Each pins a route against a slow computation written here
from the definition (so it keeps its meaning when the route is rewritten), and, where a route leans on NumPy's own
behaviour, against NumPy.
"""
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier

from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp


@pytest.fixture(scope='module')
def wine():
    return load_wine(return_X_y=True)


# ------------------------------------------------------------------------------------------------------------
# PROT-08: labels to class indexes
# ------------------------------------------------------------------------------------------------------------

def _dict_indexes(classes, y):
    """The lookup as it was written: a dict of the classes (the last of a repeated class wins), label by label."""
    lookup = {label: index for index, label in enumerate(np.asarray(classes).tolist())}
    return np.array([lookup.get(label, -1) for label in np.asarray(y).tolist()], dtype=int)


def _array(values, dtype=None):
    out = np.empty(len(values), dtype=object) if dtype is object else np.array(values, dtype=dtype)
    if dtype is object:
        out[:] = values
    return out


BIG = 2 ** 53
LABEL_CASES = {
    'integers': (np.array([0, 1, 2]), np.array([2, 0, 1, 1, 7, -1, 0])),
    'unsorted classes': (np.array([2, 0, 1]), np.array([0, 1, 2, 2, 9, 0])),
    'repeated class': (np.array([1, 1, 2, 0]), np.array([1, 2, 0, 3])),
    'floats': (np.array([0.5, 2.0, -1.0]), np.array([2.0, 0.5, 0.25, -1.0, 3.0])),
    'floats with nan': (np.array([1.0, np.nan, 0.0]), np.array([np.nan, 1.0, 0.0, 2.0])),
    'signed zeros': (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
    'strings': (np.array(['low', 'mid', 'high']), np.array(['mid', 'zz', 'high', 'low', 'lowest', ''])),
    'strings, unsorted': (np.array(['b', 'a', 'ab']), np.array(['a', 'ab', 'abc', 'b', 'c'])),
    'booleans': (np.array([False, True]), np.array([True, False, True])),
    'booleans against integers': (np.array([0, 1]), np.array([True, False, True])),
    'integers against booleans': (np.array([False, True]), np.array([1, 0, 2])),
    'integers against floats': (np.array([0, 1, 2]), np.array([1.0, 2.5, 0.0, np.nan])),
    'floats against integers': (np.array([0.0, 1.5]), np.array([0, 1, 2])),
    'small integers against float32': (np.array([1, 2], dtype=np.int32), np.array([1.0, 3.0], dtype=np.float32)),
    'int32 against int64': (np.array([3, 1], dtype=np.int32), np.array([1, 3, 4], dtype=np.int64)),
    'int64 above 2**53 against floats': (np.array([BIG + 1, 3]), np.array([float(BIG), 3.0])),
    'int64 against uint64': (np.array([BIG + 1, 3]), np.array([BIG + 1, BIG, 3], dtype=np.uint64)),
    'uint64 against int64': (np.array([2 ** 63 + 5, 3], dtype=np.uint64), np.array([-1, 3, 2 ** 62])),
    'strings against integers': (np.array(['1', '2']), np.array([1, 2])),
    'integers against strings': (np.array([1, 2]), np.array(['1', '2'])),
    'mixed objects': (_array(['a', 1, 2.5], object), _array([1, 'a', 2.5, None, 'b', 2], object)),
    'objects against strings': (_array(['a', 'b'], object), np.array(['b', 'c'])),
    'strings against objects': (np.array(['a', 'b']), _array(['b', 'c', 3], object)),
    'bytes': (np.array([b'a', b'b']), np.array([b'b', b'c'])),
    'no labels': (np.array([0, 1, 2]), np.array([], dtype=int)),
    'no labels, strings': (np.array(['a', 'b']), np.array([], dtype=float)),
    'one class': (np.array([5]), np.array([5, 4, 6])),
    'no classes': (np.array([], dtype=int), np.array([1, 2])),
}


@pytest.mark.parametrize('case', sorted(LABEL_CASES))
def test_labels_become_the_indexes_of_a_dict_lookup(case):
    classes, y = LABEL_CASES[case]
    got = rp._class_index_of(classes, y)
    assert got.dtype == int and got.shape == y.shape
    assert np.array_equal(got, _dict_indexes(classes, y))


def test_labels_are_found_by_binary_search_where_numpy_compares_them_like_python():
    fast = [('integers', 'integers'), ('floats', 'floats'), ('strings', 'strings'), ('booleans', 'booleans'),
            ('small integers against float32', 'small integers against float32'),
            ('int32 against int64', 'int32 against int64')]
    for name, _ in fast:
        classes, y = LABEL_CASES[name]
        assert rp._equal_like_python(classes.dtype, y.dtype), name
    for name in ('int64 against uint64', 'int64 above 2**53 against floats', 'strings against integers',
                 'integers against strings', 'integers against floats', 'mixed objects', 'objects against strings', 'bytes'):
        classes, y = LABEL_CASES[name]
        assert not rp._equal_like_python(classes.dtype, y.dtype), name


def test_the_binary_search_runs_where_it_is_exact_and_the_dict_elsewhere(monkeypatch):
    searched = []
    original = np.searchsorted
    monkeypatch.setattr(np, 'searchsorted', lambda *args, **kwargs: searched.append(1) or original(*args, **kwargs))
    for name in ('integers', 'strings', 'floats with nan', 'booleans against integers'):
        del searched[:]
        classes, y = LABEL_CASES[name]
        rp._class_index_of(classes, y)
        assert searched, name
    for name in ('repeated class', 'mixed objects', 'int64 against uint64', 'no classes'):
        del searched[:]
        classes, y = LABEL_CASES[name]
        rp._class_index_of(classes, y)
        assert not searched, name


def test_the_labels_of_a_model_are_indexed_in_its_class_order(wine):
    X, y = wine
    names = np.array(['low', 'mid', 'high'])
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, names[y])
    model = ri.import_tree(tree)
    labels = names[y].astype('<U12')
    labels[::5] = 'never seen'
    assert np.array_equal(rp._labels_index(model, labels), _dict_indexes(model.classes_, labels))
    assert (rp._labels_index(model, labels)[::5] == -1).all()
    report = rp.rule_report(model, X, labels)
    assert report['predictive']['labels_unknown_to_model'] == ['never seen']
    # A series, as the benchmark passes labels.
    import pandas as pd
    assert np.array_equal(rp._labels_index(model, pd.Series(labels)), rp._labels_index(model, labels))
