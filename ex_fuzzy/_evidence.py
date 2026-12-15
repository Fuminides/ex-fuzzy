"""
Dempster--Shafer evidence combination shared by the FERL estimators.

A rule node ``n`` firing with strength ``mu`` is a simple mass function: it
commits ``mu * p_n(c)`` to each class ``c`` and ``1 - mu`` to ignorance
(Theta). This module combines those masses across nodes. Estimators decide
which nodes take part, how firing is discounted and which support counts to
use before calling it, so each keeps its own semantics while the combination
rules exist once.
"""
import numpy as np

#: Combination rules understood by :func:`combine_evidence`.
RULES = ("dempster", "cautious", "hybrid", "incremental", "incremental_local", "mixture")

#: Elements of the ``(samples, nodes, classes)`` factors formed at a time in the cautious rule: a block that stays in the
#: cache. A product over the nodes forms them all while they number no more than ``_DENSE_ELEMENTS``.
_BLOCK_ELEMENTS = 1 << 16
_DENSE_ELEMENTS = 1 << 20


def check_rule(rule: str) -> None:
    """Raise ``ValueError`` for an unknown combination rule."""
    if rule not in RULES:
        raise ValueError(
            "rule must be one of " + ", ".join(repr(name) for name in RULES) + f"; got {rule!r}."
        )


def route_top_p(M: np.ndarray, cons: np.ndarray, top_p: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply top-p (nucleus) routing to rule consequents.

    Each node keeps its most probable classes until their cumulative consequent
    reaches ``top_p``. The kept consequent is renormalized and the node's firing
    is discounted by the kept mass, so the dropped tail moves to ignorance.

    Args:
        M: Firing strengths of shape ``(n_samples, n_nodes)``.
        cons: Class consequents of shape ``(n_nodes, n_classes)``.
        top_p: Cumulative probability threshold.

    Returns:
        The discounted firing matrix and the routed consequents.
    """
    order = np.argsort(-cons, axis=1)
    sorted_cons = np.take_along_axis(cons, order, axis=1)
    before = np.cumsum(sorted_cons, axis=1) - sorted_cons      # cumulative strictly before each
    kept = np.zeros_like(cons)
    np.put_along_axis(kept, order, np.where(before < top_p, sorted_cons, 0.0), axis=1)
    kept_mass = kept.sum(1)
    return M * kept_mass[None, :], kept / np.clip(kept_mass[:, None], 1e-12, None)


def _proper_prefixes(name: str):
    """The prefixes of ``name`` that end before a ``"_"``, the longest first: the names of a node's ancestors."""
    position = name.rfind("_")
    while position != -1:
        yield name[:position]
        position = name.rfind("_", 0, position)


def _parents(names: list[str]) -> np.ndarray:
    """
    Index of each node's immediate parent, ``-1`` for none: the longest other name that is a proper prefix of its
    own, ending before a ``"_"``. When a name is repeated the first index holds it.
    """
    first = {}
    for index, name in enumerate(names):
        first.setdefault(name, index)
    parent = np.full(len(names), -1, dtype=int)
    for index, name in enumerate(names):
        for prefix in _proper_prefixes(name):
            if prefix in first:
                parent[index] = first[prefix]
                break
    return parent


def leaf_mask(names: list[str]) -> np.ndarray:
    """Boolean mask of the nodes that are no other node's ancestor (no other name extends theirs with ``"_"``)."""
    ancestors = {prefix for name in names for prefix in _proper_prefixes(name)}
    return np.array([name not in ancestors for name in names], dtype=bool)


def _leaf_indexes(names: list[str]) -> list[int]:
    """Indexes of the nodes that are no other node's ancestor."""
    return np.flatnonzero(leaf_mask(names)).tolist()


def _node_blocks(n_samples: int, n_nodes: int, n_classes: int):
    """``(first, last)`` of consecutive blocks of nodes whose factors hold about ``_BLOCK_ELEMENTS`` numbers."""
    step = max(1, _BLOCK_ELEMENTS // max(1, n_samples * n_classes))
    return [(first, min(first + step, n_nodes)) for first in range(0, n_nodes, step)]


def _product_over_nodes(n_samples: int, n_classes: int, dtype, firing_T: np.ndarray, exact_one: np.ndarray,
                        factor, dense) -> np.ndarray:
    """
    The product over the nodes of their ``(n_samples, n_classes)`` factors, multiplied in node order.

    ``dense()`` forms the whole ``(n_samples, n_nodes, n_classes)`` array of factors, which is used while it is small.
    ``np.prod`` over its nodes multiplies one node's factor at a time, in node order, and so does the rest of this
    function, without forming the array: ``factor(k, rows)`` is node ``k``'s factor on ``rows``. Where a node's firing
    (row ``k`` of ``firing_T``) is zero its factor is exactly ``1.0``, which changes no product, when ``exact_one[k]``
    says the node's consequent is finite (``0 * inf`` is not zero): those rows are left out.
    """
    if n_samples * len(firing_T) * n_classes <= _DENSE_ELEMENTS:
        return np.prod(dense(), axis=1)
    product = np.ones((n_samples, n_classes), dtype=dtype)
    for k in range(len(firing_T)):
        rows = np.flatnonzero(firing_T[k]) if exact_one[k] else slice(None)
        if isinstance(rows, slice) or 2 * len(rows) > n_samples:
            product *= factor(k, slice(None))
        elif len(rows):
            product[rows] *= factor(k, rows)
    return product


def combine_evidence(M: np.ndarray, cons: np.ndarray, names: list[str], n_classes: int,
                     rule: str = "dempster", firing: np.ndarray = None,
                     incremental_reliability: np.ndarray = None, support: np.ndarray = None,
                     beta: float = 10.0):
    """
    Combine activated rule nodes into belief, plausibility and ignorance.

    Args:
        M: Discounted firing strengths of shape ``(n_samples, n_nodes)``.
        cons: Class consequents of shape ``(n_nodes, n_classes)``.
        names: Hierarchical node names, where a child's name extends its
            parent's name with ``"_"``. The ``hybrid`` and incremental rules
            read the tree structure from them.
        n_classes: Number of classes.
        rule: One of :data:`RULES`.
        firing: Firing used for the incremental rules' per-sample discount.
            Defaults to ``M``.
        incremental_reliability: Per-node reliability for the incremental
            rules' base masses. Defaults to ``support / (support + beta)``.
        support: Per-node training support, used by ``mixture`` and by the
            incremental default above. Defaults to one for every node.
        beta: Support pseudo-count for those reliabilities.

    Returns:
        ``(betp, belief, plausibility, ignorance, diagnostics)``. The first
        three have shape ``(n_samples, n_classes)``, ignorance has shape
        ``(n_samples,)``, and ``diagnostics`` describes incremental residuals
        (``None`` for other rules).
    """
    check_rule(rule)
    N, K = M.shape
    C = n_classes
    if K == 0:                                                 # no rules -> total ignorance
        return np.full((N, C), 1.0 / C), np.zeros((N, C)), np.ones((N, C)), np.ones(N), None

    firing = M if firing is None else firing
    one_minus = 1.0 - M                                        # (N, K)
    diagnostics = None

    def _term(k, rows):
        """Node ``k``'s factor ``M * cons + (1 - M)`` on ``rows``, ``(len(rows), C)``."""
        firing_k = MT[k][rows][:, None]
        return firing_k * cons[k][None, :] + (1.0 - firing_k)

    def _cautious_mass(w_min):
        """Cautious-combined (m_c, m_theta) from the smallest ratio over a set of node columns, ``(N, C)``."""
        w_c = np.clip(w_min, 1e-12, 1.0)                       # (N, C)
        inv = 1.0 / w_c
        S = (1.0 - C) + inv.sum(axis=1)                        # (N,), >= 1
        return (inv - 1.0) / S[:, None], 1.0 / S

    def _smallest_ratio(columns):
        """``one_minus / term`` of the nodes in ``columns``, smallest over them (a minimum is exact in any order)."""
        columns = np.asarray(columns)
        smallest = None
        for first, last in _node_blocks(N, len(columns), C):
            chunk = columns[first:last]
            term = M[:, chunk, None] * cons[None, chunk, :] + one_minus[:, chunk, None]
            ratio = (one_minus[:, chunk, None] / np.clip(term, 1e-12, None)).min(axis=1)
            smallest = ratio if smallest is None else np.minimum(smallest, ratio)
        return smallest

    if rule in ("incremental", "incremental_local"):
        # Incremental (residual) evidence: along each root->leaf chain keep the
        # root's full belief and replace every descendant by its residual over the
        # immediate parent, so shared ancestor evidence is counted once while the
        # refinement's independent increment is preserved. A child that contradicts
        # its parent on some class keeps its own full mass instead, so the rule
        # interpolates between specificity and Dempster. 'incremental_local'
        # discounts a residual node by its conditional firing mu_k / mu_parent so
        # the parent's firing is not re-counted in the increment.
        local = rule == "incremental_local"
        if incremental_reliability is None:
            node_support = np.ones(K) if support is None else np.asarray(support, float)
            incremental_reliability = node_support / (node_support + beta)
        r_inc = np.asarray(incremental_reliability, float)
        t = np.clip(1.0 - r_inc, 1e-9, 1.0)                    # (K,) Theta mass
        a = r_inc[:, None] * cons                              # (K, C) singleton mass
        g = a + t[:, None]                                     # (K, C) base commonality

        # Immediate active parent of each node: the longest name that is a prefix.
        parent = _parents(names)

        a_eff = a.copy()                                       # effective singleton mass
        t_eff = t.copy()                                       # effective Theta mass
        is_residual = np.zeros(K, dtype=bool)
        n_nonroot = int((parent >= 0).sum())
        n_invalid = 0
        for kk in range(K):
            p = parent[kk]
            if p < 0:                                          # root component: full mass
                continue
            q_res = g[kk] / np.clip(g[p], 1e-12, None)         # (C,)
            q_res_theta = float(np.clip(t[kk] / t[p], 0.0, 1.0))
            a_res = q_res - q_res_theta
            if np.all(a_res >= -1e-9):                          # additive refinement
                a_eff[kk] = np.clip(a_res, 0.0, None)
                t_eff[kk] = q_res_theta
                is_residual[kk] = True
            else:                                              # exception -> keep full mass
                n_invalid += 1
        diagnostics = {
            'n_nonroot': n_nonroot, 'n_invalid': n_invalid,
            'residual_invalid_rate': (n_invalid / n_nonroot) if n_nonroot else 0.0,
        }
        mu = firing.copy()                                     # (N, K)
        if local and is_residual.any():
            parents = parent[is_residual]
            mu[:, is_residual] = firing[:, is_residual] / np.clip(firing[:, parents], 1e-12, None)
            mu = np.clip(mu, 0.0, 1.0)
        f_theta = 1.0 - mu * (1.0 - t_eff[None, :])            # (N, K) discounted Theta

        # Each node's row contiguous for a product formed node by node; a product formed whole reads mu and f_theta.
        if N * mu.shape[1] * C > _DENSE_ELEMENTS:
            mu_T, f_theta_T = np.ascontiguousarray(mu.T), np.ascontiguousarray(f_theta.T)
        else:
            mu_T, f_theta_T = mu.T, f_theta.T

        def _commonality(k, rows):
            return mu_T[k][rows][:, None] * a_eff[k][None, :] + f_theta_T[k][rows][:, None]

        # mu = 0 gives f_theta = 1 and the commonality f_theta + 0 * a_eff = 1 when both are finite
        exact_one = np.isfinite(a_eff).all(axis=1) & np.isfinite(t_eff)
        Qc = _product_over_nodes(N, C, np.result_type(mu, a_eff, f_theta), mu_T, exact_one, _commonality,
                                 lambda: mu[:, :, None] * a_eff[None, :, :] + f_theta[:, :, None])
        Qt = np.prod(f_theta, axis=1)
        m_c_un = np.clip(Qc - Qt[:, None], 0.0, None)
        total = np.where(m_c_un.sum(1) + Qt <= 0, 1.0, m_c_un.sum(1) + Qt)
        m_c, m_theta = m_c_un / total[:, None], Qt / total
    elif rule == "mixture":
        # Convex (additive) combination; valid when the combined nodes form a
        # partition of unity, e.g. the leaves of a tree. It never multiplies one
        # node's evidence against another's, so shared ancestors are not
        # double-counted.
        node_support = np.ones(K) if support is None else np.asarray(support, float)
        rho = node_support / (node_support + beta)
        m_c = M @ (rho[:, None] * cons)                        # (N, C)
        m_theta = np.clip(1.0 - m_c.sum(1), 0.0, 1.0)          # unassigned -> Theta
    elif rule == "cautious":
        m_c, m_theta = _cautious_mass(_smallest_ratio(np.arange(K)))
    elif rule == "hybrid":
        # Structure-aware: cautious within each root->leaf chain (dependent, nested
        # rules), then Dempster across chains (independent branches).
        # A chain is the leaf's name and its ancestors' names (every column holding one); the smallest ratio of a
        # chain is that of the nearest ancestor's chain, kept while a node has descendants, and its own.
        columns = {}
        for index, name in enumerate(names):
            columns.setdefault(name, []).append(index)
        ancestors = {prefix for name in columns for prefix in _proper_prefixes(name)}
        chain_ratio = {}

        def _chain_ratio(name):
            pending, current, below = [], name, None
            while current is not None:
                if current in chain_ratio:
                    below = chain_ratio[current]
                    break
                pending.append(current)
                current = next((prefix for prefix in _proper_prefixes(current) if prefix in columns), None)
            for node in reversed(pending):
                own = _smallest_ratio(columns[node])
                below = own if below is None else np.minimum(below, own)
                if node in ancestors:
                    chain_ratio[node] = below
            return below

        Qc, Qt = np.ones((N, C)), np.ones(N)
        for leaf in _leaf_indexes(names):
            mc, mt = _cautious_mass(_chain_ratio(names[leaf]))
            Qc *= (mc + mt[:, None])
            Qt *= mt
        m_c_un = np.clip(Qc - Qt[:, None], 0.0, None)
        total = np.where(m_c_un.sum(1) + Qt <= 0, 1.0, m_c_un.sum(1) + Qt)
        m_c, m_theta = m_c_un / total[:, None], Qt / total
    else:                                                      # dempster
        # (K, N): a node's firing contiguous for a product formed node by node; one formed whole reads M.
        MT = np.ascontiguousarray(M.T) if N * K * C > _DENSE_ELEMENTS else M.T
        Qc = _product_over_nodes(N, C, np.result_type(M, cons, one_minus), MT, np.isfinite(cons).all(axis=1), _term,
                                 lambda: M[:, :, None] * cons[None, :, :] + one_minus[:, :, None])  # (N, C)
        Qtheta = np.prod(one_minus, axis=1)                    # (N,)
        m_c_un = np.clip(Qc - Qtheta[:, None], 0.0, None)
        total = m_c_un.sum(axis=1) + Qtheta
        total = np.where(total <= 0, 1.0, total)
        m_c = m_c_un / total[:, None]
        m_theta = Qtheta / total

    belief = m_c
    plausibility = m_c + m_theta[:, None]
    betp = m_c + m_theta[:, None] / C
    return betp, belief, plausibility, m_theta, diagnostics
