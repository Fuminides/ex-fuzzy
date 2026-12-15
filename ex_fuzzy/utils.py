"""
Utility Functions for Ex-Fuzzy Library

This module provides utility functions that support fuzzy system operations but are not
fuzzy-specific themselves. The main focus is on quantile computation for fuzzy partitions,
data preprocessing, and helper functions for fuzzy variable creation.

Main Components:
    - Quantile computation functions for different partition schemes
    - Fuzzy variable creation utilities
    - Data preprocessing and partitioning helpers
    - Membership computation and precomputation utilities

These utilities are essential for creating well-distributed fuzzy partitions and
preparing data for fuzzy system operations.
"""
from typing import Optional

import numpy as np
import pandas as pd

from . import fuzzy_sets as fs
from . import rules
from . import eval_rules as evr

epsilon = 0.0001


def quartile_compute(x: np.array) -> list[float]:
    """
    Compute quartiles for each feature in the dataset.
    
    This function calculates the 0%, 25%, 50%, and 100% quantiles (min, Q1, median, max)
    for each feature in the input array. These quartiles are commonly used for creating
    three-partition fuzzy variables.
    
    Args:
        x (np.array): Input data array with shape (samples, features)
        
    Returns:
        list[float]: Array of quartiles with shape (4, n_features) where each column
            contains [min, Q1, median, max] for the corresponding feature
            
    Example:
        >>> data = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
        >>> quartiles = quartile_compute(data)
        >>> print(quartiles)
        [[1. 10.]   # Min values
         [1.75 17.5] # Q1 values  
         [2.5 25.]   # Median values
         [4. 40.]]   # Max values
    """
    return np.quantile(x, [0, 0.25, 0.5, 1], axis=0)


def fixed_quantile_compute(x: np.array) -> list[float]:
    """
    Compute a fixed set of quantiles for each feature in the dataset.
    
    This function calculates a predefined set of quantiles optimized for creating
    well-distributed fuzzy partitions. The quantiles are: [0, 0.20, 0.30, 0.45, 0.55, 0.7, 0.8, 1].
    
    Args:
        x (np.array): Input data array with shape (samples, features)
        
    Returns:
        list[float]: Array of quantiles with shape (8, n_features) where each column
            contains the 8 quantile values for the corresponding feature
            
    Example:
        >>> data = np.random.normal(0, 1, (100, 2))
        >>> quantiles = fixed_quantile_compute(data)
        >>> print(quantiles.shape)
        (8, 2)
        
    Note:
        This quantile scheme is particularly useful for creating fuzzy variables
        with overlapping membership functions that provide good coverage of the data space.
    """
    return np.quantile(x, [0, 0.20, 0.30, 0.45, 0.55, 0.7, 0.8, 1], axis=0)


def partition3_quantile_compute(x: np.array) -> list[float]:
    """
    Compute quantiles for three-partition fuzzy variables.
    
    This function calculates quantiles specifically designed for creating three-partition
    fuzzy variables (typically low, medium, high). The quantiles are: [0.00, 0.20, 0.50, 0.80, 1.00].
    
    Args:
        x (np.array): Input data array with shape (samples, features)
        
    Returns:
        list[float]: Array of quantiles with shape (5, n_features) where each column
            contains the 5 quantile values for the corresponding feature
            
    Example:
        >>> data = np.random.uniform(0, 100, (1000, 3))
        >>> quantiles = partition3_quantile_compute(data)
        >>> print(quantiles.shape)
        (5, 3)
        
    Note:
        These quantiles are specifically chosen to create three overlapping trapezoidal
        membership functions that provide balanced coverage of the data range with
        appropriate overlap between adjacent fuzzy sets.
    """
    return np.quantile(x, [0, 0.20, 0.50, 0.80, 1.00], axis=0)


def compute_quantiles(x, n_partitions):
    """
    Computes the quantiles needed for n-partition fuzzy membership.

    Args:
        x: numpy array, vector of shape (samples, ).
        n_partitions: int, number of partitions.

    Returns:
        numpy array, quantiles for partitioning.
    """
    quantiles = np.linspace(0, 100, n_partitions)
    return _percentile(x, quantiles)


def _spread_is_finite(x: np.ndarray) -> bool:
    """True when ``x`` (a float array) holds no NaN or infinity and no two values are so far apart that their difference
    overflows, the cases where the interpolation of a percentile warns (once per column in ``nanpercentile``)."""
    with np.errstate(all='ignore'):
        return bool(np.isfinite(x.max() - x.min()))


def _percentile(x, quantiles):
    """
    ``np.nanpercentile(x, quantiles, axis=0)``, through ``np.percentile`` when no value is NaN or infinite and no spread overflows.

    ``nanpercentile`` takes the percentiles of a matrix one column at a time (``apply_along_axis``), dropping each
    column's NaNs. Without NaN that is ``np.percentile`` of every column with the same interpolation, so the numbers
    are the same bit for bit; any other array keeps the column-wise route (so does every warning it raises).
    """
    if (isinstance(x, np.ndarray) and x.size and x.dtype.isnative and x.dtype.itemsize in (1, 2, 4, 8) and x.dtype != np.float16
            and (x.dtype.kind in 'iu' or (x.dtype.kind == 'f' and _spread_is_finite(x)))):
        # nanpercentile moves the quantile axis in front of the columns it filled one by one: a column-major result.
        result = np.percentile(x, quantiles, axis=0)
        if result.ndim == 2:
            column_major = np.empty(result.shape[::-1], dtype=result.dtype)
            column_major[:] = result.T
            result = column_major.T
        return result
    return np.nanpercentile(x, quantiles, axis=0)


def t1_n_partition_parameters(x, n_partitions):
    """
    Partitions the fuzzy variable in n trapezoidal memberships.

    Args:
        x: numpy array, matrix of shape (samples, variables).
        n_partitions: int, number of partitions.

    Returns:
        numpy array, tensor of shape (variables, n_partitions, 4) containing the trapezoidal parameters.
    """

    trap_memberships_size = 4
    n_variables = x.shape[1]
    quantile_numbers = compute_quantiles(x, 4 + (n_partitions-2) * 2)
    
    # Initialize the array for partition parameters
    partition_parameters = np.zeros((n_variables, n_partitions, trap_memberships_size))

    for partition in range(n_partitions):
        if partition == 0:  # First partition
            partition_parameters[:, partition, 0] = quantile_numbers[0, :] - epsilon
            partition_parameters[:, partition, 1] = quantile_numbers[0, :] - epsilon
            partition_parameters[:, partition, 2] = quantile_numbers[1, :]
            partition_parameters[:, partition, 3] = quantile_numbers[2, :]
        elif partition == n_partitions - 1:  # Last partition
            partition_parameters[:, partition, 0] = quantile_numbers[-3, :]
            partition_parameters[:, partition, 1] = quantile_numbers[-2, :]
            partition_parameters[:, partition, 2] = quantile_numbers[-1, :] + epsilon
            partition_parameters[:, partition, 3] = quantile_numbers[-1, :] + epsilon
        else:  # Intermediate partitions
            partition_parameters[:, partition, 0] = quantile_numbers[1 + 2*(partition-1), :]
            partition_parameters[:, partition, 1] = quantile_numbers[1 + 2*(partition-1) + 1, :]
            partition_parameters[:, partition, 2] = quantile_numbers[1 + 2*(partition-1) + 2, :]
            partition_parameters[:, partition, 3] = quantile_numbers[1 + 2*(partition-1) + 3, :]

    return partition_parameters


def t1_n_gaussian_partition_parameters(x: np.array, n_partitions: int) -> np.array:
    """
    Partitions the fuzzy variable in n Gaussian memberships.

    Args:
        x: numpy array, matrix of shape (samples, variables).
        n_partitions: int, number of partitions.

    Returns:
        numpy array, tensor of shape (variables, n_partitions, 2) where the last dimension
            contains [mean, standard_deviation] for each Gaussian membership function.
    """
    gaussian_params_size = 2  # mean and standard deviation
    n_variables = x.shape[1]
    quantile_numbers = compute_quantiles(x, n_partitions)
    
    # Initialize the array for partition parameters
    partition_parameters = np.zeros((n_variables, n_partitions, gaussian_params_size))

    for partition in range(n_partitions):
        # Center each set at its quantile
        partition_parameters[:, partition, 0] = quantile_numbers[partition, :]  # mean
        if partition == 0:  # First partition
            # Spread based on the distance to the second next quantile
            partition_parameters[:, partition, 1] = (quantile_numbers[min(2, n_partitions - 1), :] - quantile_numbers[0, :]) / 2  # std
        elif partition == n_partitions - 1:  # Last partition
            # Spread based on the distance to the second previous quantile
            partition_parameters[:, partition, 1] = (quantile_numbers[-1, :] - quantile_numbers[max(n_partitions - 3, 0), :]) / 2  # std
        else:  # Intermediate partitions
            # Spread based on distance to adjacent quantiles
            partition_parameters[:, partition, 1] = (
                quantile_numbers[partition + 1, :] - quantile_numbers[partition - 1, :]
            ) / 2  # std

    return partition_parameters


def t2_n_partition_parameters(x, n_partitions):
    """
    Partitions the fuzzy variable in n trapezoidal memberships.

    Args:
        x: numpy array, matrix of shape (samples, variables).
        n_partitions: int, number of partitions.

    Returns:
        numpy array, tensor of shape (variables, n_partitions, 4, 2) containing the trapezoidal parameters.
    """
    trap_memberships_size = 4
    n_variables = x.shape[1]
    quantile_numbers = compute_quantiles(x, 4 + (n_partitions-2) * 2)
    
    # Initialize the array for partition parameters
    partition_parameters = np.zeros((n_variables, n_partitions, trap_memberships_size, 2))


    for partition in range(n_partitions):
        if partition == 0:  # First partition
            partition_parameters[:, partition, 0, 0] = quantile_numbers[0, :] - epsilon
            partition_parameters[:, partition, 0, 1] = quantile_numbers[0, :] - epsilon

            partition_parameters[:, partition, 1, 0] = quantile_numbers[0, :]
            partition_parameters[:, partition, 1, 1] = quantile_numbers[0, :]

            partition_parameters[:, partition, 2, 0] = quantile_numbers[1, :]
            partition_parameters[:, partition, 2, 1] = quantile_numbers[1, :]

            partition_parameters[:, partition, 3, 0] = quantile_numbers[2, :] - (quantile_numbers[2, :] - quantile_numbers[1, :]) / 2
            partition_parameters[:, partition, 3, 1] = quantile_numbers[2, :]
        elif partition == n_partitions - 1:  # Last partition
            partition_parameters[:, partition, 0, 1] = quantile_numbers[-3, :]
            partition_parameters[:, partition, 0, 0] = quantile_numbers[-3, :] + (quantile_numbers[-2, :] - quantile_numbers[-3, :]) / 2

            partition_parameters[:, partition, 1, 0] = quantile_numbers[-2, :]
            partition_parameters[:, partition, 1, 1] = quantile_numbers[-2, :]

            partition_parameters[:, partition, 2, 0] = quantile_numbers[-1, :]
            partition_parameters[:, partition, 2, 1] = quantile_numbers[-1, :]

            partition_parameters[:, partition, 3, 0] = quantile_numbers[-1, :] + epsilon
            partition_parameters[:, partition, 3, 1] = quantile_numbers[-1, :] + epsilon
        else:  # Intermediate partitions
            partition_parameters[:, partition, 0, 1] = quantile_numbers[1 + 2*(partition-1), :]
            partition_parameters[:, partition, 0, 0] = quantile_numbers[1 + 2*(partition-1), :] + (quantile_numbers[1 + 2*(partition-1) + 1, :] - quantile_numbers[1 + 2*(partition-1), :]) / 2

            partition_parameters[:, partition, 1, 0] = quantile_numbers[1 + 2*(partition-1) + 1, :]
            partition_parameters[:, partition, 1, 1] = quantile_numbers[1 + 2*(partition-1) + 1, :]

            partition_parameters[:, partition, 2, 0] = quantile_numbers[1 + 2*(partition-1) + 2, :]
            partition_parameters[:, partition, 2, 1] = quantile_numbers[1 + 2*(partition-1) + 2, :]

            partition_parameters[:, partition, 3, 0] = quantile_numbers[1 + 2*(partition-1) + 3, :] - (quantile_numbers[1 + 2*(partition-1) + 3, :] - quantile_numbers[1 + 2*(partition-1) + 2, :]) / 2
            partition_parameters[:, partition, 3, 1] = quantile_numbers[1 + 2*(partition-1) + 3, :]

    return partition_parameters


def t1_simple_triangular_partition_parameters(x: np.array) -> np.array:
    """
    Partitions the fuzzy variable in three triangular memberships.

    Args:
        x: numpy array, vector of shape (samples, ).

    Returns:
        numpy array, vector of shape (variables, 3, 3).
    """
    n_partitions = 3
    trap_memberships_size = 4
    #quantile_numbers = partition3_quantile_compute(x)
    quantile_numbers = _percentile(x, [0, 25, 50, 75, 100])
    partition_parameters = np.zeros(
        (x.shape[1], n_partitions, trap_memberships_size))
    

    for partition in range(n_partitions):
        if partition == 0: 
            partition_parameters[:, partition, 0] = quantile_numbers[0] - epsilon
            partition_parameters[:, partition, 1] = quantile_numbers[0] - epsilon
            partition_parameters[:, partition, 2] = quantile_numbers[0] - epsilon
            partition_parameters[:, partition, 3] = quantile_numbers[2]

        elif partition == 1:
            partition_parameters[:, partition, 0] = quantile_numbers[1]
            partition_parameters[:, partition, 1] = quantile_numbers[2]
            partition_parameters[:, partition, 2] = quantile_numbers[2]
            partition_parameters[:, partition, 3] = quantile_numbers[3]
        else:
            partition_parameters[:, partition, 0] = quantile_numbers[2]
            partition_parameters[:, partition, 1] = quantile_numbers[4] + epsilon
            partition_parameters[:, partition, 2] = quantile_numbers[4] + epsilon
            partition_parameters[:, partition, 3] = quantile_numbers[4] + epsilon

    
    return partition_parameters


def t1_fuzzy_partitions_dataset(x0: np.array, n_partition=3, shape='trapezoid') -> list[fs.fuzzyVariable]:
    """
    Partitions the dataset features into different fuzzy variables. Parameters are prefixed.
    Use it for simple testing and initial solution.

    Args:
        x: numpy array|pandas dataframe, shape samples x features.
        n_partition: number of partitions to use in the fuzzy variables.

    Returns:
        list of fuzzy variables.
    """
    if n_partition == 3:
        partition_names = ['Low', 'Medium', 'High']
    elif n_partition == 5:
        partition_names = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    else:
        partition_names = [str(ix) for ix in range(n_partition)]

    try:
        fv_names = x0.columns
        x = x0.values
    except AttributeError:
        fv_names = [str(ix) for ix in range(x0.shape[1])]
        x = x0

    mins = np.nanmin(x, axis=0)
    maxs = np.nanmax(x, axis=0)

    if shape == 'trapezoid':
        fz_memberships = t1_n_partition_parameters(x, n_partitions=n_partition)
    elif shape == 'gaussian':
        fz_memberships = t1_n_gaussian_partition_parameters(x, n_partitions=n_partition)
    elif shape == 'triangular':
        if n_partition == 3:
            fz_memberships = t1_simple_triangular_partition_parameters(x)
        else:
            raise ValueError('Triangular partitions must be 3')
    else:
        raise ValueError('Shape not recognized, it must be either trapezoid, gaussian, or triangular')
    
    res = []
    for fz_parameter in range(fz_memberships.shape[0]):
        if shape == 'trapezoid':
            fzs = [fs.FS(partition_names[ix], fz_memberships[fz_parameter, ix, :], [
                         mins[fz_parameter], maxs[fz_parameter]]) for ix in range(fz_memberships.shape[1])]
        elif shape == 'gaussian':
            fzs = [fs.gaussianFS(partition_names[ix], fz_memberships[fz_parameter, ix, :], [
                         mins[fz_parameter], maxs[fz_parameter]]) for ix in range(fz_memberships.shape[1])]
        elif shape == 'triangular':  # pragma: no branch - shape was validated above
            fzs = [fs.triangularFS(partition_names[ix], fz_memberships[fz_parameter, ix, :], [
                         mins[fz_parameter], maxs[fz_parameter]]) for ix in range(fz_memberships.shape[1])]
        res.append(fs.fuzzyVariable(fv_names[fz_parameter], fzs))


    return res


def t2_fuzzy_partitions_dataset(x0: np.array, n_partition=3,  shape='trapezoid') -> list[fs.fuzzyVariable]:
    """
    Partitions the dataset features into different fuzzy variables using iv fuzzy sets. Parameters are prefixed.
    Use it for simple testing and initial solution.

    Args:
        x: numpy array|pandas dataframe, shape samples x features.
        n_partition: number of partitions to use in the fuzzy variables.

    Returns:
        list of fuzzy variables.
    """
    if n_partition == 3:
        partition_names = ['Low', 'Medium', 'High']
    elif n_partition == 5:
        partition_names = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    else:
        partition_names = [str(ix) for ix in range(n_partition)]

    try:
        fv_names = x0.columns
        x = x0.values
    except AttributeError:
        fv_names = [str(ix) for ix in range(x0.shape[1])]
        x = x0

    mins = np.nanmin(x, axis=0)
    maxs = np.nanmax(x, axis=0)
    fz_memberships = t2_n_partition_parameters(x, n_partition)
    res = []
    for fz_parameter in range(fz_memberships.shape[0]):
        fzs = [fs.IVFS(partition_names[ix], fz_memberships[fz_parameter, ix, :, 0], fz_memberships[fz_parameter, ix, :, 1], [
                       mins[fz_parameter], maxs[fz_parameter]], lower_height=1.0) for ix in range(fz_memberships.shape[1])]
        res.append(fs.fuzzyVariable(fv_names[fz_parameter], fzs))

    return res


def gt2_fuzzy_partitions_dataset(x0: np.array, resolution_exp:int=2, n_partition=3,  shape='trapezoid') -> list[fs.fuzzyVariable]:
    """
    Partitions the dataset features into different fuzzy variables using gt2 fuzzy sets. Parameters are prefixed.
    Use it for simple testing and initial solution.

    Args:
        x: numpy array|pandas dataframe, shape samples x features.
        resolution_exp: exponent of the resolution of the partition. Default is 2, which means 0.01. (Number of significant decimals)
        n_partition: number of partitions to use in the fuzzy variables.

    Returns:
        list of fuzzy variables.
    """
    try:
        fv_names = x0.columns
        x = x0.values
    except AttributeError:
        fv_names = [str(ix) for ix in range(x0.shape[1])]
        x = x0

    mins = np.min(x, axis=0)
    maxs = np.max(x, axis=0)
    iv_simple_partition = t2_fuzzy_partitions_dataset(x, n_partition=n_partition, shape=shape)
    resolution = 10.0**-np.abs(resolution_exp)
    res = []
    # We iterate through all possible variables
    for ix_var, fz_var in enumerate(iv_simple_partition):
        domain_resolution = np.arange(
            mins[ix_var], maxs[ix_var] + resolution, resolution)
        fzs = []
        for ix_lv, fz_lv in enumerate(fz_var.get_linguistic_variables()):
            memberships = fz_lv.membership(domain_resolution)
            fs_domain = {}
            for ix_z, x in enumerate(domain_resolution):
                membership_z = memberships[ix_z]
                fs_domain[x] = fs.FS(str(x), [membership_z[0], np.mean(
                   membership_z), np.mean(membership_z), membership_z[1]], [0.0, 1.0])

            fzs.append(fs.GT2(fz_lv.name, fs_domain, [
                       mins[ix_var], maxs[ix_var]], significant_decimals=np.abs(resolution_exp), unit_resolution=0.01))

        res.append(fs.fuzzyVariable(fv_names[ix_var], fzs))

    return res


#: Rows tested before the columns of a numeric array are read in full, and elements per block of columns read in full.
_MASK_PREFIX_ROWS = 64
_MASK_BLOCK_ELEMENTS = 1 << 20


def _distinct_values(values: np.ndarray) -> np.ndarray:
    """Number of distinct non-NaN values of each column of the 2-D array ``values`` (0.0 and -0.0 are one value, as
    in ``pandas.Series.nunique``)."""
    ordered = np.sort(values, axis=0)             # NaN sorts last, so the non-NaN values of a column come first
    if ordered.dtype.kind != 'f':
        return 1 + np.count_nonzero(ordered[1:] != ordered[:-1], axis=0)
    valid = ~np.isnan(ordered)
    return valid[0].astype(int) + np.count_nonzero((ordered[1:] != ordered[:-1]) & valid[1:], axis=0)


def _whole_columns(values: np.ndarray) -> np.ndarray:
    """Columns of the 2-D numeric array ``values`` whose non-NaN values all satisfy ``floor(x) == x`` (infinities do)."""
    if values.dtype.kind != 'f':
        return np.ones(values.shape[1], dtype=bool)
    return ~np.any((np.floor(values) != values) & ~np.isnan(values), axis=0)


def _numeric_categorical_mask(X: np.ndarray, max_unique_numeric: int) -> Optional[np.ndarray]:
    """
    :func:`detect_categorical_mask` of a 2-D integer or float32 / float64 array without building a DataFrame, or None
    for any other array (booleans, objects, strings, dates...), which the pandas route reads.

    Only a column whose non-NaN values are all whole numbers and take at most ``max_unique_numeric`` different
    values can be categorical, so the first rows are tested for both conditions, and only the columns that pass
    are read in full, a block of columns at a time (counting and comparing values are order-safe: the mask is
    made of integers).
    """
    if X.ndim != 2 or X.dtype.kind not in 'iuf' or not X.dtype.isnative or X.dtype.itemsize not in (1, 2, 4, 8) or X.dtype == np.float16:
        return None
    n_rows, n_columns = X.shape
    mask = np.zeros(n_columns, dtype=int)
    if n_rows == 0 or n_columns == 0:
        return mask
    prefix = X[:_MASK_PREFIX_ROWS]
    candidates = np.flatnonzero(_whole_columns(prefix) & (_distinct_values(prefix) <= max_unique_numeric))
    step = max(1, _MASK_BLOCK_ELEMENTS // n_rows)
    for first in range(0, len(candidates), step):
        chosen = candidates[first:first + step]
        block = X[:, chosen]
        whole = _whole_columns(block)
        chosen, block = chosen[whole], block[:, whole]
        if not len(chosen):
            continue
        counts = _distinct_values(block)
        if block.dtype.kind == 'f':
            counts = np.where(np.isnan(block).all(axis=0), 0, counts)    # a column of NaNs has no values: not categorical
        mask[chosen] = np.where(counts <= max_unique_numeric, counts, 0)
    return mask


def detect_categorical_mask(X, max_unique_numeric: int = 5) -> np.array:
    """
    Detect which variables of a dataset should be treated as categorical.

    A variable is categorical when its values are not numeric (strings, pandas
    categories or booleans), or when it only takes whole numbers and at most
    ``max_unique_numeric`` different ones. The latter covers flags like a 0/1
    indicator, for which a quantile-based numerical partition is degenerate.

    Args:
        X (np.array or pd.DataFrame): Input data with shape (samples, features).
        max_unique_numeric (int, optional): Maximum number of different values a
            whole-numbered variable can take and still be considered categorical.
            Default is 5.

    Returns:
        np.array: One entry per variable, in the order of the columns of X: the
            number of categories for the categorical variables and 0 for the
            numerical ones. Suitable as the ``categorical_mask`` argument of
            :func:`construct_partitions`.

    Note:
        Missing values are ignored when counting categories, so a variable is
        never categorical because of its NaNs alone.
    """
    if isinstance(X, pd.DataFrame):
        frame = X
    else:
        X = np.asarray(X)
        mask = _numeric_categorical_mask(X, max_unique_numeric)
        if mask is not None:
            return mask
        frame = pd.DataFrame(X)
    # A frame built from an object array carries no per column dtype yet.
    frame = frame.infer_objects()
    mask = np.zeros(frame.shape[1], dtype=int)

    for ix in range(frame.shape[1]):
        values = frame.iloc[:, ix].dropna()
        if len(values) == 0:
            continue

        n_unique = values.nunique()
        if not pd.api.types.is_numeric_dtype(values):
            mask[ix] = n_unique
        elif n_unique <= max_unique_numeric:
            numeric = values.to_numpy()
            if np.all(np.floor(numeric) == numeric):
                mask[ix] = n_unique

    return mask


def construct_partitions(X : np.array, fz_type_studied:fs.FUZZY_SETS=fs.FUZZY_SETS.t1, categorical_mask: np.array=None, n_partitions=3, shape='trapezoid', detect_categorical: bool=True) -> list[fs.fuzzyVariable]:
    """
    Create a list of fuzzy variables from data with automatic partitioning.
    
    This function automatically creates fuzzy variables from the input data by computing
    appropriate quantiles and creating membership functions. It supports both numerical
    and categorical variables.
    
    Args:
        X (np.array or pd.DataFrame): Input data with shape (samples, features).
            Can be either a numpy array or pandas DataFrame.
        fz_type_studied (fs.FUZZY_SETS): Type of fuzzy sets to create (t1, t2, or gt2).
        categorical_mask (list, optional): Boolean mask indicating which variables are 
            categorical. If None, the mask is detected from the data, unless
            detect_categorical is False, in which case all variables are treated
            as numerical.
        n_partitions (int, optional): Number of partitions (fuzzy sets) to create 
            for each numerical variable. Default is 3.
        detect_categorical (bool, optional): If True (default) and no categorical_mask
            is given, detect the categorical variables of X with
            :func:`detect_categorical_mask`. Ignored when categorical_mask is given.
            
    Returns:
        list: List of fuzzyVariable objects, one for each feature in the input data.
            Each variable contains the appropriate number of fuzzy sets with 
            membership functions fitted to the data distribution.
            
    Example:
        >>> X = np.random.normal(0, 1, (100, 3))
        >>> lvs = create_fuzzy_variables(X, fs.FUZZY_SETS.t1, n_partitions=3)
        >>> print(len(lvs))  # Should print 3
        >>> print(len(lvs[0]))  # Should print 3 (number of fuzzy sets)
        
    Note:
        - For numerical variables, trapezoidal membership functions are created
        - For categorical variables, one fuzzy set is created per unique category
        - The function automatically handles feature naming from DataFrame columns
    """
    if categorical_mask is None and detect_categorical:
        detected = detect_categorical_mask(X)
        # Left as None when nothing is categorical, so a dataset without
        # categorical variables is partitioned exactly as it was before.
        if np.any(detected > 0):
            categorical_mask = detected

    if isinstance(X, pd.DataFrame):
        feat_names = X.columns
        X = X.values
    else:
        feat_names = [str(ix) for ix in range(X.shape[1])]

    # Get the X dataframe without the categorical variables
    if categorical_mask is not None:
        X_numerical = X[:, np.logical_not(np.array(categorical_mask) > 0)]
    else:
        X_numerical = X

    if categorical_mask is None or sum(np.logical_not(categorical_mask)) > 0: 
        if fz_type_studied == fs.FUZZY_SETS.t1:
            precomputed_partitions = t1_fuzzy_partitions_dataset(X_numerical, n_partitions, shape)
        elif fz_type_studied == fs.FUZZY_SETS.t2:
            precomputed_partitions = t2_fuzzy_partitions_dataset(X_numerical, n_partitions, shape)
        elif fz_type_studied == fs.FUZZY_SETS.gt2:
            precomputed_partitions = gt2_fuzzy_partitions_dataset(X_numerical, n_partition=n_partitions, shape=shape)
        else:

            raise ValueError('Fuzzy set type not recognized')


    if categorical_mask is not None:
        # Reorder the partitions so that they follow the same order as in the original X.
        # The names are set from feat_names below.
        precomputed_partitions_aux = []
        for ix, elem in enumerate(categorical_mask):
            if elem:
                precomputed_partitions_aux.append(construct_crisp_categorical_partition(X[:, ix], str(ix), fz_type_studied))
            else:
                precomputed_partitions_aux.append(precomputed_partitions.pop(0))

        precomputed_partitions = precomputed_partitions_aux

    for ix, partition in enumerate(precomputed_partitions):
        partition.name = feat_names[ix]

    return precomputed_partitions


def construct_breakpoint_partition(name: str, term_names: list[str], breakpoints: list[float], domain: list[float],
                                   transition, units: str = None) -> fs.fuzzyVariable:
    """
    Creates a Type-1 fuzzy variable whose terms follow user-given breakpoints, such as the official bands of an index.

    The terms are trapezoids in order of increasing value. The first and the last are shoulders that
    extend to the ends of ``domain``. Around each breakpoint two neighbouring terms cross over a linear
    ramp of width ``transition``, centred on the breakpoint, so both reach 0.5 there and their memberships
    add up to 1 along the ramp.

    Args:
        name: name of the fuzzy variable.
        term_names: names of the terms, from the lowest values to the highest. At least two.
        breakpoints: strictly increasing boundaries between consecutive terms, one fewer than the terms.
        domain: [lower, upper] limits of the variable. Inputs outside are clipped to them, so the
            shoulders keep their membership beyond the limits.
        transition: width of the crossover ramp: a positive number for all breakpoints or one per breakpoint.
            Each ramp must stay inside the domain and must not overlap the next one.
        units: optional units of the variable, for display.

    Returns:
        a fuzzy variable with one trapezoidal fuzzy set per term, usable as an element of ``linguistic_variables``.

    Raises:
        ValueError: if the number of terms or breakpoints does not match, the breakpoints are not
            increasing, or the ramps do not fit.

    Example:
        >>> bands = construct_breakpoint_partition('NO2', ['Low', 'Medium', 'High'], [40, 90], [0, 400], transition=10)
        >>> bands.compute_memberships(np.array([20, 40, 200])).round(2).tolist()
        [[1.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]]
    """
    breakpoints = np.asarray(breakpoints, dtype=float)
    if len(term_names) < 2 or breakpoints.ndim != 1 or len(breakpoints) != len(term_names) - 1:
        raise ValueError('There must be at least two terms and exactly one breakpoint between each pair.')
    if len(domain) != 2 or not np.all(np.isfinite(domain)) or not np.all(np.isfinite(breakpoints)):
        raise ValueError('The domain must be [lower, upper] and the breakpoints finite.')
    if np.any(np.diff(breakpoints) <= 0):
        raise ValueError('The breakpoints must be strictly increasing.')
    widths = np.broadcast_to(np.asarray(transition, dtype=float), breakpoints.shape)
    if np.any(~(widths > 0)):
        raise ValueError('The transition width must be positive.')
    starts, ends = breakpoints - widths / 2, breakpoints + widths / 2
    if starts[0] < domain[0] or ends[-1] > domain[1] or np.any(starts[1:] < ends[:-1]):
        raise ValueError('Each transition must lie inside the domain and not overlap the next one.')

    domain = [float(domain[0]), float(domain[1])]
    # A shoulder repeats its outer point, as the quantile partitions do.
    parameters = [[domain[0], domain[0], starts[0], ends[0]]]
    parameters += [[starts[ix - 1], ends[ix - 1], starts[ix], ends[ix]] for ix in range(1, len(breakpoints))]
    parameters.append([starts[-1], ends[-1], domain[1], domain[1]])
    sets = [fs.FS(str(term), [float(value) for value in params], domain)
            for term, params in zip(term_names, parameters)]
    return fs.fuzzyVariable(name, sets, units)


def construct_crisp_categorical_partition(x: np.array, name: str, fz_type_studied: fs.FUZZY_SETS) -> fs.fuzzyVariable:
    """
    Creates a fuzzy variable for a categorical feature. 

    Args:
        x: array with values of the categorical variable.

    Returns:
        a fuzzy variable that works as a categorical crips variable (each fuzzy set is 1 exactly on each class value, and 0 on the rest).

    Args:
        name: name of the fuzzy variable.
            fz_type_studied: fuzzy set type studied.
    """
    possible_values = np.unique(x[~pd.isna(x)])
    fuzzy_sets = []

    # Create a fuzzy sets for each possible value
    for ix, value in enumerate(possible_values):

        if fz_type_studied == fs.FUZZY_SETS.t1:
            aux = fs.categoricalFS(str(value), value)
        else:
            # Type-2 and general Type-2 variables share the interval categorical set.
            aux = fs.categoricalIVFS(str(value), value)

        fuzzy_sets.append(aux)

    return fs.fuzzyVariable(name, fuzzy_sets)
    

def mcc_loss(ruleBase: rules.RuleBase, X:np.array, y:np.array, tolerance:float, alpha:float=0.99, beta:float=0.0125, gamma:float=0.0125, precomputed_truth=None) -> float:

        """
        Fitness function for the optimization problem. Uses only the MCC, ignores the size penalization terms.

        Args:
            ruleBase: RuleBase object
            X: array of train samples. X shape = (n_samples, n_features)
            y: array of train labels. y shape = (n_samples,)
            tolerance: float. Tolerance for the size evaluation.
            alpha: ignored.
            beta: ignored.
            gamma: ignored.

        Returns:
            float. Fitness value.
        """
        ev_object = evr.evalRuleBase(ruleBase, X, y, precomputed_truth=precomputed_truth)
        ev_object.add_rule_weights()

        score_acc = ev_object.classification_eval()
        
        return score_acc


def validate_partitions(X, fuzzy_partitions: list[fs.fuzzyVariable], categorical_mask: np.array=None, verbose:bool=False) -> list[bool]:
    """
    Validates the partitions of the fuzzy variables. Checks that the partitions are valid and that they cover the whole range of the data.

    Args:
        X: numpy array, shape samples x features.
        fuzzy_partitions: list of fuzzy variables.
        categorical_mask: boolean mask vector that indicates for each variable if its categorical or not.

    Returns:
        list with one entry per fuzzy variable, in the same order: True if the variable
            is valid, False otherwise. A variable that has no validation to run, either because it
            is categorical or because it is not Type-1, reports True.
    """
    if isinstance(X, pd.DataFrame):
        X = X.values
    res = []

    # One entry per variable, so that res[ix] always answers for fuzzy_partitions[ix].
    for ix, fz in enumerate(fuzzy_partitions):
        if categorical_mask is not None and categorical_mask[ix]:
            res.append(True)  # Categorical variables are valid by definition
            continue
        if verbose:
            print(f'Validating fuzzy variable {fz.name}...')
        try:
            res.append(fz.validate(X[:, ix], verbose))
        except NotImplementedError as error:
            # Type-2 variables have no validation to run.
            if verbose:
                print(f'Skipping fuzzy variable {fz.name}: {error}')
            res.append(True)

    return res
