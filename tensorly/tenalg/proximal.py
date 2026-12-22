import numpy as np

import tensorly as tl


def validate_constraints(
    non_negative=None,
    l1_reg=None,
    group_lasso=None,
    l2_reg=None,
    l2_square_reg=None,
    unimodality=None,
    normalize=None,
    simplex=None,
    normalized_sparsity=None,
    soft_sparsity=None,
    smoothness=None,
    monotonicity=None,
    hard_sparsity=None,
    n_const=1,
    order=0,
):
    """
    Validates input constraints for constrained parafac decomposition and returns a constraint and a parameter for
    proximal operator.

    Parameters
    ----------
    non_negative : bool or dictionary
        This constraint is clipping negative values to '0'.
        If it is True, non-negative constraint is applied to all modes.
    l1_reg : float or list or dictionary, optional
        Penalizes the factor with the l1 norm using the input value as regularization parameter.
    group_lasso : float or list or dictionary, optional
        Penalizes each row of the factor with the given group lasso regularization parameter.
    l2_reg : float or list or dictionary, optional
        Penalizes the factor with the l2 norm using the input value as regularization parameter.
    l2_square_reg : float or list or dictionary, optional
        Penalizes the factor with the l2 square norm using the input value as regularization parameter.
    unimodality : bool or dictionary, optional
        If it is True, unimodality constraint is applied to all modes.
        Applied to each column seperately.
    normalize : bool or dictionary, optional
        This constraint divides all the values by maximum value of the input array.
        If it is True, normalize constraint is applied to all modes.
    simplex : float or list or dictionary, optional
        Projects on the simplex with the given parameter
        Applied to each column seperately.
    normalized_sparsity : float or list or dictionary, optional
        Normalizes with the norm after hard thresholding
    soft_sparsity : float or list or dictionary, optional
        Impose that the columns of factors have L1 norm bounded by a user-defined threshold.
    smoothness : float or list or dictionary, optional
        Optimizes the factors by solving a banded system
    monotonicity : bool or dictionary, optional
        Projects columns to monotonically increasing distribution
        Applied to each column seperately.
        If it is True, monotonicity constraint is applied to all modes.
    hard_sparsity : float or list or dictionary, optional
        Hard thresholding: keeps the given number of largest-magnitude entries
    n_const : int
        Number of constraints. If it is None, function returns input tensor.
        Default : 1
    order : int
        Specifies which constraint to implement if several constraints are selected as input
        Default : 0

    Returns
    -------
    constraint : string
        Name of the constraint for mode ``order`` (None if unconstrained).
    parameter : float, bool or None
        Parameter of the corresponding proximal operator.
    """
    constraints = [None] * n_const
    parameters = [None] * n_const

    constraints_list = [
        non_negative,
        l1_reg,
        group_lasso,
        l2_reg,
        l2_square_reg,
        unimodality,
        normalize,
        simplex,
        normalized_sparsity,
        soft_sparsity,
        smoothness,
        monotonicity,
        hard_sparsity,
    ]

    constraints_names = [
        "non_negative",
        "l1_reg",
        "group_lasso",
        "l2_reg",
        "l2_square_reg",
        "unimodality",
        "normalize",
        "simplex",
        "normalized_sparsity",
        "soft_sparsity",
        "smoothness",
        "monotonicity",
        "hard_sparsity",
    ]

    # Checking that no mode is constrained twice
    modes_constrained = set()
    for each_constraint in constraints_list:
        if each_constraint:
            if isinstance(each_constraint, dict):
                for mode in each_constraint:
                    if mode in modes_constrained:
                        raise ValueError(
                            "You selected two constraints for the same mode. Consider to check your input"
                        )
                    modes_constrained.add(mode)
            elif isinstance(each_constraint, list):
                for mode in range(len(each_constraint)):
                    if each_constraint[mode]:
                        if mode in modes_constrained:
                            raise ValueError(
                                "You selected two constraints for the same mode. Consider to check your input"
                            )
                        modes_constrained.add(mode)
            else:  # each_constraint is a float or int applied to all modes
                if len(modes_constrained) > 0:
                    raise ValueError(
                        "You selected two constraints for the same mode. Consider to check your input"
                    )
                for i in range(n_const):
                    modes_constrained.add(i)

    def registrer_constraint(list_or_dict_or_float, name_constraint):
        if isinstance(list_or_dict_or_float, dict):
            modes = list(list_or_dict_or_float)
            for i in range(len(modes)):
                constraints[modes[i]] = name_constraint
                parameters[modes[i]] = list_or_dict_or_float[modes[i]]
        else:
            for i in range(len(constraints)):
                if isinstance(list_or_dict_or_float, list):
                    if not list_or_dict_or_float[i]:
                        continue
                    parameters[i] = list_or_dict_or_float[i]
                else:
                    parameters[i] = list_or_dict_or_float
                constraints[i] = name_constraint

    for each_constraint, each_name in zip(constraints_list, constraints_names):
        if each_constraint:
            registrer_constraint(each_constraint, each_name)

    return constraints[order], parameters[order]


def proximal_operator(
    tensor,
    non_negative=None,
    l1_reg=None,
    group_lasso=None,
    l2_reg=None,
    l2_square_reg=None,
    unimodality=None,
    normalize=None,
    simplex=None,
    normalized_sparsity=None,
    soft_sparsity=None,
    smoothness=None,
    monotonicity=None,
    hard_sparsity=None,
    n_const=1,
    order=0,
):
    """
    Proximal operator solves a convex optimization problem. Let f be a
    convex proper lower-semicontinuous function, the proximal operator of f is :math:`\\operatorname{argmin}_x \\left(f(x) + \\frac{1}{2}||x - v||_2^2\\right)`.
    This operator can be used to solve constrained optimization problems as a generalization to projections on convex sets.
    Therefore, proximal gradients are used for constrained tensor decomposition problems in the literature [1]_, [2]_.

    Only one constraint is applied per call. Each constraint argument can be given as a single value
    (applied to all ``n_const`` modes), a list (one value per mode, falsy entries mean no constraint)
    or a dictionary ``{mode: value}``. ``order`` selects the mode whose constraint is applied.
    A mode cannot be given two different constraints.

    Parameters
    ----------
    tensor : ndarray
    non_negative : bool or dictionary
        This constraint is clipping negative values to '0'.
        If it is True, non-negative constraint is applied to all modes.
    l1_reg : float or list or dictionary, optional
        Penalizes the factor with the l1 norm using the given regularizer (soft thresholding).
    group_lasso : float or list or dictionary, optional
        Penalizes each row of the factor with the given group lasso regularizer,
        following Yuan and Lin [3]_.
    l2_reg : float or list or dictionary, optional
        Penalizes the factor with the l2 norm using the given regularizer (block soft thresholding).
    l2_square_reg : float or list or dictionary, optional
        Penalizes the factor with the squared l2 norm using the given regularizer.
    unimodality : bool or dictionary, optional
        If it is True, unimodality constraint is applied to all modes.
        Applied to each column seperately.
    normalize : bool or dictionary, optional
        This constraint divides all the values by maximum value of the input array.
        If it is True, normalize constraint is applied to all modes.
    simplex : float or list or dictionary, optional
        Projects on the simplex with the given parameter
        Applied to each column seperately.
    normalized_sparsity : float or list or dictionary, optional
        Normalizes with the norm after hard thresholding
    soft_sparsity : float or list or dictionary, optional
        Projects onto the l1 ball of the given radius, using soft thresholding
    smoothness : float or list or dictionary, optional
        Optimizes the factors by solving a banded system
    monotonicity : bool or dictionary, optional
        Projects columns to monotonically increasing distribution
        Applied to each column seperately.
        If it is True, monotonicity constraint is applied to all modes.
    hard_sparsity : float or list or dictionary, optional
        Hard thresholding: keeps the given number of largest-magnitude entries
    n_const : int
        Number of constraints. If it is None, function returns input tensor.
        Default : 1
    order : int
        Specifies which constraint to implement if several constraints are selected as input
        Default : 0

    Returns
    -------
    tensor : updated tensor according to the selected constraint, which is the solution of the optimization problem above.
             If constraint is None, function returns the same tensor.

    References
    ----------
    .. [1]: Moreau, J. J. (1962). Fonctions convexes duales et points proximaux dans un espace hilbertien.
            Comptes rendus hebdomadaires des séances de l'Académie des sciences, 255, 2897-2899.
    .. [2]: Parikh, N., & Boyd, S. (2014). Proximal algorithms.
            Foundations and Trends in optimization, 1(3), 127-239.
    .. [3] Yuan, M. and Lin, Y. (2006). Model selection and estimation in
           regression with grouped variables. Journal of the Royal Statistical
           Society: Series B, 68(1), 49-67.
    """
    if n_const is None:
        return tensor
    constraint, parameter = validate_constraints(
        non_negative=non_negative,
        l1_reg=l1_reg,
        group_lasso=group_lasso,
        l2_reg=l2_reg,
        l2_square_reg=l2_square_reg,
        unimodality=unimodality,
        normalize=normalize,
        simplex=simplex,
        normalized_sparsity=normalized_sparsity,
        soft_sparsity=soft_sparsity,
        smoothness=smoothness,
        monotonicity=monotonicity,
        hard_sparsity=hard_sparsity,
        n_const=n_const,
        order=order,
    )
    if constraint is None:
        return tensor
    elif constraint == "non_negative":
        return tl.clip(tensor, 0, tl.max(tensor))
    elif constraint == "l1_reg":
        return soft_thresholding(tensor, parameter)
    elif constraint == "group_lasso":
        return group_lasso_prox(tensor, parameter)
    elif constraint == "l2_reg":
        return l2_prox(tensor, parameter)
    elif constraint == "l2_square_reg":
        return l2_square_prox(tensor, parameter)
    elif constraint == "unimodality":
        return unimodality_prox(tensor)
    elif constraint == "normalize":
        return tensor / tl.max(tl.abs(tensor))
    elif constraint == "simplex":
        return simplex_prox(tensor, parameter)
    elif constraint == "normalized_sparsity":
        return normalized_sparsity_prox(tensor, parameter)
    elif constraint == "soft_sparsity":
        return soft_sparsity_prox(tensor, parameter)
    elif constraint == "smoothness":
        return smoothness_prox(tensor, parameter)
    elif constraint == "monotonicity":
        return monotonicity_prox(tensor)
    elif constraint == "hard_sparsity":
        return hard_thresholding(tensor, parameter)
    else:
        raise RuntimeError("Invalid constraint name")


def smoothness_prox(tensor, regularizer):
    """Proximal operator for smoothness

    Solves the tridiagonal system ``(I + regularizer * L) x = tensor`` where ``L`` is the
    1D second-difference operator along the first axis, which smooths each column.

    Parameters
    ----------
    tensor : ndarray
    regularizer : float
        Smoothness strength

    Returns
    -------
    ndarray

    """
    diag_matrix = tl.tensor(
        tl.diag(2 * regularizer * tl.ones(tl.shape(tensor)[0]) + 1)
        + tl.diag(-regularizer * tl.ones(tl.shape(tensor)[0] - 1), k=-1)
        + tl.diag(-regularizer * tl.ones(tl.shape(tensor)[0] - 1), k=1),
        **tl.context(tensor),
    )
    return tl.solve(diag_matrix, tensor)


def monotonicity_prox(tensor, decreasing=False):
    """
    This function projects each column of the input array on the set of arrays so that
          x[1] <= x[2] <= ... <= x[n] (decreasing=False)
                        or
          x[1] >= x[2] >= ... >= x[n] (decreasing=True)
    is satisfied columnwise.

    Parameters
    ----------
    tensor : ndarray
    decreasing : bool, optional
        If it is True, function returns columnwise
        monotone decreasing tensor. Otherwise, returned array
        will be monotone increasing.
        Default: False

    Returns
    -------
    ndarray
          A tensor of which columns' are monotonic.

    References
    ----------
    .. [1]: G. Chierchia, E. Chouzenoux, P. L. Combettes, and J.-C. Pesquet
            "The Proximity Operator Repository. User's guide"
    """
    if tl.ndim(tensor) == 1:
        tensor = tl.reshape(tensor, [tl.shape(tensor)[0], 1])
    elif tl.ndim(tensor) > 2:
        raise ValueError(
            "Monotonicity prox doesn't support an input which has more than 2 dimensions."
        )
    tensor_mon = tl.copy(tensor)
    if decreasing:
        tensor_mon = tl.flip(tensor_mon, axis=0)
    row, column = tl.shape(tensor_mon)
    cum_sum = tl.cumsum(tensor_mon, axis=0)
    for j in range(column):
        # entries below the diagonal must not take part in the max below, so
        # they are -inf instead of 0 (which would clip negative values)
        assisted_tensor = tl.ones([row, row]) * -float("inf")
        for i in range(row):
            if i == 0:
                assisted_tensor = tl.index_update(
                    assisted_tensor,
                    tl.index[i, i:],
                    cum_sum[i:, j]
                    / tl.tensor(tl.arange(row - i) + 1, **tl.context(tensor)),
                )
            else:
                assisted_tensor = tl.index_update(
                    assisted_tensor,
                    tl.index[i, i:],
                    (cum_sum[i:, j] - cum_sum[i - 1, j])
                    / tl.tensor(tl.arange(row - i) + 1, **tl.context(tensor)),
                )
        tensor_mon = tl.index_update(
            tensor_mon, tl.index[:, j], tl.max(assisted_tensor, axis=0)
        )
        for i in reversed(range(row - 1)):
            if tensor_mon[i, j] > tensor_mon[i + 1, j]:
                tensor_mon = tl.index_update(
                    tensor_mon, tl.index[i, j], tensor_mon[i + 1, j]
                )
    if decreasing:
        tensor_mon = tl.flip(tensor_mon, axis=0)
    return tensor_mon


def unimodality_prox(tensor):
    """
    This function projects each column of the input array on the set of arrays so that
          x[1] <= x[2] <= ... <= x[j] >= x[j+1] >= ... >= x[n]
    is satisfied columnwise.

    Parameters
    ----------
    tensor : ndarray

    Returns
    -------
    ndarray
         A tensor of which columns' distribution are unimodal.

    References
    ----------
    .. [1]: Bro, R., & Sidiropoulos, N. D. (1998). Least squares algorithms under
            unimodality and non‐negativity constraints. Journal of Chemometrics:
            A Journal of the Chemometrics Society, 12(4), 223-247.
    """
    if tl.ndim(tensor) == 1:
        tensor = tl.vec_to_tensor(tensor, [tl.shape(tensor)[0], 1])
    elif tl.ndim(tensor) > 2:
        raise ValueError(
            "Unimodality prox doesn't support an input which has more than 2 dimensions."
        )

    values = tl.to_numpy(tensor)
    tensor_unimodal = np.stack(
        [_unimodal_regression(values[:, i]) for i in range(values.shape[1])], axis=1
    )
    return tl.tensor(tensor_unimodal, **tl.context(tensor))


def _prefix_isotonic_errors(y):
    """Squared errors of the isotonic regressions of all the prefixes of ``y``.

    ``errors[j]`` is the error of the isotonic regression of ``y[: j + 1]``, computed
    for every ``j`` in a single pass of the pool-adjacent-violators algorithm.
    """
    means, weights = [], []
    sum_squares, fit_squares = 0.0, 0.0
    errors = np.empty(len(y))
    for j, value in enumerate(y):
        mean, weight = float(value), 1
        sum_squares += mean * mean
        while means and means[-1] >= mean:
            block_mean, block_weight = means.pop(), weights.pop()
            fit_squares -= block_weight * block_mean * block_mean
            mean = (block_mean * block_weight + mean * weight) / (block_weight + weight)
            weight += block_weight
        means.append(mean)
        weights.append(weight)
        fit_squares += weight * mean * mean
        errors[j] = sum_squares - fit_squares
    return errors


def _isotonic_regression(y):
    """Least squares non-decreasing fit of ``y`` (pool-adjacent-violators)."""
    means, weights = [], []
    for value in y:
        mean, weight = float(value), 1
        while means and means[-1] >= mean:
            block_mean, block_weight = means.pop(), weights.pop()
            mean = (block_mean * block_weight + mean * weight) / (block_weight + weight)
            weight += block_weight
        means.append(mean)
        weights.append(weight)
    return np.repeat(means, weights)


def _unimodal_regression(y):
    """Least squares unimodal fit of the vector ``y``.

    The fit is non-decreasing up to a peak and non-increasing after it. For each
    candidate peak ``j``, the error is that of the isotonic regression of
    ``y[: j + 1]`` plus that of the antitonic regression of ``y[j + 1 :]``. The best
    peak is selected and both parts are fitted separately (see Stout, "Unimodal
    regression via prefix isotonic regression", 2008).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    increasing_errors = _prefix_isotonic_errors(y)
    # decreasing_errors[j] is the error of the antitonic regression of y[j:]
    decreasing_errors = _prefix_isotonic_errors(y[::-1])[::-1]
    total = increasing_errors + np.append(decreasing_errors[1:], 0.0)
    peak = int(np.argmin(total))
    increasing = _isotonic_regression(y[: peak + 1])
    decreasing = -_isotonic_regression(-y[peak + 1 :])
    return np.concatenate([increasing, decreasing])


def l2_square_prox(tensor, regularizer):
    """
    Proximal operator of (regularizer * ||.||_2^2) (squared l2 norm).

    Parameters
    ----------
    tensor : ndarray
    regularizer : float

    Returns
    -------
    ndarray

    References
    ----------
    .. [1]: Combettes, P. L., & Pesquet, J. C. (2011). Proximal splitting methods in signal processing.
            In Fixed-point algorithms for inverse problems in science and engineering (pp. 185-212).
            Springer, New York, NY.
    """
    return tensor / (1 + 2 * regularizer)


def l2_prox(tensor, regularizer):
    """
    Proximal operator of (regularizer*|| ||_2) (l2 norm).

    This proximal operator is sometimes called block soft thresholding.

    Parameters
    ----------
    tensor : ndarray
    regularizer : float

    Returns
    -------
    ndarray

    Notes
    -----
    .. math::
        \\begin{equation}
            prox_{\\gamma} ||x||_2 = (1 - \\gamma / \\max(||x||_2, \\gamma ))\\times x
        \\end{equation}
    """
    norm = tl.norm(tensor)
    if norm > regularizer:
        bigger_value = norm
    else:
        bigger_value = regularizer
    return tensor - (tensor * regularizer / bigger_value)


def group_lasso_prox(tensor, regularizer):
    """
    Proximal operator of a row-wise group lasso penalty.

    Each row is treated as one group. For CP factors this couples the
    coefficients of a single feature across all components.

    Parameters
    ----------
    tensor : ndarray
    regularizer : float

    Returns
    -------
    ndarray
    """

    row_norms = tl.sqrt(tl.sum(tensor * tensor, axis=1))
    safe_row_norms = tl.where(
        row_norms > 0,
        row_norms,
        tl.ones(tl.shape(row_norms), **tl.context(tensor)),
    )
    shrinkage = tl.clip(1 - regularizer / safe_row_norms, 0, 1)
    return tensor * tl.reshape(shrinkage, (-1, 1))


def normalized_sparsity_prox(tensor, threshold):
    """
    Normalized sparsity operator by using hard thresholding.
    The input is projected on the intersection of the unit l2 sphere with the set of threshold-sparse vectors
    :math:`\\{x: ||x||_2=1, ||x||_0\\leq threshold \\}`

    Parameters
    ----------
    tensor : ndarray
    threshold : int
                target sparsity level

    Returns
    -------
    ndarray

    References
    ----------
    .. [1]: Le Magoarou, L., & Gribonval, R. (2016). Flexible multilayer
            sparse approximations of matrices and applications.
            IEEE Journal of Selected Topics in Signal Processing, 10(4), 688-700.

    Notes
    -----
    .. math::
        \\begin{equation}
            \\frac{H_{t}(x)}{||H_{t}(x)||_2}, \\quad H_t = \\text{hard thresholding keeping } t \\text{ entries}
        \\end{equation}
    """
    tensor_hard = hard_thresholding(tensor, threshold)
    return tensor_hard / tl.norm(tensor_hard)


def soft_sparsity_prox(tensor, threshold):
    """
    Projects each column onto the l1 ball of radius ``threshold``.

    Columns already inside the ball are unchanged.

    Parameters
    ----------
    tensor : ndarray
    threshold : float
        Radius of the l1 ball

    Returns
    -------
    ndarray

    References
    ----------
    .. [1]: Schenker, C., Cohen, J. E., & Acar, E. (2020). A Flexible Optimization Framework for
            Regularized Matrix-Tensor Factorizations with Linear Couplings.
            IEEE Journal of Selected Topics in Signal Processing.

    Notes
    -----
    For columns outside the ball, projection is given by

    .. math::
        \\begin{equation}
           \\text{result} = \\text{sign}(x) \\odot \\text{proj}_{\\Delta_{t}}(|x|), \\quad ||\\text{result}||_1 \\leq t
        \\end{equation}
    """
    if threshold == 0:
        return tl.zeros(tl.shape(tensor), **tl.context(tensor))
    projected = tl.reshape(simplex_prox(tl.abs(tensor), threshold), tl.shape(tensor))
    return tl.where(
        tl.sum(tl.abs(tensor), axis=0, keepdims=True) <= threshold,
        tensor,
        projected * tl.sign(tensor),
    )


def simplex_prox(tensor, parameter):
    """
    Projects each column of the input tensor on the simplex of radius parameter,
    i.e. the set of non-negative vectors whose entries sum to ``parameter``.

    Parameters
    ----------
    tensor : ndarray
    parameter : float
        Radius of the simplex

    Returns
    -------
    ndarray

    References
    ----------
    .. [1]: Held, Michael, Philip Wolfe, and Harlan P. Crowder.
            "Validation of subgradient optimization."
            Mathematical programming 6.1 (1974): 62-88.
    """
    # Making it work for 1-dimensional tensors as well
    is_vector = tl.ndim(tensor) == 1
    if not is_vector:
        row, col = tl.shape(tensor)
    else:
        row = tl.shape(tensor)[0]
        col = 1
        tensor = tl.reshape(tensor, [row, col])
    tensor_sort = tl.flip(tl.sort(tensor, axis=0), axis=0)
    # Broadcasting is used to divide rows by 1,2,3...
    cumsum_min_param_by_k = (tl.cumsum(tensor_sort, axis=0) - parameter) / tl.cumsum(
        tl.ones([row, 1], **tl.context(tensor)), axis=0
    )
    # Added -1 to correspond to a Python index
    to_change = tl.sum(tl.where(tensor_sort > cumsum_min_param_by_k, 1, 0), axis=0) - 1
    difference = tl.zeros_like(tensor[0])
    for i in range(col):
        difference = tl.index_update(
            difference, tl.index[i], cumsum_min_param_by_k[to_change[i], i]
        )
    # Return the same shape as the input, also for a single-column matrix
    if is_vector:
        return tl.tensor_to_vec(tl.clip(tensor - difference, a_min=0))
    return tl.clip(tensor - difference, a_min=0)


def hard_thresholding(tensor, number_of_non_zero):
    """
    Proximal operator of the l0 "norm" (hard thresholding).
    Keeps the ``number_of_non_zero`` entries of largest magnitude untouched and sets other entries to zero.

    Parameters
    ----------
    tensor : ndarray
    number_of_non_zero : int
        Number of entries to keep

    Returns
    -------
    ndarray
          Thresholded tensor on which the operator has been applied
    """
    tensor_vec = tl.copy(tl.tensor_to_vec(tensor))
    sorted_indices = tl.argsort(
        tl.flip(tl.argsort(tl.abs(tensor_vec), axis=0), axis=0), axis=0
    )
    return tl.reshape(
        tl.where(
            sorted_indices < number_of_non_zero,
            tensor_vec,
            tl.tensor(0, **tl.context(tensor_vec)),
        ),
        tensor.shape,
    )


def soft_thresholding(tensor, threshold):
    """Soft-thresholding operator

        sign(tensor) * max[abs(tensor) - threshold, 0]

    Parameters
    ----------
    tensor : ndarray
    threshold : float or ndarray with shape tensor.shape
        * If float the threshold is applied to the whole tensor
        * If ndarray, one threshold is applied per elements, 0 values are ignored

    Returns
    -------
    ndarray
        thresholded tensor on which the operator has been applied

    Examples
    --------
    Basic shrinkage

    >>> import tensorly as tl
    >>> from tensorly.tenalg.proximal import soft_thresholding
    >>> tensor = tl.tensor([[1, -2, 1.5], [-4, 3, -0.5]])
    >>> soft_thresholding(tensor, 1.1)
    array([[ 0. , -0.9,  0.4],
           [-2.9,  1.9,  0. ]])


    Example with missing values

    >>> mask = tl.tensor([[0, 0, 1], [1, 0, 1]])
    >>> soft_thresholding(tensor, mask*1.1)
    array([[ 1. , -2. ,  0.4],
           [-2.9,  3. ,  0. ]])

    See also
    --------
    svd_thresholding : SVD-thresholding operator
    """
    return tl.sign(tensor) * tl.clip(tl.abs(tensor) - threshold, a_min=0)


def svd_thresholding(matrix, threshold):
    """Singular value thresholding operator

    Parameters
    ----------
    matrix : ndarray
    threshold : float
        Threshold applied (by soft thresholding) to the singular values

    Returns
    -------
    ndarray
        matrix on which the operator has been applied

    See also
    --------
    procrustes : procrustes operator
    """
    U, s, V = tl.truncated_svd(matrix, n_eigenvecs=min(matrix.shape))
    return tl.dot(U, tl.reshape(soft_thresholding(s, threshold), (-1, 1)) * V)


def procrustes(matrix):
    """Procrustes operator

    Parameters
    ----------
    matrix : ndarray

    Returns
    -------
    ndarray
        matrix on which the Procrustes operator has been applied
        has the same shape as the original tensor


    See also
    --------
    svd_thresholding : SVD-thresholding operator
    """
    U, _, V = tl.truncated_svd(matrix, n_eigenvecs=min(matrix.shape))
    return tl.dot(U, V)
