import tensorly as tl


def leverage_score_dist(matrix):
    """Compute leverage score distribution over the rows of `matrix`

    See the reference [1]_ for an overview on the usage of leverage scores in randomized
    numerical linear algebra.

    When the leverage score distribution is given as an input to rng.choice, where
    rng = tl.check_random_state(random_state), rng.choice can complain that the
    distribution doesn't sum to 1 if single precision is used for the probability
    vector. For that reason, leverage_score_dist always returns the distribution in
    double precision format.
    For an all-zero matrix, all rows are equivalent and receive equal probability.

    Parameters
    ----------
    matrix : tl.tensor
        As the parameter name implies, `matrix` needs to be a tl.tensor with two modes.

    Returns
    -------
    lev_score_dist : tl.tensor
        The leverage scores in a vector in tl.tensor format. The dtype will be
        tl.float64, even if the input `matrix` is lower precision.

    References
    ----------
    .. [1] P. Drineas, M. W. Mahoney, "RandNLA: randomized numerical linear algebra",
           Commun. ACM 59(6), pp. 80-90, 2016. DOI: 10.1145/2842602
    """

    U, S, _ = tl.svd(matrix, full_matrices=False)
    matrix_context = tl.context(matrix)
    max_singular_value = tl.max(S)
    if max_singular_value == 0:
        n_rows = tl.shape(matrix)[0]
        matrix_context["dtype"] = tl.float64
        return tl.ones((n_rows,), **matrix_context) / n_rows

    rank_cutoff = (
        max_singular_value * max(matrix.shape) * tl.eps(matrix_context["dtype"])
    )
    num_rank = (
        int(tl.max(tl.where(S > rank_cutoff)[0])) + 1
    )  # int(...) needed for mxnet
    lev_score_dist = tl.sum(tl.abs(U[:, :num_rank]) ** 2, axis=1) / num_rank

    if tl.context(lev_score_dist)["dtype"] != tl.float64:
        lev_score_dist = tl.tensor(lev_score_dist, dtype=tl.float64)
        lev_score_dist = lev_score_dist / tl.sum(lev_score_dist)

    return lev_score_dist
