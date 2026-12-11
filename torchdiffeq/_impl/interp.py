def _interp_fit(y0, y1, y_mid, f0, f1, dt):
    """Fit coefficients for 4th order polynomial interpolation.

    Args:
        y0: function value at the start of the interval.
        y1: function value at the end of the interval.
        y_mid: function value at the mid-point of the interval.
        f0: derivative value at the start of the interval.
        f1: derivative value at the end of the interval.
        dt: width of the interval.

    Returns:
        List of coefficients `[a, b, c, d, e]` for interpolating with the polynomial
        `p = a * x ** 4 + b * x ** 3 + c * x ** 2 + d * x + e` for values of `x`
        between 0 (start of interval) and 1 (end of interval).
    """
    a = 2 * dt * (f1 - f0) - 8 * (y1 + y0) + 16 * y_mid
    b = dt * (5 * f0 - 3 * f1) + 18 * y0 + 14 * y1 - 32 * y_mid
    c = dt * (f1 - 4 * f0) - 11 * y0 - 5 * y1 + 16 * y_mid
    d = dt * f0
    e = y0
    return [e, d, c, b, a]


def _interp_evaluate(coefficients, t0, t1, t):
    """Evaluate polynomial interpolation at the given time point.

    Args:
        coefficients: list of Tensor coefficients as created by `interp_fit`.
        t0: scalar float64 Tensor giving the start of the interval.
        t1: scalar float64 Tensor giving the end of the interval.
        t: scalar float64 Tensor giving the desired interpolation point.

    Returns:
        Polynomial interpolation of the coefficients at time `t`.
    """

    assert (t0 <= t) & (t <= t1), 'invalid interpolation, fails `t0 <= t <= t1`: {}, {}, {}'.format(t0, t, t1)
    x = (t - t0) / (t1 - t0)
    x = x.to(coefficients[0].dtype)

    total = coefficients[0] + x * coefficients[1]
    x_power = x
    for coefficient in coefficients[2:]:
        x_power = x_power * x
        total = total + x_power * coefficient

    return total


def _interp_evaluate_batched(coefficients, t0, t1, t):
    """Evaluate polynomial interpolation at a batch of time points.

    Each element of `t` is interpolated within the interval given by the
    corresponding elements of `t0` and `t1`, using the corresponding
    coefficients.

    Args:
        coefficients: Tensor of coefficients with shape
            `(num_queries, num_coefficients, *state_shape)`, obtained by
            indexing the stacked per-step coefficient tensors.
        t0: 1-D Tensor with shape `(num_queries,)` giving the start of each
            interval.
        t1: 1-D Tensor with shape `(num_queries,)` giving the end of each
            interval.
        t: 1-D Tensor with shape `(num_queries,)` giving the desired
            interpolation points.

    Returns:
        Tensor with shape `(num_queries, *state_shape)` holding the
        interpolated states. For a single query this matches the result of
        `_interp_evaluate` on the corresponding interval.
    """

    assert ((t0 <= t) & (t <= t1)).all(), \
        'invalid interpolation, fails `t0 <= t <= t1`: {}, {}, {}'.format(t0, t, t1)
    x = ((t - t0) / (t1 - t0)).to(coefficients.dtype)
    # Align the query dimension with the leading axis so that the arithmetic
    # broadcasts over the trailing state dimensions.
    x = x.reshape(x.shape + (1,) * (coefficients.ndim - 2))

    total = coefficients[:, 0] + x * coefficients[:, 1]
    x_power = x
    for i in range(2, coefficients.shape[1]):
        x_power = x_power * x
        total = total + x_power * coefficients[:, i]

    return total
