import torch
from torch.autograd.functional import vjp
from .dopri5 import Dopri5Solver
from .bosh3 import Bosh3Solver
from .adaptive_heun import AdaptiveHeunSolver
from .fehlberg2 import Fehlberg2
from .fixed_grid import Euler, Midpoint, Heun2, Heun3, RK4
from .fixed_grid_implicit import ImplicitEuler, ImplicitMidpoint, Trapezoid
from .fixed_grid_implicit import GaussLegendre4, GaussLegendre6
from .fixed_grid_implicit import RadauIIA3, RadauIIA5
from .fixed_grid_implicit import SDIRK2, TRBDF2
from .fixed_adams import AdamsBashforth, AdamsBashforthMoulton
from .dopri8 import Dopri8Solver
from .tsit5 import Tsit5Solver
from .scipy_wrapper import ScipyWrapperODESolver
from .misc import _check_inputs, _flat_to_shape
from .interp import _interp_evaluate
from .event_handling import (_resolve_batch_event_flags,
                             batch_size,
                             select_batch,
                             prepare_batch_event_fn)

SOLVERS = {
    'dopri8': Dopri8Solver,
    'dopri5': Dopri5Solver,
    'tsit5': Tsit5Solver,
    'bosh3': Bosh3Solver,
    'fehlberg2': Fehlberg2,
    'adaptive_heun': AdaptiveHeunSolver,
    'euler': Euler,
    'midpoint': Midpoint,
    'heun2': Heun2,
    'heun3': Heun3,
    'rk4': RK4,
    'explicit_adams': AdamsBashforth,
    'implicit_adams': AdamsBashforthMoulton,
    'implicit_euler': ImplicitEuler,
    'implicit_midpoint': ImplicitMidpoint,
    'trapezoid': Trapezoid,
    'radauIIA3': RadauIIA3,
    'gl4': GaussLegendre4,
    'radauIIA5': RadauIIA5,
    'gl6': GaussLegendre6,
    'sdirk2': SDIRK2,
    'trbdf2': TRBDF2,
    # Backward compatibility: use the same name as before
    'fixed_adams': AdamsBashforthMoulton,
    # ~Backwards compatibility
    'scipy_solver': ScipyWrapperODESolver,
}


def odeint(func, y0, t, *, rtol=1e-7, atol=1e-9, method=None, options=None, event_fn=None, **kwargs):
    """Integrate a system of ordinary differential equations.

    Solves the initial value problem for a non-stiff system of first order ODEs:
        ```
        dy/dt = func(t, y), y(t[0]) = y0
        ```
    where y is a Tensor or tuple of Tensors of any shape.

    Output dtypes and numerical precision are based on the dtypes of the inputs `y0`.

    Args:
        func: Function that maps a scalar Tensor `t` and a Tensor holding the state `y`
            into a Tensor of state derivatives with respect to time. Optionally, `y`
            can also be a tuple of Tensors.
        y0: N-D Tensor giving starting value of `y` at time point `t[0]`. Optionally, `y0`
            can also be a tuple of Tensors.
        t: 1-D Tensor holding a sequence of time points for which to solve for
            `y`, in either increasing or decreasing order. The first element of
            this sequence is taken to be the initial time point.
        rtol: optional float64 Tensor specifying an upper bound on relative error,
            per element of `y`.
        atol: optional float64 Tensor specifying an upper bound on absolute error,
            per element of `y`.
        method: optional string indicating the integration method to use.
        options: optional dict of configuring options for the indicated integration
            method. Can only be provided if a `method` is explicitly set.
        event_fn: Function that maps the state `y` to a Tensor. The solve terminates when
            event_fn evaluates to zero. If this is not None, all but the first elements of
            `t` are ignored.
        batch_events: optional bool (default False). If True, `event_fn` is applied
            independently to each trajectory in a batch (the leading dimension of `y0`),
            and the solve returns one event time and terminal state per trajectory. Only
            meaningful together with `event_fn`. May equivalently be passed inside
            `options` or as `batch_dim=` / `event_mode='batch'`.

    Returns:
        y: Tensor, where the first dimension corresponds to different
            time points. Contains the solved value of y for each desired time point in
            `t`, with the initial value `y0` being the first element along the first
            dimension.

    Raises:
        ValueError: if an invalid `method` is provided.
    """

    batch_events, batch_dim, kwargs, options = _resolve_batch_event_flags(kwargs, options)

    if event_fn is not None and batch_events:
        return _odeint_batched_event(func, y0, t, rtol=rtol, atol=atol, method=method, options=options,
                                     event_fn=event_fn, batch_dim=batch_dim, **kwargs)
    if kwargs:
        unknown = ', '.join(sorted(kwargs))
        raise TypeError("odeint() got unexpected keyword arguments: {}".format(unknown))

    shapes, func, y0, t, rtol, atol, method, options, event_fn, t_is_reversed = _check_inputs(func, y0, t, rtol, atol, method, options, event_fn, SOLVERS)

    solver = SOLVERS[method](func=func, y0=y0, rtol=rtol, atol=atol, **options)

    if event_fn is None:
        solution = solver.integrate(t)
    else:
        event_t, solution = solver.integrate_until_event(t[0], event_fn)
        event_t = event_t.to(t)
        if t_is_reversed:
            event_t = -event_t

    if shapes is not None:
        solution = _flat_to_shape(solution, (len(t),), shapes)

    if event_fn is None:
        return solution
    else:
        return event_t, solution


def _stack_trajectories(values, batch_dim):
    """Stack one state per trajectory along `batch_dim` of an unbatched state.

    `batch_dim` is interpreted relative to the *batched* state. Supports Tensors
    and tuples of Tensors.
    """
    if torch.is_tensor(values[0]):
        return torch.stack(values, dim=batch_dim % (values[0].ndim + 1))
    return tuple(_stack_trajectories([value[i] for value in values], batch_dim) for i in range(len(values[0])))


def _check_batch_state(y0, batch_dim):
    tensors = (y0,) if torch.is_tensor(y0) else tuple(y0)
    if len(tensors) == 0:
        raise ValueError("y0 must be a Tensor or a non-empty tuple of Tensors.")
    n = batch_size(y0, batch_dim)
    if n == 0:
        raise ValueError("The batch dimension of y0 is empty; nothing to integrate.")
    return n


def _odeint_batched_event(func, y0, t, *, rtol, atol, method, options, event_fn, batch_dim, **kwargs):
    """Integrate a batch of trajectories, each terminated at its own first event.

    Every trajectory is solved independently with the standard (global) event
    machinery on the unbatched sub-state, and the per-trajectory event times and
    terminal states are stacked back together. This makes the returned results
    invariant to the ordering of the batch and guarantees that one trajectory's
    termination never affects another's; it also means each trajectory's event
    time, terminal state and gradients agree with a standalone ``odeint_event``
    call to solver precision.

    Returns:
        event_t: Tensor of shape ``(batch_size,)`` with each trajectory's first event time.
        terminal: The terminal state of each trajectory, stacked along `batch_dim`
            (i.e. the same layout as `y0`).
    """
    if len(t) < 1:
        raise ValueError("t must contain at least the initial time point.")
    tensors = (y0,) if torch.is_tensor(y0) else tuple(y0)
    n = _check_batch_state(y0, batch_dim)

    t = t.to(tensors[0].device)
    event_fn_single = prepare_batch_event_fn(event_fn, t[0], y0, batch_dim)

    event_times = []
    terminal_states = []
    for index in range(n):
        y0_single = select_batch(y0, index, batch_dim)
        event_t, solution = odeint(func, y0_single, t, rtol=rtol, atol=atol, method=method,
                                   options=options, event_fn=event_fn_single, **kwargs)
        event_times.append(event_t.reshape(()))
        terminal_states.append(solution[-1])

    event_t = torch.stack(event_times)
    terminal = _stack_trajectories(terminal_states, batch_dim)
    return event_t, terminal


def _trajectory_time(t0, index):
    if not torch.is_tensor(t0) or t0.numel() == 1:
        return t0
    return t0.reshape(-1)[index]


def _odeint_event_batched(func, y0, t0, *, event_fn, reverse_time, odeint_interface, batch_dim, **kwargs):
    """Per-trajectory event termination for `odeint_event`.

    Returns event times of shape ``(batch_size,)`` and each trajectory's terminal
    state, with results for a given trajectory identical to solving it on its own.
    """
    tensors = (y0,) if torch.is_tensor(y0) else tuple(y0)
    n = _check_batch_state(y0, batch_dim)

    if not torch.is_tensor(t0):
        t0 = torch.as_tensor(t0, dtype=tensors[0].dtype, device=tensors[0].device)
    else:
        t0 = t0.to(tensors[0].device)

    event_fn_single = prepare_batch_event_fn(event_fn, t0.reshape(-1)[0] if t0.numel() > 1 else t0,
                                             y0, batch_dim)

    event_times = []
    terminal_states = []
    for index in range(n):
        y0_single = select_batch(y0, index, batch_dim)
        event_t, solution = odeint_event(func, y0_single, _trajectory_time(t0, index),
                                         event_fn=event_fn_single, reverse_time=reverse_time,
                                         odeint_interface=odeint_interface, **kwargs)
        event_times.append(event_t.reshape(()))
        terminal_states.append(solution[-1])

    event_t = torch.stack(event_times)
    terminal = _stack_trajectories(terminal_states, batch_dim)
    return event_t, terminal


def odeint_event_batched(func, y0, t0, *, event_fn, reverse_time=False, odeint_interface=odeint,
                         batch_dim=0, **kwargs):
    """Per-trajectory version of `odeint_event` for a batch of initial states.

    Each trajectory in `y0` (along `batch_dim`) is integrated until its own first
    event, independently of the rest of the batch. Returns event times of shape
    ``(batch_size,)`` and each trajectory's terminal state.

    Batch flags accidentally forwarded via `kwargs` (e.g. ``batch_events=True``)
    are consumed rather than passed on, so this entry point is always batched.
    """
    _, batch_dim_kw, kwargs, _ = _resolve_batch_event_flags(kwargs, None)
    if batch_dim == 0:
        batch_dim = batch_dim_kw
    return _odeint_event_batched(func, y0, t0, event_fn=event_fn, reverse_time=reverse_time,
                                 odeint_interface=odeint_interface, batch_dim=batch_dim, **kwargs)


def odeint_dense(func, y0, t0, t1, *, rtol=1e-7, atol=1e-9, method=None, options=None):
    assert torch.is_tensor(y0)  # TODO: handle tuple of tensors

    t = torch.tensor([t0, t1]).to(t0)

    shapes, func, y0, t, rtol, atol, method, options, _, _ = _check_inputs(func, y0, t, rtol, atol, method, options, None, SOLVERS)

    assert method == "dopri5"

    solver = Dopri5Solver(func=func, y0=y0, rtol=rtol, atol=atol, **options)    
    
    # The integration loop
    solution = torch.empty(len(t), *solver.y0.shape, dtype=solver.y0.dtype, device=solver.y0.device)
    solution[0] = solver.y0
    t = t.to(solver.dtype)
    solver._before_integrate(t)
    t0 = solver.rk_state.t0

    times = [t0]
    interp_coeffs = []

    for i in range(1, len(t)):
        next_t = t[i]
        while next_t > solver.rk_state.t1:
            solver.rk_state = solver._adaptive_step(solver.rk_state)
            t1 = solver.rk_state.t1

            if t1 != t0:
                # Step accepted.
                t0 = t1
                times.append(t1)
                interp_coeffs.append(torch.stack(solver.rk_state.interp_coeff))

        solution[i] = _interp_evaluate(solver.rk_state.interp_coeff, solver.rk_state.t0, solver.rk_state.t1, next_t)

    times = torch.stack(times).reshape(-1).cpu()
    interp_coeffs = torch.stack(interp_coeffs)

    def dense_output_fn(t_eval):
        idx = torch.searchsorted(times, t_eval, side="right")
        t0 = times[idx - 1]
        t1 = times[idx]
        coef = [interp_coeffs[idx - 1][i] for i in range(interp_coeffs.shape[1])]
        return _interp_evaluate(coef, t0, t1, t_eval)

    return dense_output_fn


def odeint_event(func, y0, t0, *, event_fn, reverse_time=False, odeint_interface=odeint, **kwargs):
    """Automatically links up the gradient from the event time."""

    options = kwargs.pop('options', None)
    batch_events, batch_dim, kwargs, options = _resolve_batch_event_flags(kwargs, options)
    if batch_events:
        return _odeint_event_batched(func, y0, t0, event_fn=event_fn, reverse_time=reverse_time,
                                     odeint_interface=odeint_interface, batch_dim=batch_dim,
                                     options=options, **kwargs)

    if options is not None:
        kwargs['options'] = options

    if reverse_time:
        t = torch.cat([t0.reshape(-1), t0.reshape(-1).detach() - 1.0])
    else:
        t = torch.cat([t0.reshape(-1), t0.reshape(-1).detach() + 1.0])

    event_t, solution = odeint_interface(func, y0, t, event_fn=event_fn, **kwargs)

    # Dummy values for rtol, atol, method, and options.
    shapes, _func, _, t, _, _, _, _, event_fn, _ = _check_inputs(func, y0, t, 0.0, 0.0, None, None, event_fn, SOLVERS)

    if shapes is not None:
        state_t = torch.cat([s[-1].reshape(-1) for s in solution])
    else:
        state_t = solution[-1]

    # Event_fn takes in negated time value if reverse_time is True.
    if reverse_time:
        event_t = -event_t

    event_t, state_t = ImplicitFnGradientRerouting.apply(_func, event_fn, event_t, state_t)

    # Return the user expected time value.
    if reverse_time:
        event_t = -event_t

    if shapes is not None:
        state_t = _flat_to_shape(state_t, (), shapes)
        solution = tuple(torch.cat([s[:-1], s_t[None]], dim=0) for s, s_t in zip(solution, state_t))
    else:
        solution = torch.cat([solution[:-1], state_t[None]], dim=0)

    return event_t, solution


class ImplicitFnGradientRerouting(torch.autograd.Function):

    @staticmethod
    def forward(ctx, func, event_fn, event_t, state_t):
        """ event_t is the solution to event_fn """
        ctx.func = func
        ctx.event_fn = event_fn
        ctx.save_for_backward(event_t, state_t)
        return event_t.detach(), state_t.detach()

    @staticmethod
    def backward(ctx, grad_t, grad_state):
        func = ctx.func
        event_fn = ctx.event_fn
        event_t, state_t = ctx.saved_tensors

        event_t = event_t.detach().clone().requires_grad_(True)
        state_t = state_t.detach().clone().requires_grad_(True)

        f_val = func(event_t, state_t)

        with torch.enable_grad():
            c, (par_dt, dstate) = vjp(event_fn, (event_t, state_t))

        # Total derivative of event_fn wrt t evaluated at event_t.
        dcdt = par_dt + torch.sum(dstate * f_val)

        # Add the gradient from final state to final time value as if a regular odeint was called.
        grad_t = grad_t + torch.sum(grad_state * f_val)

        dstate = dstate * (-grad_t / (dcdt + 1e-12)).reshape_as(c)

        grad_state = grad_state + dstate

        return None, None, None, grad_state
