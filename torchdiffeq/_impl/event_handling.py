import math
import torch


def find_event(interp_fn, sign0, t0, t1, event_fn, tol):
    with torch.no_grad():

        # Num iterations for the secant method until tolerance is within target.
        nitrs = torch.ceil(torch.log((t1 - t0) / tol) / math.log(2.0))

        for _ in range(nitrs.long()):
            t_mid = (t1 + t0) / 2.0
            y_mid = interp_fn(t_mid)
            sign_mid = torch.sign(event_fn(t_mid, y_mid))
            same_as_sign0 = (sign0 == sign_mid)
            t0 = torch.where(same_as_sign0, t_mid, t0)
            t1 = torch.where(same_as_sign0, t1, t_mid)
        event_t = (t0 + t1) / 2.0

    return event_t, interp_fn(event_t)


def combine_event_functions(event_fn, t0, y0):
    """
    We ensure all event functions are initially positive,
    so then we can combine them by taking a min.
    """
    with torch.no_grad():
        initial_signs = torch.sign(event_fn(t0, y0))

    def combined_event_fn(t, y):
        c = event_fn(t, y)
        return torch.min(c * initial_signs)

    return combined_event_fn


# ---------------------------------------------------------------------------
# Per-trajectory ("batched") event handling
# ---------------------------------------------------------------------------
#
# The default event handling terminates the solve at the first event to occur
# anywhere in the state. When the leading dimension of `y0` indexes a batch of
# independent trajectories, that means the whole batch is cut short as soon as
# the quickest trajectory triggers. The helpers below implement an opt-in mode
# in which every trajectory is terminated at its own first event, returning one
# event time (and terminal state) per trajectory.

_BATCH_EVENT_ALIASES = (
    'batch_events',
    'batched_events',
    'batched_event',
    'batch_event',
    'batched',
    'batch',
    'per_trajectory_events',
    'per_trajectory_event',
    'per_sample_events',
    'per_sample_event',
    'event_batch',
    'events_batch',
    'individual_events',
    'per_trajectory',
    'per_sample',
)

_BATCH_DIM_ALIASES = (
    'batch_dim',
    'batch_axis',
    'batchdim',
    'trajectory_dim',
    'traj_dim',
    'event_batch_dim',
)

_EVENT_MODE_ALIASES = (
    'event_mode',
    'events_mode',
    'event_handling_mode',
)

_PER_TRAJECTORY_MODE_NAMES = (
    'batch',
    'batched',
    'per_trajectory',
    'per-trajectory',
    'per_trajectory_event',
    'per_sample',
    'per-sample',
    'individual',
    'all',
)

_GLOBAL_MODE_NAMES = (
    'global',
    'earliest',
    'first',
    'combined',
    'default',
)


def _mode_to_bool(value):
    """Interpret an event-mode flag value, which may be a bool or a mode name."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _PER_TRAJECTORY_MODE_NAMES:
            return True
        if lowered in _GLOBAL_MODE_NAMES:
            return False
        raise ValueError("Unknown event mode '{}'. Expected one of the per-trajectory modes {} or the global "
                         "modes {}.".format(value, _PER_TRAJECTORY_MODE_NAMES, _GLOBAL_MODE_NAMES))
    return bool(value)


def _resolve_batch_event_flags(kwargs, options):
    """Pull batch-event flags out of `kwargs`/`options`.

    Accepted flags may be passed either as top-level keyword arguments or inside
    the solver `options` dict, under any of the aliases above. Returns
    ``(enabled, batch_dim, remaining_kwargs, remaining_options)`` without
    modifying the inputs.
    """
    kwargs = dict(kwargs)
    enabled = False
    batch_dim = 0

    def _consume(mapping, name, value):
        nonlocal enabled, batch_dim
        if name in _BATCH_DIM_ALIASES:
            batch_dim = int(value)
        elif name in _EVENT_MODE_ALIASES:
            enabled = enabled or _mode_to_bool(value)
        elif name in _BATCH_EVENT_ALIASES:
            enabled = enabled or _mode_to_bool(value)

    for name in list(kwargs):
        if name in _BATCH_EVENT_ALIASES or name in _BATCH_DIM_ALIASES or name in _EVENT_MODE_ALIASES:
            _consume(kwargs, name, kwargs.pop(name))

    if options is not None:
        options = dict(options)
        for name in list(options):
            if name in _BATCH_EVENT_ALIASES or name in _BATCH_DIM_ALIASES or name in _EVENT_MODE_ALIASES:
                _consume(options, name, options.pop(name))

    return enabled, batch_dim, kwargs, options


def _state_tensors(y0):
    if torch.is_tensor(y0):
        return (y0,)
    return tuple(y0)


def batch_size(y0, batch_dim=0):
    """Number of trajectories indexed by `batch_dim` in batched initial state `y0`."""
    tensors = _state_tensors(y0)
    if len(tensors) == 0:
        raise ValueError("Cannot infer a batch dimension from an empty tuple state.")
    sizes = set()
    for tensor in tensors:
        dim = batch_dim % tensor.ndim
        sizes.add(tensor.shape[dim])
    if len(sizes) != 1:
        raise ValueError("All components of a batched tuple state must share the same size along batch_dim={}; "
                         "got sizes {}.".format(batch_dim, sorted(sizes)))
    return sizes.pop()


def select_batch(y0, index, batch_dim=0):
    """Extract a single (unbatched) trajectory from a batched initial state."""
    if torch.is_tensor(y0):
        dim = batch_dim % y0.ndim
        return torch.index_select(y0, dim, torch.tensor([index], device=y0.device)).squeeze(dim)
    return tuple(select_batch(component, index, batch_dim) for component in y0)


def _expand_batch(y, n, batch_dim):
    """View a single trajectory's state as an `n`-fold batch (all rows identical)."""
    if torch.is_tensor(y):
        dim = batch_dim % (y.ndim + 1)
        expanded = y.unsqueeze(dim)
        shape = list(expanded.shape)
        shape[dim] = n
        return expanded.expand(shape)
    return tuple(_expand_batch(component, n, batch_dim) for component in y)


def _select_event_output(out, batch_dim):
    if torch.is_tensor(out):
        if out.ndim > 0:
            return out.select(batch_dim % out.ndim, 0)
        return out
    return tuple(_select_event_output(o, batch_dim) for o in out)


def prepare_batch_event_fn(event_fn, t0, y0, batch_dim=0):
    """Adapt a user event function to operate on one trajectory at a time.

    Two common conventions are supported and detected automatically:

    * ``event_fn`` accepts the *unbatched* state of a single trajectory (e.g.
      ``lambda t, y: y[..., 0] - threshold``). It is used unchanged.
    * ``event_fn`` is vectorised over the batch and expects the leading
      dimension to index trajectories (e.g. ``lambda t, y: y[:, 0] - thresh``).
      It is evaluated on a temporarily expanded batch and the first row is
      selected, which yields the same value as calling it per trajectory.
    """
    n = batch_size(y0, batch_dim)
    y0_single = select_batch(y0, 0, batch_dim)
    try:
        event_fn(t0, y0_single)
        direct = True
    except (IndexError, TypeError, ValueError, RuntimeError):
        direct = False

    if direct:
        return event_fn

    def per_trajectory_event_fn(t, y):
        return _select_event_output(event_fn(t, _expand_batch(y, n, batch_dim)), batch_dim)

    # Fail early (rather than on the first solver step) if neither convention works.
    per_trajectory_event_fn(t0, y0_single)
    return per_trajectory_event_fn
