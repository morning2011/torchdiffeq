"""Tests for per-trajectory precision control in batched adaptive integration.

The motivating case is a batch containing one fast/decaying trajectory and a
large number of stationary trajectories. With the default pooled error norm
(an RMS reduction over the whole flattened state) the easy trajectories dilute
the demanding trajectory's error ratio, so the shared step controller takes
oversized steps and the decaying trajectory's terminal error can grow by
hundreds of times.

Enabling ``per_trajectory_tol`` computes one error ratio per trajectory and
controls the shared step with the worst trajectory, so the decaying trajectory
retains the accuracy it achieves when integrated on its own. The guarantee is
independent of batch composition (splitting) and row ordering.
"""

import unittest

import torch
import torch.nn as nn

import torchdiffeq


RTOL = 1e-7
ATOL = 1e-9
BATCH_SIZE = 256
N_STATIONARY = BATCH_SIZE - 1
T_END = 1.0


def _time_tensor(dtype=torch.float64):
    return torch.tensor([0.0, T_END], dtype=dtype)


def _exact_decay(dtype=torch.float64):
    # y(t) = exp(-t), y(0) = 1
    return torch.exp(torch.tensor(-T_END, dtype=dtype))


def _decay_dynamics(t, y):
    return -y


def _make_mixed_y0(batch_size=BATCH_SIZE, decay_index=0, dtype=torch.float64):
    """One decaying trajectory (y0=1) plus stationary trajectories (y0=0)."""
    y0 = torch.zeros(batch_size, dtype=dtype)
    y0[decay_index] = 1.0
    return y0


def _terminal_error(output, decay_index, exact):
    return (output[-1, decay_index].detach().double() - exact.double()).abs().item()


def _independent_decay_error(method='dopri5', dtype=torch.float64, rtol=RTOL, atol=ATOL):
    y0 = torch.tensor([1.0], dtype=dtype)
    out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(dtype),
                            rtol=rtol, atol=atol, method=method)
    return _terminal_error(out, 0, _exact_decay(dtype))


class TestPerTrajectoryTol(unittest.TestCase):

    def test_option_meets_two_x_bound(self):
        exact = _exact_decay()
        single_err = _independent_decay_error()

        # The unmodified pooled behaviour really does degrade the decay row.
        y0 = _make_mixed_y0()
        stock_out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                       rtol=RTOL, atol=ATOL, method='dopri5')
        stock_err = _terminal_error(stock_out, 0, exact)
        self.assertTrue(torch.isfinite(stock_out).all())
        self.assertGreater(stock_err, 1.5 * single_err,
                           msg='expected pooled norm to dilute the decay error')

        # With per-trajectory control the mixed batch matches the standalone run.
        y0 = _make_mixed_y0()
        out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                  rtol=RTOL, atol=ATOL, method='dopri5',
                                  options={'per_trajectory_tol': True})
        mixed_err = _terminal_error(out, 0, exact)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLessEqual(mixed_err, 2.0 * single_err,
                             msg=f'mixed err={mixed_err:.3e}, independent={single_err:.3e}')

    def test_api_styles_and_aliases(self):
        exact = _exact_decay()
        single_err = _independent_decay_error()
        kwargs_list = [
            dict(options={'per_trajectory_tol': True}),
            dict(per_trajectory_tol=True),
            dict(options={'per_sample_tol': True}),
            dict(options={'per_trajectory': True}),
            dict(per_sample_tol=True),
            dict(options={'trajectory_tol': True}),
            dict(options={'norm': 'per_trajectory_rms'}),
        ]
        for kwargs in kwargs_list:
            with self.subTest(kwargs=kwargs):
                y0 = _make_mixed_y0()
                out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                          rtol=RTOL, atol=ATOL, method='dopri5', **kwargs)
                err = _terminal_error(out, 0, exact)
                self.assertTrue(torch.isfinite(out).all())
                self.assertLessEqual(err, 2.0 * single_err)

    def test_split_batches(self):
        exact = _exact_decay()
        single_err = _independent_decay_error()

        # Split the 256 trajectories into chunks of several sizes, placing the
        # decay row in the first chunk for some partitions and elsewhere for others.
        partitions = [
            (1, BATCH_SIZE - 1),
            (64, 64, 64, 64),
            (128, 128),
            (37, 91, 128),
        ]
        for sizes in partitions:
            with self.subTest(sizes=sizes):
                self.assertEqual(sum(sizes), BATCH_SIZE)
                y0 = _make_mixed_y0()  # decay at global index 0 -> first chunk
                start = 0
                decay_errs = []
                for chunk_index, size in enumerate(sizes):
                    chunk = y0[start:start + size]
                    out = torchdiffeq.odeint(_decay_dynamics, chunk.clone(), _time_tensor(),
                                             rtol=RTOL, atol=ATOL, method='dopri5',
                                             options={'per_trajectory_tol': True})
                    if chunk_index == 0:
                        self.assertEqual(chunk[0].item(), 1.0)
                        decay_errs.append(_terminal_error(out, 0, exact))
                    start += size
                self.assertEqual(len(decay_errs), 1)
                self.assertLessEqual(decay_errs[0], 2.0 * single_err)

        # Also put the decay inside a non-first chunk.
        decay_global_index = 200
        y0 = _make_mixed_y0(decay_index=decay_global_index)
        first, second = y0[:128], y0[128:]
        out_first = torchdiffeq.odeint(_decay_dynamics, first.clone(), _time_tensor(),
                                       rtol=RTOL, atol=ATOL, method='dopri5',
                                       options={'per_trajectory_tol': True})
        out_second = torchdiffeq.odeint(_decay_dynamics, second.clone(), _time_tensor(),
                                        rtol=RTOL, atol=ATOL, method='dopri5',
                                        options={'per_trajectory_tol': True})
        self.assertTrue(torch.isfinite(out_first).all() and torch.isfinite(out_second).all())
        local_index = decay_global_index - 128
        err = _terminal_error(out_second, local_index, exact)
        self.assertLessEqual(err, 2.0 * single_err)

    def test_reorder_invariant(self):
        exact = _exact_decay()
        single_err = _independent_decay_error()

        y0_ref = _make_mixed_y0()
        ref_out = torchdiffeq.odeint(_decay_dynamics, y0_ref, _time_tensor(),
                                     rtol=RTOL, atol=ATOL, method='dopri5',
                                     options={'per_trajectory_tol': True})
        ref_err = _terminal_error(ref_out, 0, exact)

        generator = torch.Generator().manual_seed(20240607)
        for rep in range(4):
            perm = torch.randperm(BATCH_SIZE, generator=generator)
            y0 = _make_mixed_y0()[perm]
            decay_pos = int((perm == 0).nonzero(as_tuple=False).item())
            out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                     rtol=RTOL, atol=ATOL, method='dopri5',
                                     options={'per_trajectory_tol': True})
            err = _terminal_error(out, decay_pos, exact)
            with self.subTest(rep=rep, decay_pos=decay_pos):
                self.assertTrue(torch.isfinite(out).all())
                self.assertLessEqual(err, 2.0 * single_err)
                # The decay trajectory is integrated by the same control sequence,
                # so its terminal value should match the unpermuted batch closely.
                self.assertLess(abs(out[-1, decay_pos].item() - ref_out[-1, 0].item()), 1e-10)

    def test_initial_value_gradient_finite(self):
        y0 = _make_mixed_y0().requires_grad_(True)
        out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                 rtol=RTOL, atol=ATOL, method='dopri5',
                                 options={'per_trajectory_tol': True})
        out[-1].sum().backward()
        self.assertIsNotNone(y0.grad)
        self.assertTrue(torch.isfinite(y0.grad).all())
        # For y' = -y the sensitivity dy(T)/dy0 is exp(-T) for every row.
        expected_grad = torch.exp(torch.tensor(-T_END))
        self.assertLess((y0.grad - expected_grad).abs().max().item(), 1e-6)

    def test_parameter_gradient_finite(self):
        class Decay(nn.Module):
            def __init__(self):
                super().__init__()
                self.rate = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

            def forward(self, t, y):
                return -self.rate * y

        f = Decay()
        y0 = _make_mixed_y0()
        out = torchdiffeq.odeint(f, y0, _time_tensor(), rtol=RTOL, atol=ATOL,
                                 method='dopri5', options={'per_trajectory_tol': True})
        out[-1, 0].backward()
        self.assertIsNotNone(f.rate.grad)
        self.assertTrue(torch.isfinite(f.rate.grad).all())
        # d exp(-rate*T)/d rate at rate=1, T=1 is -exp(-1).
        self.assertLess(abs(f.rate.grad.item() + torch.exp(torch.tensor(-1.0)).item()), 1e-6)

    def test_adjoint_gradient_finite(self):
        class Decay(nn.Module):
            def __init__(self):
                super().__init__()
                self.rate = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

            def forward(self, t, y):
                return -self.rate * y

        f = Decay()
        y0 = _make_mixed_y0().requires_grad_(True)
        out = torchdiffeq.odeint_adjoint(f, y0, _time_tensor(), rtol=RTOL, atol=ATOL,
                                         method='dopri5',
                                         options={'per_trajectory_tol': True})
        out[-1].sum().backward()
        self.assertTrue(torch.isfinite(y0.grad).all())
        self.assertTrue(torch.isfinite(f.rate.grad).all())
        self.assertLess((y0.grad[0] - torch.exp(torch.tensor(-1.0))).abs().item(), 1e-5)

    def test_custom_norm_compatibility(self):
        norm_calls = []

        def custom_linf_norm(tensor):
            norm_calls.append(tensor.shape)
            return tensor.abs().max()

        y0 = _make_mixed_y0()
        # Custom norm without the new option keeps working exactly as before.
        out = torchdiffeq.odeint(_decay_dynamics, y0.clone(), _time_tensor(),
                                 rtol=RTOL, atol=ATOL, method='dopri5',
                                 options={'norm': custom_linf_norm})
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(len(norm_calls), 0)

        # The same custom criterion combined with per-trajectory control works,
        # applying the criterion to each trajectory slice.
        norm_calls.clear()
        out = torchdiffeq.odeint(_decay_dynamics, y0.clone(), _time_tensor(),
                                 rtol=RTOL, atol=ATOL, method='dopri5',
                                 options={'per_trajectory_tol': True, 'norm': custom_linf_norm})
        exact = _exact_decay()
        err = _terminal_error(out, 0, exact)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLessEqual(err, 2.0 * _independent_decay_error())
        self.assertGreater(len(norm_calls), BATCH_SIZE)

    def test_disabled_option_matches_default(self):
        y0 = _make_mixed_y0()
        out_default = torchdiffeq.odeint(_decay_dynamics, y0.clone(), _time_tensor(),
                                          rtol=RTOL, atol=ATOL, method='dopri5')
        out_disabled = torchdiffeq.odeint(_decay_dynamics, y0.clone(), _time_tensor(),
                                           rtol=RTOL, atol=ATOL, method='dopri5',
                                           options={'per_trajectory_tol': False})
        self.assertTrue(torch.equal(out_default, out_disabled))

    def test_all_adaptive_methods(self):
        exact = _exact_decay()
        for method in ('dopri5', 'dopri8', 'tsit5', 'bosh3', 'adaptive_heun', 'fehlberg2'):
            with self.subTest(method=method):
                single_err = _independent_decay_error(method=method)
                y0 = _make_mixed_y0()
                out = torchdiffeq.odeint(_decay_dynamics, y0, _time_tensor(),
                                         rtol=RTOL, atol=ATOL, method=method,
                                         options={'per_trajectory_tol': True})
                mixed_err = _terminal_error(out, 0, exact)
                self.assertTrue(torch.isfinite(out).all())
                self.assertLessEqual(mixed_err, 2.0 * single_err)


if __name__ == '__main__':
    unittest.main()
