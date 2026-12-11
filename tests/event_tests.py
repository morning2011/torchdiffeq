import unittest
import torch
import torchdiffeq

from problems import construct_problem, DTYPES, DEVICES, METHODS, FIXED_METHODS


def rel_error(true, estimate):
    return ((true - estimate) / true).abs().max()


class TestEventHandling(unittest.TestCase):

    def test_odeint(self):
        for reverse in (False, True):
            for dtype in DTYPES:
                for device in DEVICES:
                    for method in METHODS:

                        # TODO: remove after event handling gets enabled.
                        if method == 'scipy_solver':
                            continue

                        for ode in ("constant", "sine"):
                            with self.subTest(reverse=reverse, dtype=dtype, device=device, ode=ode, method=method):
                                if method == "explicit_adams":
                                    tol = 7e-2
                                elif method == "euler" or method == "implicit_euler":
                                    tol = 5e-3
                                elif method == "gl6":
                                    tol = 2e-3
                                else:
                                    tol = 1e-4

                                f, y0, t_points, sol = construct_problem(dtype=dtype, device=device, ode=ode,
                                                                         reverse=reverse)

                                def event_fn(t, y):
                                    return torch.sum(y - sol[2]).real

                                if method in FIXED_METHODS:
                                    options = {"step_size": 0.01, "interp": "cubic"}
                                else:
                                    options = {}

                                t, y = torchdiffeq.odeint(f, y0, t_points[0:2], event_fn=event_fn, method=method, options=options)
                                y = y[-1]
                                self.assertLess(rel_error(sol[2], y), tol)
                                self.assertLess(rel_error(t_points[2], t), tol)

    def test_adjoint(self):
        f, y0, t_points, sol = construct_problem(device="cpu", ode="constant")

        def event_fn(t, y):
            return torch.sum(y - sol[-1])

        t, y = torchdiffeq.odeint_adjoint(f, y0, t_points[0:2], event_fn=event_fn, method="dopri5")
        y = y[-1]
        self.assertLess(rel_error(sol[-1], y), 1e-4)
        self.assertLess(rel_error(t_points[-1], t), 1e-4)

        # Make sure adjoint mode backward code can still be run.
        t.backward(retain_graph=True)
        y.sum().backward()


class TestBatchedEventHandling(unittest.TestCase):
    """Per-trajectory event termination for a batch of trajectories.

    Each trajectory is y' = [ -rate * y, 0 ] with its own initial value and rate,
    and triggers when y == 0.5, so the analytic event time is log(y0 / 0.5) / rate.
    """

    def setUp(self):
        self.y0 = torch.tensor([[1.0, 1.0], [1.2, 2.0], [0.8, 0.5], [0.5, 1.5]], dtype=torch.float64)
        self.t = torch.tensor([0.0, 100.0], dtype=torch.float64)
        self.tol = dict(rtol=1e-9, atol=1e-11)

    @staticmethod
    def _f(t, y):
        d = torch.zeros_like(y)
        d[..., 0] = -y[..., 1] * y[..., 0]
        return d

    @staticmethod
    def _event_fn(t, y):
        return y[..., 0] - 0.5

    def _independent(self, y0, **kwargs):
        return torchdiffeq.odeint_event(self._f, y0, torch.tensor(0.0, dtype=y0.dtype),
                                        event_fn=self._event_fn, **_merged(self.tol, kwargs))

    def test_matches_independent_solves(self):
        event_t, terminal = torchdiffeq.odeint(self._f, self.y0, self.t, event_fn=self._event_fn,
                                               method='dopri5', batch_events=True, **self.tol)
        self.assertEqual(event_t.shape, (self.y0.shape[0],))
        self.assertEqual(terminal.shape, self.y0.shape)
        for i in range(self.y0.shape[0]):
            ref_t, ref_sol = self._independent(self.y0[i])
            self.assertLess(abs(event_t[i].item() - ref_t.item()), 1e-6)
            self.assertLess((terminal[i] - ref_sol[-1]).abs().max().item(), 1e-6)

    def test_event_times_match_analytic(self):
        event_t, _ = torchdiffeq.odeint(self._f, self.y0, self.t, event_fn=self._event_fn,
                                        method='dopri5', batch_events=True, **self.tol)
        expected = torch.log(self.y0[:, 0] / 0.5) / self.y0[:, 1]
        self.assertLess((event_t - expected).abs().max().item(), 1e-6)

    def test_initial_value_gradient_matches_independent(self):
        y0 = self.y0.clone().requires_grad_(True)
        event_t, terminal = torchdiffeq.odeint_event(self._f, y0, torch.tensor(0.0, dtype=torch.float64),
                                                     event_fn=self._event_fn, method='dopri5',
                                                     batch_events=True, **self.tol)
        (event_t.sum() + terminal.sum()).backward()

        expected = []
        for i in range(self.y0.shape[0]):
            yi = self.y0[i].clone().requires_grad_(True)
            ref_t, ref_sol = self._independent(yi)
            (ref_t + ref_sol[-1].sum()).backward()
            expected.append(yi.grad)
        expected = torch.stack(expected)
        self.assertLess((y0.grad - expected).abs().max().item(), 1e-6)

    def test_reorder_preserves_identity(self):
        event_t, terminal = torchdiffeq.odeint_event(
            self._f, self.y0, torch.tensor(0.0, dtype=torch.float64), event_fn=self._event_fn,
            method='dopri5', batch_events=True, **self.tol)
        perm = torch.tensor([2, 0, 3, 1])
        perm_t, perm_terminal = torchdiffeq.odeint_event(
            self._f, self.y0[perm], torch.tensor(0.0, dtype=torch.float64), event_fn=self._event_fn,
            method='dopri5', batch_events=True, **self.tol)
        self.assertTrue(torch.equal(perm_t, event_t[perm]))
        self.assertTrue(torch.equal(perm_terminal, terminal[perm]))

    def test_simultaneous_events_are_independent(self):
        y0 = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.float64, requires_grad=True)
        event_t, terminal = torchdiffeq.odeint_event(self._f, y0, torch.tensor(0.0, dtype=torch.float64),
                                                     event_fn=self._event_fn, method='dopri5',
                                                     batch_events=True, **self.tol)
        self.assertTrue(torch.equal(event_t, event_t[0].expand_as(event_t)))
        (event_t.sum() + terminal.sum()).backward()
        self.assertTrue(torch.equal(y0.grad, y0.grad[0].expand_as(y0.grad)))

    def test_global_mode_unchanged(self):
        event_t, solution = torchdiffeq.odeint(self._f, self.y0, self.t, event_fn=self._event_fn,
                                               method='dopri5', **self.tol)
        self.assertEqual(event_t.shape, ())
        self.assertEqual(solution.shape, (2,) + self.y0.shape)
        # The global mode still stops the whole batch at the earliest event.
        batched_t, _ = torchdiffeq.odeint(self._f, self.y0, self.t, event_fn=self._event_fn,
                                          method='dopri5', batch_events=True, **self.tol)
        self.assertLess(abs(event_t.item() - batched_t.min().item()), 1e-6)

    def test_float32_and_batch_dim(self):
        for dtype in (torch.float32, torch.float64):
            y0 = self.y0.to(dtype)
            ref_t, ref_terminal = torchdiffeq.odeint_event(
                self._f, y0, torch.tensor(0.0, dtype=dtype), event_fn=self._event_fn,
                method='dopri5', batch_events=True)
            # Batch along the trailing axis instead.
            transposed = y0.t().contiguous()
            t_t, terminal_t = torchdiffeq.odeint_event(
                self._f, transposed, torch.tensor(0.0, dtype=dtype), event_fn=self._event_fn,
                method='dopri5', batch_events=True, batch_dim=1)
            self.assertLess((t_t - ref_t).abs().max().item(), 1e-4)
            self.assertLess((terminal_t - ref_terminal.t()).abs().max().item(), 1e-4)

    def test_adjoint_matches_independent(self):
        class Dynamics(torch.nn.Module):
            def forward(self, t, y):
                d = torch.zeros_like(y)
                d[..., 0] = -y[..., 1] * y[..., 0]
                return d

        func = Dynamics()
        # Keep every trajectory strictly past t0 at its event (an event at t0 is a
        # pre-existing edge case in adjoint mode, independent of batching).
        y0_ref = torch.tensor([[1.0, 1.0], [1.2, 2.0], [0.8, 0.5], [2.0, 1.5]], dtype=torch.float64)
        y0 = y0_ref.clone().requires_grad_(True)
        event_t, terminal = torchdiffeq.odeint_adjoint(
            func, y0, self.t, event_fn=self._event_fn, method='dopri5',
            adjoint_params=(), batch_events=True, **self.tol)
        self.assertEqual(event_t.shape, (y0_ref.shape[0],))
        (event_t.sum() + terminal.sum()).backward()

        expected = []
        for i in range(y0_ref.shape[0]):
            yi = y0_ref[i].clone().requires_grad_(True)
            ref_t, ref_sol = torchdiffeq.odeint_adjoint(
                func, yi, self.t, event_fn=self._event_fn, method='dopri5',
                adjoint_params=(), **self.tol)
            self.assertLess(abs(ref_t.item() - event_t[i].item()), 1e-6)
            (ref_t + ref_sol[-1].sum()).backward()
            expected.append(yi.grad)
        expected = torch.stack(expected)
        self.assertLess((y0.grad - expected).abs().max().item(), 1e-6)


def _merged(base, overrides):
    out = dict(base)
    out.update(overrides)
    return out


if __name__ == '__main__':
    unittest.main()
