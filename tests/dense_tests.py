import unittest

import torch
import torchdiffeq

from problems import DTYPES, DEVICES


class _CountingLinearODE(torch.nn.Module):
    """Linear ODE over a batch of trajectories, counting vector field calls."""

    def __init__(self, dim=3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        U = torch.randn(dim, dim) * 0.1
        A = 2 * U - (U + U.transpose(0, 1))
        self.A = torch.nn.Parameter(A)
        self.dim = dim
        self.nfe = 0

    def forward(self, t, y):
        self.nfe += 1
        return torch.einsum('ij,bj->bi', self.A, y)


def _make_problem(dtype=torch.float64, device='cpu', batch=4, dim=3):
    func = _CountingLinearODE(dim=dim).to(dtype=dtype, device=device)
    torch.manual_seed(123)
    y0 = torch.randn(batch, dim, dtype=dtype, device=device)
    t0 = torch.tensor(1.0, dtype=dtype, device=device)
    t1 = torch.tensor(8.0, dtype=dtype, device=device)
    return func, y0, t0, t1


class TestDenseOutput(unittest.TestCase):

    def test_single_query_returns_whole_batch(self):
        # The original single-time query interface keeps returning the state
        # of every trajectory in the batch.
        for dtype in DTYPES:
            for device in DEVICES:
                with self.subTest(dtype=dtype, device=device):
                    func, y0, t0, t1 = _make_problem(dtype, device)
                    dense = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-8, atol=1e-10)

                    t_eval = torch.tensor(4.5, dtype=dtype, device=device)
                    out = dense(t_eval)
                    self.assertEqual(out.shape, y0.shape)
                    # A plain python float must keep working as well.
                    out_float = dense(4.5)
                    self.assertTrue(torch.equal(out, out_float))

                    # It must agree with a regular odeint at that time.
                    ref = torchdiffeq.odeint(func, y0, torch.stack([t0, t_eval]),
                                             method='dopri5', rtol=1e-8, atol=1e-10)[-1]
                    self.assertLess((out - ref).abs().max(), 1e-9 if dtype == torch.float64 else 1e-5)

    def test_closed_interval_endpoints(self):
        # Both ends of the closed integration interval must be queryable.
        for dtype in DTYPES:
            for device in DEVICES:
                with self.subTest(dtype=dtype, device=device):
                    func, y0, t0, t1 = _make_problem(dtype, device)
                    dense = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-8, atol=1e-10)

                    self.assertLess((dense(t0) - y0).abs().max(), 1e-12 if dtype == torch.float64 else 1e-6)
                    batched = dense(torch.stack([t0, t1]))
                    self.assertEqual(batched.shape, (2, *y0.shape))
                    self.assertLess((batched[0] - y0).abs().max(), 1e-12 if dtype == torch.float64 else 1e-6)
                    ref_end = torchdiffeq.odeint(func, y0, torch.stack([t0, t1]),
                                                 method='dopri5', rtol=1e-8, atol=1e-10)[-1]
                    self.assertLess((batched[1] - ref_end).abs().max(),
                                    1e-9 if dtype == torch.float64 else 1e-5)

    def test_batched_matches_pointwise_state(self):
        for dtype in DTYPES:
            for device in DEVICES:
                with self.subTest(dtype=dtype, device=device):
                    func, y0, t0, t1 = _make_problem(dtype, device)
                    dense = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-8, atol=1e-10)
                    t_eval = torch.tensor([1.0, 1.7, 3.3, 4.5, 6.2, 7.8, 8.0],
                                          dtype=dtype, device=device)

                    batched = dense(t_eval)
                    self.assertEqual(batched.shape, (len(t_eval), *y0.shape))
                    max_diff = 0.0
                    for i, tq in enumerate(t_eval):
                        max_diff = max(max_diff, (batched[i] - dense(tq)).abs().max().item())
                    self.assertLessEqual(max_diff, 1e-6)

    def test_batched_matches_pointwise_initial_gradient(self):
        for device in DEVICES:
            with self.subTest(device=device):
                func, y0, t0, t1 = _make_problem(device=device)
                t_eval = torch.tensor([1.2, 3.4, 5.6, 7.8, 8.0], dtype=torch.float64, device=device)
                torch.manual_seed(7)
                grad_outputs = torch.randn(len(t_eval), *y0.shape, dtype=torch.float64, device=device)

                y0_b = y0.clone().requires_grad_(True)
                dense = torchdiffeq.odeint_dense(func, y0_b, t0, t1, rtol=1e-9, atol=1e-12)
                dense(t_eval).backward(grad_outputs)
                batched_grad = y0_b.grad.clone()

                pointwise_grad = torch.zeros_like(y0)
                for i, tq in enumerate(t_eval):
                    y0_p = y0.clone().requires_grad_(True)
                    dense_p = torchdiffeq.odeint_dense(func, y0_p, t0, t1, rtol=1e-9, atol=1e-12)
                    dense_p(tq).backward(grad_outputs[i])
                    pointwise_grad += y0_p.grad

                self.assertLessEqual((batched_grad - pointwise_grad).abs().max().item(), 1e-6)

    def test_query_permutation_does_not_change_states(self):
        for device in DEVICES:
            with self.subTest(device=device):
                func, y0, t0, t1 = _make_problem(device=device)
                dense = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-8, atol=1e-10)
                t_eval = torch.tensor([1.5, 7.2, 3.3, 8.0, 1.0, 5.0],
                                      dtype=torch.float64, device=device)

                base = dense(t_eval)
                perm = torch.tensor([3, 0, 5, 2, 4, 1], device=device)
                self.assertTrue(torch.equal(dense(t_eval[perm]), base[perm]))

                sorted_t, sort_idx = torch.sort(t_eval)
                sorted_out = dense(sorted_t)
                self.assertTrue(torch.equal(dense(t_eval), sorted_out[torch.argsort(sort_idx)]))

    def test_readback_makes_no_vector_field_calls(self):
        for device in DEVICES:
            with self.subTest(device=device):
                func, y0, t0, t1 = _make_problem(device=device)
                dense = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-8, atol=1e-10)
                nfe_after_integration = func.nfe
                self.assertGreater(nfe_after_integration, 0)

                t_eval = torch.tensor([1.0, 2.0, 4.5, 6.0, 8.0], dtype=torch.float64, device=device)
                dense(t_eval)
                for tq in t_eval:
                    dense(tq)
                dense(torch.tensor(4.5, dtype=torch.float64, device=device))
                self.assertEqual(func.nfe, nfe_after_integration)

    def test_out_of_range_queries_rejected(self):
        for device in DEVICES:
            with self.subTest(device=device):
                func, y0, t0, t1 = _make_problem(device=device)
                dense = torchdiffeq.odeint_dense(func, y0, t0, t1)
                for bad in (torch.tensor([2.0, 8.0001], dtype=torch.float64, device=device),
                            torch.tensor([0.9999, 5.0], dtype=torch.float64, device=device)):
                    with self.assertRaises((ValueError, AssertionError)):
                        dense(bad)

    def test_batched_gradcheck(self):
        for device in DEVICES:
            with self.subTest(device=device):
                func, y0, t0, t1 = _make_problem(device=device)
                t_eval = torch.tensor([2.0, 4.5, 7.0], dtype=torch.float64, device=device,
                                      requires_grad=True)

                def readback(initial_state, query_times):
                    dense = torchdiffeq.odeint_dense(func, initial_state, t0, t1,
                                                     rtol=1e-9, atol=1e-12)
                    return dense(query_times)

                self.assertTrue(torch.autograd.gradcheck(readback, (y0.requires_grad_(True), t_eval)))


if __name__ == '__main__':
    unittest.main()
