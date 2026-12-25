import unittest
from fractions import Fraction
from math import exp

from unknownuniform.core import (
    PAPER_CONSTANT,
    best_boost_alpha,
    collision_prob_t_draws,
    f_distinct,
    f_odd,
    first_repeat_expected,
    first_repeat_pmf,
    jensen_cap,
    known_n_expected_draws,
    known_n_expected_draws_float,
    lower_bound_expected_draws,
    lower_bound_fixed_p,
    make_f_truncated_linear,
    match_f_finite_n,
    matched_f_marginal,
    mixed_poisson_marginal,
    mixed_poisson_match_two,
    occupancy_pmf,
    one_draw_joint,
    one_draw_size_tv,
    paper_bound,
    poisson_marginal,
    poisson_rel_error,
    poisson_size_tv,
    poisson1_size_tv,
    t_draw_both_seen_prob,
    t_draw_joint_ratio,
    t_draw_matched_q,
    t_draw_seen_prob,
    t_draw_size_pmf,
    target_joint,
    target_marginal,
    target_size_pmf,
    tv_distance,
)


class TestTarget(unittest.TestCase):
    def test_marginal_joint(self):
        self.assertEqual(target_marginal(7), Fraction(1, 7))
        self.assertEqual(target_marginal(7, 3), Fraction(3, 7))
        self.assertEqual(target_joint(7, 2), Fraction(1, 49))
        self.assertEqual(target_joint(7, 0), Fraction(1))

    def test_size_pmf_sums_and_mean(self):
        for n, k in [(2, 1), (5, 1), (10, 3), (7, 7)]:
            pmf = target_size_pmf(n, k)
            self.assertEqual(sum(pmf), Fraction(1))
            mean = sum(s * p for s, p in enumerate(pmf))
            self.assertEqual(mean, Fraction(k))

    def test_size_empty_prob(self):
        # P(S empty) = (1 - k/n)^n -> e^-k
        self.assertEqual(target_size_pmf(10, 1)[0], Fraction(9, 10) ** 10)
        self.assertAlmostEqual((1 - 1 / 10000) ** 10000, exp(-1), places=4)


class TestLowerBounds(unittest.TestCase):
    def test_expected_draws_at_least_k(self):
        self.assertEqual(lower_bound_expected_draws(1), Fraction(1))
        self.assertEqual(lower_bound_expected_draws(5), Fraction(5))

    def test_fixed_p_unbounded(self):
        self.assertEqual(lower_bound_fixed_p(100, Fraction(1, 2)),
                         Fraction(50))
        # grows without bound in n
        vals = [lower_bound_fixed_p(n, Fraction(1, 10))
                for n in (10, 100, 1000)]
        self.assertTrue(vals[0] < vals[1] < vals[2])

    def test_paper_constant(self):
        self.assertAlmostEqual(PAPER_CONSTANT, 5.194528049465324, places=12)
        self.assertAlmostEqual(paper_bound(1), PAPER_CONSTANT - 1, places=12)
        # paper bound is above the trivial lower bound k
        for k in (1, 2, 5):
            self.assertGreater(paper_bound(k), k)


class TestOneAndTDraw(unittest.TestCase):
    def test_one_draw_marginal_exact_joint_zero(self):
        self.assertEqual(one_draw_joint(10), Fraction(0))
        self.assertLess(one_draw_joint(10), target_joint(10, 2))

    def test_one_draw_size_tv(self):
        # TV = 1 - P(Bin(n,1/n) = 1)
        for n in (2, 5, 10):
            self.assertEqual(one_draw_size_tv(n),
                             1 - target_size_pmf(n)[1])
        self.assertGreater(float(one_draw_size_tv(50)), 0.62)

    def test_seen_probs(self):
        self.assertEqual(t_draw_seen_prob(5, 1), Fraction(1, 5))
        self.assertEqual(t_draw_both_seen_prob(5, 1), Fraction(0))
        self.assertEqual(t_draw_both_seen_prob(2, 2), Fraction(1, 2))

    def test_matched_q_marginal(self):
        for n, t in [(5, 3), (10, 5), (100, 20)]:
            q = t_draw_matched_q(n, t)
            self.assertEqual(q * t_draw_seen_prob(n, t), Fraction(1, n))
            self.assertLessEqual(q, 1)

    def test_joint_ratio_below_one_increasing(self):
        for n in (5, 10, 100):
            ratios = [float(t_draw_joint_ratio(n, t))
                      for t in (1, 2, 3, 5, 10, 20)]
            self.assertEqual(ratios[0], 0.0)
            self.assertTrue(all(r < 1 for r in ratios))
            self.assertTrue(all(a < b for a, b in zip(ratios, ratios[1:])))

    def test_occupancy_and_size_pmf(self):
        occ = occupancy_pmf(5, 5)
        self.assertEqual(sum(occ), Fraction(1))
        # E[distinct] = n * P(given element seen)
        mean = sum(d * p for d, p in enumerate(occ))
        self.assertEqual(mean, 5 * t_draw_seen_prob(5, 5))
        q = t_draw_matched_q(5, 5)
        pmf = t_draw_size_pmf(5, 5, q)
        self.assertEqual(sum(pmf), Fraction(1))
        self.assertEqual(sum(s * p for s, p in enumerate(pmf)), Fraction(1))
        # but size law is not Binomial: TV > 0
        self.assertGreater(float(tv_distance(pmf, target_size_pmf(5))), 0.01)


class TestPoisson(unittest.TestCase):
    def test_distinct_marginal_closed_form(self):
        for n, lam in [(2, 1.0), (5, 1.0), (10, 3.0), (100, 5.0)]:
            self.assertAlmostEqual(poisson_marginal(n, lam, f_distinct),
                                   1 - exp(-lam / n), places=12)

    def test_odd_marginal_closed_form(self):
        for n, lam in [(2, 1.0), (5, 2.0), (10, 1.0)]:
            self.assertAlmostEqual(poisson_marginal(n, lam, f_odd),
                                   (1 - exp(-2 * lam / n)) / 2, places=12)

    def test_distinct_always_below_target(self):
        # 1 - e^{-1/n} < 1/n for all n; relative error ~ -1/(2n)
        for n in (2, 5, 10, 100, 1000):
            err = poisson_rel_error(n, 1.0, f_distinct)
            self.assertLess(err, 0)
            self.assertAlmostEqual(err, -1 / (2 * n), delta=1 / n ** 2)

    def test_truncated_linear_close(self):
        # lambda = 5 expected draws: rel. error -2.5% at n=2, tiny after
        f = make_f_truncated_linear(5.0)
        self.assertAlmostEqual(poisson_rel_error(2, 5.0, f), -0.0248,
                               places=3)
        self.assertLess(abs(poisson_rel_error(5, 5.0, f)), 0.001)
        self.assertLess(abs(poisson_rel_error(100, 5.0, f)), 1e-6)
        # more draws, less error, uniformly on n >= 2
        for lam in (2.0, 3.0, 5.0, 10.0):
            g = make_f_truncated_linear(lam)
            worst = max(abs(poisson_rel_error(n, lam, g))
                        for n in range(2, 201))
            self.assertLess(worst, 0.11)
        worst5 = max(abs(poisson_rel_error(n, 5.0, f)) for n in range(2, 201))
        worst10 = max(abs(poisson_rel_error(
            n, 10.0, make_f_truncated_linear(10.0))) for n in range(2, 201))
        self.assertLess(worst10, worst5)

    def test_truncated_linear_k_scaling(self):
        # lambda = 5k draws.  At n = k the target is inclusion prob. 1
        # (output all of V), which no finite-mean Poisson scheme reaches:
        # relative error there is about -17.5%.  From n >= 2k on, the
        # error is the k = 1, n = 2 shape: about -2.5% and shrinking.
        for k in (1, 2, 3):
            lam = 5.0 * k
            f = make_f_truncated_linear(lam, k)
            err_edge = abs(poisson_rel_error(k, lam, f, k))
            err_2k = abs(poisson_rel_error(2 * k, lam, f, k))
            err_big = abs(poisson_rel_error(50 * k, lam, f, k))
            self.assertGreater(err_edge, 0.15)
            self.assertLess(err_2k, 0.03)
            self.assertLess(err_big, err_2k)

    def test_size_tv_poisson(self):
        f = make_f_truncated_linear(5.0)
        self.assertLess(poisson_size_tv(10, 5.0, f), 0.001)
        self.assertGreater(poisson_size_tv(2, 1.0, f_distinct), 0.1)

    def test_boost_alpha_helps(self):
        alpha, err = best_boost_alpha(5.0, n_max=200, grid=100)
        base = max(abs(poisson_rel_error(
            n, 5.0, make_f_truncated_linear(5.0))) for n in range(2, 201))
        self.assertGreaterEqual(alpha, 1.0)
        self.assertLess(err, base)


class TestFiniteNMatching(unittest.TestCase):
    def test_match_exact_on_chosen_n(self):
        lam = 2.0
        ns = [2, 3, 4, 5]
        f = match_f_finite_n(lam, ns)
        for n in ns:
            self.assertAlmostEqual(matched_f_marginal(n, lam, f), 1 / n,
                                   places=9)

    def test_solutions_approach_forced_linear_and_leave_unit(self):
        lam = 1.0
        f = match_f_finite_n(lam, list(range(2, 9)))  # f(1..7)
        # forced exact rule would be f(c) = c/lam = c: outside [0,1]
        self.assertGreater(max(f), 1.0)
        self.assertAlmostEqual(f[0], 1.0, delta=0.01)
        self.assertAlmostEqual(f[1], 2.0, delta=0.05)

    def test_mixed_poisson_match_two(self):
        w, mean_lam = mixed_poisson_match_two(1.0, 3.0, n_match=2)
        self.assertTrue(0 < w < 1)
        # matching n=2 forces E[Lambda] > 1 = k
        self.assertGreater(mean_lam, 1.0)
        points = [(w, 1.0), (1 - w, 3.0)]
        self.assertAlmostEqual(mixed_poisson_marginal(2, points), 0.5,
                               places=12)
        # large n overshoots by factor E[Lambda]
        ratio = mixed_poisson_marginal(100000, points) * 100000
        self.assertAlmostEqual(ratio, mean_lam, places=3)

    def test_jensen_cap(self):
        # E[Lambda] = 1 (forced by large n) caps n=1 marginal at 1-e^-1
        self.assertAlmostEqual(jensen_cap(1, 1.0), 1 - exp(-1), places=12)
        self.assertLess(jensen_cap(1, 1.0), 1.0)
        self.assertLess(jensen_cap(2, 1.0), 0.5)


class TestKnownNAndCollisions(unittest.TestCase):
    def test_known_n_expected_draws(self):
        # just above k, decreasing to k as n grows
        for k in (1, 2):
            vals = [known_n_expected_draws_float(n, k)
                    for n in (5, 10, 100, 1000)]
            self.assertTrue(all(v > k for v in vals))
            self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        self.assertAlmostEqual(known_n_expected_draws_float(1000, 1),
                               1.0005, places=3)
        # float and exact agree where both are cheap
        self.assertAlmostEqual(known_n_expected_draws_float(50, 2),
                               float(known_n_expected_draws(50, 2)),
                               places=10)

    def test_first_repeat(self):
        for n in (2, 3, 5, 10):
            pmf = first_repeat_pmf(n)
            self.assertEqual(sum(pmf.values()), Fraction(1))
            mean = sum(t * p for t, p in pmf.items())
            self.assertEqual(mean, first_repeat_expected(n))
        self.assertEqual(first_repeat_expected(2), Fraction(5, 2))

    def test_collision_prob(self):
        self.assertEqual(collision_prob_t_draws(5, 1), Fraction(0))
        self.assertEqual(collision_prob_t_draws(5, 2), Fraction(1, 5))
        self.assertEqual(collision_prob_t_draws(5, 6), Fraction(1))

    def test_poisson1_size_tv_decreases(self):
        vals = [poisson1_size_tv(n) for n in (2, 5, 10, 100)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        self.assertLess(vals[-1], 0.003)


if __name__ == "__main__":
    unittest.main()
