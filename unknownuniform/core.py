"""Exact small-scale models for sampling from an unknown uniform generator.

Problem (Duvignau, arXiv:2612.39867, abstract only): V is a finite set of
unknown size n.  The sampler may draw elements uniformly from V (with
replacement) and flip independent fair bits.  For fixed k it must output a
subset of V in which every element is included independently with
probability k/n.  The paper claims an expected-draw bound of
(e^2+3)k/2 - 1 + O(1/n).  This lab does NOT reproduce the paper's algorithm
(its pseudocode needs the full text).  It formalises, exactly where
possible, the surrounding landscape:

* lower bounds every sampler must obey (expected draws >= k; fixed
  inclusion probability p forces expected draws >= p*n, hence no finite
  expectation works for all n);
* why non-adaptive Poisson schemes cannot be exact (the inclusion rule
  f(c) as a function of an element's Poisson count is forced to be the
  unbounded linear rule k*c/lambda; a mixed Poisson total forces
  E[Lambda] = k and then Jensen caps the n = k marginal below 1);
* how close non-adaptive Poisson schemes get anyway (independence is
  exact by Poisson splitting; only the marginal is biased), including the
  truncated-linear rule f(c) = min(k*c/lambda, 1);
* finite-n exact matching inside the Poisson class (solve for f on a
  finite set of n values; the solutions converge to the forced linear
  rule and leave [0, 1]);
* dependence error of fixed-t-draw schemes whose marginal is matched
  using knowledge of n, and the known-n benchmark expected draw count;
* collision factories for a Bernoulli(1/n) event and first-repeat times.

Only the Python standard library is used.  Rational quantities are
fractions.Fraction; Poisson series are floats summed until the terms are
below 1e-18 (the omitted tail is far below every printed digit).
"""

from fractions import Fraction
from math import comb, exp, factorial, perm, sqrt


# ---------------------------------------------------------------- target

def target_marginal(n, k=1):
    """P(a given element is included) = k/n, exact."""
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    return Fraction(k, n)


def target_joint(n, s, k=1):
    """P(s given distinct elements are all included) = (k/n)^s, exact."""
    if not 0 <= s <= n:
        raise ValueError("need 0 <= s <= n")
    return Fraction(k, n) ** s


def target_size_pmf(n, k=1):
    """Distribution of |S| ~ Binomial(n, k/n), exact Fractions."""
    p = Fraction(k, n)
    return [Fraction(comb(n, s)) * p ** s * (1 - p) ** (n - s)
            for s in range(n + 1)]


def tv_distance(pmf_a, pmf_b):
    """Total variation distance between two pmfs on {0, 1, ...}."""
    m = max(len(pmf_a), len(pmf_b))
    a = list(pmf_a) + [0] * (m - len(pmf_a))
    b = list(pmf_b) + [0] * (m - len(pmf_b))
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


# ------------------------------------------------------------ lower bounds

def lower_bound_expected_draws(k=1):
    """E[#draws] >= k for any exact sampler.

    The output S only contains elements that were drawn at least once, so
    |S| <= #distinct drawn <= #draws pointwise, and E|S| = k.
    """
    return Fraction(k)


def lower_bound_fixed_p(n, p):
    """E[#draws] >= p*n if every element must be included with prob. p.

    P(a given element is ever drawn) <= E[#times it is drawn]
    = E[#draws]/n, and inclusion requires being drawn.  For fixed p > 0
    this is unbounded in n: no sampler with finite expected draws works
    for all n (the abstract's impossibility for Binomial(n, p), in
    expectation form).
    """
    return p * n


PAPER_CONSTANT = (exp(2) + 3) / 2  # (e^2+3)/2 = 5.1945... per unit k


def paper_bound(k, n=None):
    """The abstract's claimed bound (e^2+3)k/2 - 1 + O(1/n), main term."""
    return PAPER_CONSTANT * k - 1


# ------------------------------------------------------- one-draw / t-draw

def one_draw_joint(n):
    """Draw once, include the drawn element: marginal 1/n is exact but
    two given elements are never both included (target 1/n^2)."""
    return Fraction(0)


def one_draw_size_tv(n):
    """TV between |S| = 1 a.s. and Binomial(n, 1/n), exact."""
    return tv_distance([Fraction(0), Fraction(1)], target_size_pmf(n))


def t_draw_seen_prob(n, t):
    """P(a given element appears in t uniform draws), exact."""
    return 1 - Fraction(n - 1, n) ** t


def t_draw_both_seen_prob(n, t):
    """P(two given elements both appear in t draws), exact."""
    if n < 2:
        raise ValueError("need n >= 2")
    return (1 - 2 * Fraction(n - 1, n) ** t
            + Fraction(n - 2, n) ** t)


def t_draw_matched_q(n, t, k=1):
    """Inclusion prob. q for each distinct drawn element so that the
    marginal equals k/n exactly.  Requires knowing n (and q <= 1)."""
    return Fraction(k, n) / t_draw_seen_prob(n, t)


def t_draw_joint_ratio(n, t, k=1):
    """P(both included) / (k/n)^2 for the marginal-matched t-draw scheme.
    1 would be independence; the scheme is always below it."""
    q = t_draw_matched_q(n, t, k)
    joint = q * q * t_draw_both_seen_prob(n, t)
    return joint / Fraction(k, n) ** 2


def occupancy_pmf(n, t):
    """Distribution of #distinct elements in t draws, exact DP."""
    # dp[d] = P(d distinct so far)
    dp = [Fraction(1)] + [Fraction(0)] * min(n, t)
    for _ in range(t):
        ndp = [Fraction(0)] * len(dp)
        for d, prob in enumerate(dp):
            if prob == 0:
                continue
            ndp[d] += prob * Fraction(d, n)
            if d + 1 < len(ndp):
                ndp[d + 1] += prob * Fraction(n - d, n)
        dp = ndp
    return dp


def t_draw_size_pmf(n, t, q):
    """|S| distribution: distinct count thinned by inclusion prob. q."""
    occ = occupancy_pmf(n, t)
    pmf = [Fraction(0)] * (len(occ))
    for d, pd in enumerate(occ):
        for s in range(d + 1):
            pmf[s] += pd * comb(d, s) * q ** s * (1 - q) ** (d - s)
    return pmf


# --------------------------------------------------------- Poisson schemes
# Draw a Poisson(lam) number of elements.  By Poisson splitting the counts
# per element are independent Poisson(lam/n), so any per-element rule
# "include with probability f(count)" (independent bits per element) gives
# EXACT independence across elements.  Only the marginal can be wrong.

def poisson_pmf_list(mu, tol=1e-18):
    """[P(C=0), P(C=1), ...] for C ~ Poisson(mu), truncated at tol."""
    probs = [exp(-mu)]
    c = 0
    while probs[-1] > tol or c <= mu:
        c += 1
        probs.append(probs[-1] * mu / c)
        if c > 10000:
            break
    return probs


def poisson_marginal(n, lam, f):
    """E[f(C)], C ~ Poisson(lam/n): marginal inclusion probability."""
    return sum(p * f(c) for c, p in enumerate(poisson_pmf_list(lam / n)))


def f_distinct(c):
    """Include iff drawn at least once."""
    return 1.0 if c >= 1 else 0.0


def f_odd(c):
    """Include iff drawn an odd number of times."""
    return 1.0 if c % 2 == 1 else 0.0


def make_f_truncated_linear(lam, k=1, alpha=1.0):
    """f(c) = min(alpha*k*c/lam, 1): the forced exact rule k*c/lam,
    truncated to a probability (alpha > 1 optionally boosts it)."""
    def f(c):
        return min(alpha * k * c / lam, 1.0)
    return f


def poisson_rel_error(n, lam, f, k=1):
    """poisson_marginal / (k/n) - 1."""
    return poisson_marginal(n, lam, f) / (k / n) - 1.0


def poisson_size_tv(n, lam, f, k=1):
    """TV between Binomial(n, marginal) (independence is exact) and the
    target Binomial(n, k/n)."""
    p = poisson_marginal(n, lam, f)
    pmf = [comb(n, s) * p ** s * (1 - p) ** (n - s) for s in range(n + 1)]
    target = [float(x) for x in target_size_pmf(n, k)]
    return tv_distance(pmf, target)


def best_boost_alpha(lam, k=1, n_max=300, grid=200):
    """Grid-search alpha >= 1 minimising max |relative marginal error|
    over n = 2k..n_max for the boosted truncated-linear rule (n = k has
    target inclusion probability 1 and is excluded; see README).
    Returns (alpha, max_rel_error)."""
    # Precompute Poisson probabilities per n once.
    table = {n: poisson_pmf_list(lam / n) for n in range(2 * k, n_max + 1)}
    best = None
    for i in range(grid + 1):
        alpha = 1.0 + i / grid  # 1.00 .. 2.00
        worst = 0.0
        for n, probs in table.items():
            marg = sum(p * min(alpha * k * c / lam, 1.0)
                       for c, p in enumerate(probs))
            worst = max(worst, abs(marg / (k / n) - 1.0))
        if best is None or worst < best[1]:
            best = (alpha, worst)
    return best


# ------------------------------------------- finite-n exact Poisson matching

def solve_linear(A, b):
    """Gaussian elimination with partial pivoting (floats)."""
    m = len(b)
    M = [list(A[i]) + [b[i]] for i in range(m)]
    for i in range(m):
        piv = max(range(i, m), key=lambda r: abs(M[r][i]))
        if abs(M[piv][i]) < 1e-14:
            raise ValueError("singular system")
        M[i], M[piv] = M[piv], M[i]
        for r in range(m):
            if r != i:
                factor = M[r][i] / M[i][i]
                for c in range(i, m + 1):
                    M[r][c] -= factor * M[i][c]
    return [M[i][m] / M[i][i] for i in range(m)]


def match_f_finite_n(lam, ns, k=1):
    """Solve for f(1..m), m = len(ns), so the Poisson marginal equals k/n
    for every n in ns, with f(0) = 0 and f(c) = 1 for c > m (tail folded
    into the equations).  Returns the list [f(1), ..., f(m)] (floats);
    entries typically leave [0, 1] as m grows, approaching k*c/lam."""
    m = len(ns)
    A, b = [], []
    for n in ns:
        probs = poisson_pmf_list(lam / n)
        row = [probs[c] if c < len(probs) else 0.0 for c in range(1, m + 1)]
        tail = sum(probs[m + 1:])  # f(c) = 1 there
        A.append(row)
        b.append(k / n - tail)
    return solve_linear(A, b)


def matched_f_marginal(n, lam, f_values):
    """Marginal of the finite-n matched rule at an arbitrary n."""
    m = len(f_values)
    probs = poisson_pmf_list(lam / n)
    total = sum(probs[c] * f_values[c - 1]
                for c in range(1, min(m, len(probs) - 1) + 1))
    total += sum(probs[m + 1:])
    return total


def mixed_poisson_match_two(lam1, lam2, n_match=2, k=1):
    """Weights (w, 1-w) for a two-point mixed Poisson total Lambda in
    {lam1, lam2} with distinct-inclusion, matching marginal k/n_match.
    Returns (w, E[Lambda]).  Matching one n forces E[Lambda] > k, so the
    large-n marginal overshoots by the factor E[Lambda]/k."""
    a1 = 1 - exp(-lam1 / n_match)
    a2 = 1 - exp(-lam2 / n_match)
    w = (k / n_match - a2) / (a1 - a2)
    return w, w * lam1 + (1 - w) * lam2


def mixed_poisson_marginal(n, points):
    """Marginal for distinct-inclusion with Lambda ~ points [(w, lam)]."""
    return sum(w * (1 - exp(-lam / n)) for w, lam in points)


def jensen_cap(n, mean_lam):
    """Upper bound E[1 - exp(-Lambda/n)] <= 1 - exp(-E[Lambda]/n) for
    distinct-inclusion mixed Poisson.  Exactness at large n forces
    E[Lambda] = k, capping the n = k marginal at 1 - e^-1 < 1."""
    return 1 - exp(-mean_lam / n)


# ------------------------------------------------------------- known-n bench

def known_n_expected_draws(n, k=1):
    """If n is KNOWN: sample S ~ Binomial(n, k/n) with bits, then draw
    until S distinct elements seen (rejection).  Exact expectation
    sum_s P(S=s) * sum_{i<s} n/(n-i).  Exact Fractions: keep n <= ~200."""
    pmf = target_size_pmf(n, k)
    total = Fraction(0)
    for s, ps in enumerate(pmf):
        total += ps * sum(Fraction(n, n - i) for i in range(s))
    return total


def known_n_expected_draws_float(n, k=1):
    """Float version for large n (Binomial pmf by recurrence)."""
    p = k / n
    if p >= 1:  # S = n surely: coupon collector n * H_n
        return sum(n / (n - i) for i in range(n))
    pmf = (1 - p) ** n
    total = 0.0
    harmonic = 0.0  # sum_{i<s} n/(n-i), updated as s grows
    for s in range(n + 1):
        if s:
            harmonic += n / (n - s + 1)
            pmf *= (n - s + 1) / s * p / (1 - p) if p < 1 else 0.0
        total += pmf * harmonic
        if s > k + 60 * sqrt(k + 1) + 60:
            break
    return total


# -------------------------------------------------------- collision factories

def pair_factory_expected_draws(n):
    """Bernoulli(1/n) event: repeat disjoint draw pairs until a pair
    matches.  Each pair matches with prob. 1/n, so E[draws] = 2n."""
    return Fraction(2 * n)


def first_repeat_pmf(n):
    """P(first repeat occurs at draw t), t = 2..n+1, exact.
    Returns dict t -> Fraction."""
    pmf = {}
    for t in range(2, n + 2):
        # first t-1 distinct, draw t repeats one of them
        pmf[t] = Fraction(perm(n, t - 1), n ** (t - 1)) * Fraction(t - 1, n)
    return pmf


def first_repeat_expected(n):
    """E[draws until first repeat] = sum_{t>=0} P(first t distinct)."""
    return sum(Fraction(perm(n, t), n ** t) for t in range(n + 1))


def collision_prob_t_draws(n, t):
    """P(some collision among t draws) = 1 - (n)_t / n^t, exact."""
    if t > n:
        return Fraction(1)
    return 1 - Fraction(perm(n, t), n ** t)


def poisson1_size_tv(n, k=1):
    """TV between Binomial(n, k/n) and Poisson(k) (the n -> infinity
    size limit), float."""
    target = [float(x) for x in target_size_pmf(n, k)]
    pois = [exp(-k) * k ** s / factorial(s) for s in range(n + 1)]
    return tv_distance(target, pois)


def sqrt_pi_n_over_2(n):
    return sqrt(3.141592653589793 * n / 2)
