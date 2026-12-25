"""Benchmark tables for unknownuniform-lab (stdlib only).

Run: python3 -m benchmarks.bench
"""

from unknownuniform.core import (
    PAPER_CONSTANT,
    best_boost_alpha,
    collision_prob_t_draws,
    f_distinct,
    f_odd,
    first_repeat_expected,
    jensen_cap,
    known_n_expected_draws_float,
    make_f_truncated_linear,
    match_f_finite_n,
    matched_f_marginal,
    mixed_poisson_marginal,
    mixed_poisson_match_two,
    one_draw_size_tv,
    paper_bound,
    poisson_marginal,
    poisson_rel_error,
    poisson_size_tv,
    poisson1_size_tv,
    sqrt_pi_n_over_2,
    t_draw_joint_ratio,
    t_draw_matched_q,
)


def table1_bounds():
    print("== 1. Expected-draw bounds: trivial lower k vs paper claim ==")
    print(f"(e^2+3)/2 = {PAPER_CONSTANT:.6f}")
    for k in (1, 2, 3, 5, 10):
        print(f"k={k:2d}  lower={k}  paper main term={paper_bound(k):.4f}"
              f"  ratio/k={paper_bound(k) / k:.4f}")


def table2_one_draw():
    print("\n== 2. One draw, include it: marginal exact, independence not ==")
    for n in (2, 3, 5, 10, 50):
        print(f"n={n:3d}  marginal=1/{n}  joint=0 (target {1/n**2:.6f})"
              f"  size TV={float(one_draw_size_tv(n)):.6f}")


def table3_t_draw():
    print("\n== 3. t draws, include distinct w.p. q matched to marginal"
          " (needs n) ==")
    for n in (5, 10, 100):
        row = []
        for t in (1, 2, 3, 5, 10, 20):
            row.append(f"t={t}: q={float(t_draw_matched_q(n, t)):.4f}"
                       f" joint/target={float(t_draw_joint_ratio(n, t)):.4f}")
        print(f"n={n:3d}  " + "  ".join(row))


def table4_poisson_rules():
    print("\n== 4. Poisson(lam) draws, per-element rule f(count):"
          " independence exact, marginal relative error ==")
    for lam in (1.0, 2.0, 3.0, 5.0, 10.0):
        rules = [("distinct", f_distinct), ("odd", f_odd),
                 ("trunc-lin", make_f_truncated_linear(lam))]
        for name, f in rules:
            errs = {n: poisson_rel_error(n, lam, f)
                    for n in (2, 5, 10, 100)}
            worst = max(abs(poisson_rel_error(n, lam, f))
                        for n in range(2, 501))
            print(f"lam={lam:5.1f} {name:9s} relerr n=2:{errs[2]:+.4f}"
                  f" n=5:{errs[5]:+.4f} n=10:{errs[10]:+.4f}"
                  f" n=100:{errs[100]:+.6f} worst[2,500]={worst:.4f}")


def table5_boost():
    print("\n== 5. Boosted truncated-linear f(c)=min(alpha*c/lam,1),"
          " alpha grid search, n in [2,300] ==")
    for lam in (2.0, 3.0, 4.0, 5.0, PAPER_CONSTANT, 7.0, 10.0):
        alpha, err = best_boost_alpha(lam, n_max=300, grid=200)
        base = max(abs(poisson_rel_error(n, lam,
                                          make_f_truncated_linear(lam)))
                   for n in range(2, 301))
        print(f"lam={lam:.4f}  alpha={alpha:.3f}  worst relerr"
              f" {base:.6f} -> {err:.6f}")


def table6_k_scaling():
    print("\n== 6. k scaling, lam=5k truncated-linear: rel. marginal error ==")
    for k in (1, 2, 3, 5):
        lam = 5.0 * k
        f = make_f_truncated_linear(lam, k)
        print(f"k={k} lam={lam:.0f}  n=k:{poisson_rel_error(k, lam, f, k):+.4f}"
              f"  n=2k:{poisson_rel_error(2*k, lam, f, k):+.4f}"
              f"  n=10k:{poisson_rel_error(10*k, lam, f, k):+.6f}"
              f"  sizeTV(n=10k)={poisson_size_tv(10*k, lam, f, k):.6f}")


def table7_finite_match():
    print("\n== 7. Finite-n exact f matching (Poisson lam=1, f(c> m)=1):"
          " solutions leave [0,1] toward forced f(c)=c ==")
    for m in (2, 3, 4, 5, 7):
        ns = list(range(2, m + 2))
        f = match_f_finite_n(1.0, ns)
        err_next = matched_f_marginal(m + 2, 1.0, f) * (m + 2) - 1
        print(f"match n=2..{m+1}  f={[round(x, 4) for x in f]}"
              f"  relerr at n={m+2}: {err_next:+.4f}")


def table8_mixed_poisson():
    print("\n== 8. Mixed Poisson distinct-inclusion: match n=2 exactly ==")
    for lam1, lam2 in [(1.0, 3.0), (1.0, 2.0), (0.5, 2.0), (1.0, 1.5)]:
        w, mean_lam = mixed_poisson_match_two(lam1, lam2)
        points = [(w, lam1), (1 - w, lam2)]
        print(f"Lambda in {{{lam1},{lam2}}} w={w:.4f} E[Lambda]={mean_lam:.4f}"
              f"  marginal*n: n=2:{mixed_poisson_marginal(2, points)*2:.4f}"
              f" n=10:{mixed_poisson_marginal(10, points)*10:.4f}"
              f" n=1000:{mixed_poisson_marginal(1000, points)*1000:.4f}")
    print(f"Jensen cap with E[Lambda]=1: n=1 marginal <= {jensen_cap(1, 1.0):.6f}"
          f" (target 1), n=2 <= {jensen_cap(2, 1.0):.6f} (target 0.5)")


def table9_known_n():
    print("\n== 9. Known-n benchmark expected draws (bits + rejection) ==")
    for k in (1, 2, 5):
        row = "  ".join(
            f"n={n}:{known_n_expected_draws_float(n, k):.4f}"
            for n in (5, 10, 100, 1000) if n >= k)
        print(f"k={k}  {row}   (unknown-n paper main term"
              f" {paper_bound(k):.4f})")


def table10_collisions():
    print("\n== 10. Collisions: first-repeat time, pair factory, size limit ==")
    for n in (2, 3, 5, 10, 100):
        print(f"n={n:3d}  E[first repeat]={float(first_repeat_expected(n)):.4f}"
              f"  sqrt(pi n/2)={sqrt_pi_n_over_2(n):.4f}"
              f"  P(collision in 2 draws)={float(collision_prob_t_draws(n, 2)):.4f}"
              f"  pair-factory E[draws]={2*n}"
              f"  TV(Bin(n,1/n),Pois(1))={poisson1_size_tv(n):.6f}")


if __name__ == "__main__":
    table1_bounds()
    table2_one_draw()
    table3_t_draw()
    table4_poisson_rules()
    table5_boost()
    table6_k_scaling()
    table7_finite_match()
    table8_mixed_poisson()
    table9_known_n()
    table10_collisions()
