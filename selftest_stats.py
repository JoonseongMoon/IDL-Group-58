"""Checks for the inference helpers (doc 16 A1). No DB II data used.
Usage: python selftest_stats.py"""
import numpy as np

from cleanstudy.stats import bootstrap_ci, equivalence_test, family_h1, h2, h3, holm, sign_flip_test, weighted_test


def main():
    rng = np.random.default_rng(1)
    # 1. type I error near 0.05 under a symmetric null, 45 sources
    rej = 0
    for i in range(400):
        d = rng.standard_t(4, size=45) * 0.01
        p, _ = sign_flip_test(d, n_perm=2000, seed=i)
        rej += p < 0.05
    print(f"null rejection rate, 45 sources, 400 sims: {rej / 400:.3f} (expect about 0.05)")
    assert 0.02 <= rej / 400 <= 0.09

    # 2. exact enumeration matches Monte Carlo for 12 sources
    d = rng.normal(0.004, 0.01, size=12)
    pe, _ = sign_flip_test(d, exact_max_n=16)
    pm, _ = sign_flip_test(d, exact_max_n=0, n_perm=200_000, seed=3)
    print(f"exact p {pe:.4f}, Monte Carlo p {pm:.4f}")
    assert abs(pe - pm) < 0.01

    # 3. a real effect is found
    d = rng.normal(0.01, 0.01, size=45)
    p, m = sign_flip_test(d, n_perm=20_000)
    print(f"effect 0.01 with SD 0.01: mean {m:.4f}, p {p:.5f}")
    assert p < 0.001

    # 4. Holm against a hand computed case
    adj = holm([0.01, 0.04, 0.03, 0.20])
    print("Holm", np.round(adj, 3))
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])

    # 5. noninferiority shift. Mean -0.002 with margin 0.005 should pass, margin 0.001 should not
    d = rng.normal(-0.002, 0.004, size=45)
    print("H3 margin 0.005", h3(d, 0.005, n_perm=20_000))
    print("H3 margin 0.001", h3(d, 0.001, n_perm=20_000))

    # 6. family and H2 run end to end
    fam = family_h1({r: rng.normal(mu, 0.01, 45) for r, mu in [("R0", -0.01), ("R6", 0.0), ("R5", 0.001), ("N2", -0.02)]},
                    n_perm=20_000, delta=0.01)
    for row in fam:
        print(row)
    print("H2", h2(rng.normal(0.006, 0.01, 45), rng.normal(0.0, 0.02, 45), m_L=0.01, n_perm=20_000))
    lo, hi = bootstrap_ci(rng.normal(0, 1, 45))
    assert lo < 0 < hi

    # 7. equivalence (A11). A precise null inside +-delta is declared equivalent, a noisy one or one beyond delta is not
    p_eq, _ = equivalence_test(rng.normal(0.0, 0.004, 37), 0.01, n_perm=20_000)
    p_far, _ = equivalence_test(rng.normal(0.012, 0.004, 37), 0.01, n_perm=20_000)
    p_wide, _ = equivalence_test(rng.normal(0.0, 0.05, 37), 0.01, n_perm=20_000)
    print(f"equivalence p, precise null {p_eq:.4f}, mean beyond delta {p_far:.4f}, noisy null {p_wide:.4f}")
    assert p_eq < 0.01 and p_far > 0.05 and p_wide > 0.05
    # type I error of the equivalence test at the boundary (true mean = delta) stays near or below 0.05
    rej = sum(equivalence_test(rng.normal(0.01, 0.01, 37), 0.01, n_perm=2000, seed=i)[0] < 0.05 for i in range(300))
    print(f"equivalence rejection at the boundary, 300 sims: {rej / 300:.3f} (expect at most about 0.05)")
    assert rej / 300 <= 0.09
    fam = family_h1({"R0": rng.normal(0, 0.003, 37), "R6": rng.normal(0.0005, 0.003, 37),
                     "R5": rng.normal(0.004, 0.003, 37), "N2": rng.normal(-0.02, 0.01, 37)}, n_perm=20_000, delta=0.01)
    dec = {r["rule"]: r["decision"] for r in fam}
    print("decisions with equivalence", dec)
    assert dec["R0"] == "no meaningful difference" and dec["N2"] == "harm"
    assert dec["R5"] in ("benefit, below delta", "no meaningful difference"), dec

    # 8. weighted test reduces to the plain test with equal weights
    x = rng.normal(0.002, 0.01, 30)
    assert abs(weighted_test(x, np.ones(30), n_perm=20_000, seed=5)[0] - sign_flip_test(x, n_perm=20_000, seed=5)[0]) < 1e-12
    print("all stats checks passed")


if __name__ == "__main__":
    main()
