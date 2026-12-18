from urdutok.eval.stats import bootstrap_ci, mcnemar, paired_bootstrap


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([1, 2, 3, 4], lambda xs: sum(xs) / len(xs), seed=0)
    assert lo <= 2.5 <= hi and hi - lo < 3


def test_bootstrap_ci_of_constant_is_degenerate():
    assert bootstrap_ci([5, 5, 5], lambda xs: sum(xs) / len(xs), seed=0) == (5.0, 5.0)


def test_bootstrap_ci_is_deterministic():
    values = [0.1, 0.4, 0.35, 0.8, 0.2]
    first = bootstrap_ci(values, lambda xs: sum(xs) / len(xs), seed=7)
    second = bootstrap_ci(values, lambda xs: sum(xs) / len(xs), seed=7)
    assert first == second


def test_paired_bootstrap_of_identical_series_is_zero():
    lo, hi = paired_bootstrap([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], seed=0)
    assert lo == 0.0 and hi == 0.0


def test_mcnemar_p():
    assert mcnemar(10, 0) < 0.01
    assert mcnemar(5, 5) > 0.5


def test_mcnemar_is_symmetric_and_handles_no_trials():
    assert mcnemar(7, 2) == mcnemar(2, 7)
    assert mcnemar(0, 0) == 1.0
