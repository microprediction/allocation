"""#111: historical CVaR must use only the requested mass at the cutoff."""
import numpy as np
import pytest

from allocation.backtest import portfolio_metrics


@pytest.mark.parametrize(
    "rets, es95, es99",
    [
        (np.r_[-1.0, np.zeros(99)], 0.20, 1.0),
        (np.r_[np.zeros(199), -0.04], 0.004, 0.02),
        (np.full(100, -0.01), 0.01, 0.01),
        # At 95% the worst 1.5 days include only half of the second loss.
        (np.r_[-0.03, np.linspace(0, 0.027, 28), -0.12], 0.09, 0.12),
    ],
)
def test_expected_shortfall_uses_exact_tail_mass(rets, es95, es99):
    metrics = portfolio_metrics(rets, np.ones((len(rets), 1)))
    assert metrics["cvar_95"] == pytest.approx(es95)
    assert metrics["cvar_99"] == pytest.approx(es99)
