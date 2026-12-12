# Options Wheel Strategy Simulation

A Python study of the options "wheel" (sell cash-secured puts, get assigned, sell covered calls, repeat) compared with simply holding the stock. It simulates 5,000 one-year price paths, prices the options with Black-Scholes, and measures return, volatility and drawdown.

**Everything is simulated.** The prices are random and the option prices come from a textbook model. This is a teaching and analysis project, not advice or a forecast.

**Start here:** [`wheel_strategy_analysis.ipynb`](wheel_strategy_analysis.ipynb) (charts and tables are saved in the notebook, so it renders on GitHub).

## What it shows

Base case: 8% stock drift, 25% volatility, fair option prices, 30-delta strikes, 5,000 paths.

| | Wheel | Buy and hold |
|---|---|---|
| Mean 1-year return | 5.8% | 8.2% |
| Median 1-year return | 9.0% | 5.1% |
| Probability of a loss | 27.8% | 42.9% |
| Annualised volatility | 12.8% | 24.6% |
| Average max drawdown | -10.3% | -18.9% |
| Worst max drawdown | -53.4% | -58.5% |

Main findings:

- The wheel trades upside for steadiness: lower volatility and smaller typical drawdowns, but it gives up most of the gain in strong markets (11.7% vs 34.8% in a +30% regime).
- It does not remove tail risk. The worst simulated drawdown was close to buy-and-hold's.
- Choosing a higher strike delta mostly adds risk: moving from 0.10 to 0.50 raised mean return from 5.2% to 6.1% but volatility from 8.5% to 15.1%.
- The result is most sensitive to how richly the options are priced. The wheel only matched buy-and-hold's average once implied volatility was about 10% above the stock's true volatility, and the simulation assumes that premium rather than proving it.

## What is in the notebook

1. One simulated year, step by step, with the trade log and a chart of strikes, assignments and call-aways
2. Monte Carlo comparison over 5,000 paths
3. Bear, flat, base and bull market regimes
4. A sweep of the strike delta
5. Sensitivity to option richness (implied vs realised volatility)
6. Takeaways and a list of model limitations

## Files

| File | Purpose |
|---|---|
| `wheel_strategy_analysis.ipynb` | The analysis, with outputs saved |
| `wheel.py` | The simulation: GBM prices, Black-Scholes, the vectorised wheel, metrics |
| `requirements.txt` | Python dependencies |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook wheel_strategy_analysis.ipynb
```

All simulations use fixed random seeds, so results are reproducible.

## Design notes

- **Vectorised:** all 5,000 paths run at once with NumPy, so a full scenario runs in a fraction of a second.
- **Delta-based strikes** are computed in closed form from Black-Scholes, not searched for numerically.
- **Checks I ran:** put-call parity holds, and the strikes chosen for 0.30 delta come back as exactly 0.30 delta when re-priced.
- **Model limits:** GBM has no fat tails or volatility clustering, there are no costs, dividends or early assignment, and drawdown is measured at cycle ends. The notebook lists these in full.

## How this was built

I built this with an AI assistant and verified it by running and inspecting it. One thing the review caught: an early version paid no interest on the wheel's cash while buy-and-hold was fully invested, which biased the comparison against the wheel. I fixed it so cash earns the same risk-free rate used to price the options, and re-ran every result.

## License

MIT
