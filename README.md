# Market price predictor

Simulates hundreds of possible future price paths for any stock, index, currency or coin, then highlights the most probable one and tells you how probable it is.

![500 simulated NIFTY 50 paths with the most probable one in blue](example.png)

## Use it with Python

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

```bash
python predictor.py ^NSEI
```

The symbol is any Yahoo Finance symbol: `RELIANCE.NS`, `AAPL`, `BTC-USD`, `USDINR=X`. The chart is saved next to where you run it.

| Option | Meaning |
|---|---|
| `--days 20` | trading days ahead, 1 to 90 |
| `--paths 500` | number of paths simulated and drawn |
| `--backtest` | also replays past forecasts for this symbol and shows how they did |

## Use it on TradingView

[`tradingview.pine`](tradingview.pine) is the same idea as a TradingView indicator, no install needed.

1. Open a chart on the daily timeframe, then open the Pine Editor.
2. Replace everything in the editor with the contents of `tradingview.pine` and click **Add to chart**.
3. The forecast appears over your latest 20 candles, with a blue summary box in the top right corner. It starts 20 bars ago and uses only what was known then, so the candles show what really happened.

In the indicator's settings, change **Start this many bars ago** to test other dates. Set it to 0 to forecast the future, then drag the chart to the left, because that forecast is drawn past the last candle.

If there is no blue box, click the red **!** next to the indicator's name to read the error. The script needs at least 550 bars of history before the start bar.

It draws 200 paths, not 500, and uses fixed volatility settings because Pine cannot fit them per symbol. In a Python copy of the same steps, over 3,621 past 20-day forecasts on the 12 markets listed below, the price stayed in the blue zone 53% of the time (forecast said 53%), and 89% of final prices were inside the 90% range. The path itself missed by 6.5% on average, slightly worse than 6.2% for guessing "no change".

Intraday charts, checked the same way on 12 US and Indian symbols: on 1-hour bars the forecast said 66% and 65% happened (2,410 forecasts), and on 15-minute bars it said 79% and 81% happened (486 forecasts). The percentages are higher because overnight gaps make the blue zone much wider, so it tells you less than on a daily chart.

The forecast is drawn once, when the indicator loads. Reload the chart to update it.

## What it can and cannot tell you

It is good at **how far** the price may move. It cannot tell you **which way**.

Results of `--backtest` averaged over 12 markets (NIFTY 50, Bank NIFTY, six NSE stocks, S&P 500, Apple, Tesla, gold), 884 past 20-day forecasts:

| Check | Forecast said | What happened |
|---|---|---|
| Price stayed near the highlighted path | 54% | 55% |
| Final price inside the 50% range | 50% | 48% |
| Final price inside the 90% range | 90% | 91% |
| Average miss of the highlighted path at the end | | 5.2% |
| Average miss of guessing "no change" | | 5.3% |

The last two rows matter most: as a single price target, the highlighted path is no better than assuming the price stays where it is. Its small ups and downs are random. With a different random seed the NIFTY path ended anywhere from -0.4% to +0.9%, while its probability stayed at 51% to 56%.

Single markets vary more than the average. For NIFTY 50 the forecast said 57% and 49% happened (73 forecasts). Only the 20-day horizon was checked across markets.

This is not investment advice.

## The theory

**1. Simulate realistic paths.** The textbook Monte Carlo model is geometric Brownian motion:

$$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$$

It assumes constant volatility and bell-curve shocks. Real returns have [fat tails, volatility that comes in clusters, and volatility that rises after falls](https://arxiv.org/abs/2311.07738v2) (Cont 2001). So the simulator uses GJR-GARCH(1,1), where volatility reacts to each simulated day, and more strongly to losses:

$$r_t = \sigma_t z_t, \qquad \sigma_t^2 = \omega + (\alpha + \gamma\,\mathbf{1}_{r_{t-1}<0})\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2$$

[Hansen and Lunde (2005)](https://www.bauer.uh.edu/rsusmel/phd/HansenLunde_Garch.pdf) compared 330 volatility models and found that plain GARCH(1,1) loses on stock returns to models with this kind of loss effect.

The shocks $z_t$ are not drawn from a formula. They are resampled from the asset's own past, which keeps its real crashes and jumps. This is [filtered historical simulation](https://econpapers.repec.org/RePEc:bla:eufman:v:8:y:2002:i:1:p:31-58) (Barone-Adesi, Giannopoulos and Vosper), run with the [`arch`](https://arch.readthedocs.io/en/stable/univariate/forecasting.html) library.

**2. Assume no trend.** [Merton (1980)](https://www.nber.org/papers/w0444) showed that average return needs a very long history to estimate, however often you sample prices. [Goyal and Welch](https://www.nber.org/papers/w10483) found that none of the popular predictors would have helped a real investor beat the historical average. In the backtest, adding the past trend did not improve forecasts either. So the simulated log price has zero drift.

**3. Find the most probable path.** Any exact path has probability zero, so the question has to be: how likely is the price to stay *close* to this path the whole way? That is the [Onsager–Machlup](https://arxiv.org/pdf/2407.04290) definition of a most probable path, a tube of width $\varepsilon$ around a path $\varphi$ (in log price):

$$\varphi^* = \arg\max_{\varphi}\; P\Big(\max_{t}\,|X_t - \varphi_t| < \varepsilon\Big)$$

The probability is estimated by counting, for each drawn path, how many of 5,000 other simulated paths stay inside its tube. The winner is then re-measured on 5,000 fresh paths, so picking the best one does not inflate its number. $\varepsilon$ is one standard deviation of the simulated final return. Counting neighbours like this is also the [h-modal depth](https://search.r-project.org/CRAN/refmans/ddalpha/html/depthf.hM.html) used in statistics to find the most typical curve in a set (Cuevas, Febrero and Fraiman 2007).

## Tests

```bash
pip install pytest && pytest
```
