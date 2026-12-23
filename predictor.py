"""Simulate hundreds of future price paths and highlight the most probable one. Theory and limits: README.md"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from arch import arch_model

TRAIN = 1000  # daily returns the model learns from (about 4 years)
POOL = 10_000  # extra simulated paths used only to measure probabilities


def fetch(ticker):
    """Daily closes, adjusted for splits and dividends, oldest first."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker, safe='')}?range=10y&interval=1d"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as reply:
            data = json.load(reply)["chart"]["result"][0]
    except urllib.error.HTTPError as e:
        sys.exit(f"Yahoo Finance has no data for {ticker!r} (HTTP {e.code}). NSE stocks end in .NS, e.g. RELIANCE.NS")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach Yahoo Finance: {e.reason}")
    closes = np.array(data["indicators"]["adjclose"][0].get("adjclose", []), float)
    return closes[np.isfinite(closes) & (closes > 0)]  # Yahoo leaves gaps on some holidays


def simulate(returns, days, n, seed=0):
    """n paths of cumulative log return: GJR-GARCH volatility, shocks resampled from the asset's own history."""
    fit = arch_model(100 * returns, mean="Constant", p=1, o=1, q=1).fit(disp="off")
    forecast = fit.forecast(
        horizon=days, method="bootstrap", simulations=n, random_state=np.random.RandomState(seed), reindex=False
    )
    # Zero drift: a trend estimated from past returns is mostly noise (Merton 1980) and did not improve the backtest.
    daily = forecast.simulations.values[0] - fit.params["mu"]
    return daily.cumsum(axis=1) / 100


def most_probable(paths, pool):
    """Index of the path with the most probable tube around it, that probability, a typical path's, and the tube width."""
    width = pool[:, -1].std()
    choose, measure = np.array_split(pool, 2)  # measuring on unseen paths keeps the winner's score unbiased

    def inside(path, others):
        return (np.abs(others - path).max(axis=1) < width).mean()

    scores = np.array([inside(p, choose) for p in paths])
    best = scores.argmax()
    return best, inside(paths[best], measure), np.median(scores), width


def backtest(returns, days, n):
    """Replay past forecasts on non-overlapping windows and compare them with what happened."""
    rows = []
    for t in range(TRAIN, len(returns) - days + 1, days):
        sims = simulate(returns[t - TRAIN : t], days, n + POOL)
        best, prob, _, width = most_probable(sims[:n], sims[n:])
        path, actual = sims[best], returns[t : t + days].cumsum()
        low90, low50, high50, high90 = np.percentile(sims[:, -1], [5, 25, 75, 95])
        end = actual[-1]
        rows.append((
            prob, np.abs(actual - path).max() < width, low50 < end < high50, low90 < end < high90,
            abs(end - path[-1]), abs(end),
        ))
    if not rows:
        sys.exit(f"Backtest needs more than {TRAIN + days} days of history, found {len(returns)}")
    claimed, hit, in50, in90, error, error_flat = np.mean(rows, axis=0)
    print(f"Backtest: {len(rows)} past {days}-day forecasts")
    print(f"  Price stayed near the highlighted path: {hit:.0%} of the time (forecast said {claimed:.0%})")
    print(f"  Final price inside the 50% range: {in50:.0%}, inside the 90% range: {in90:.0%}")
    print(f"  Average miss at the end: {error:.1%} for the highlighted path, {error_flat:.1%} for guessing 'no change'")


def plot(ticker, history, paths, best, prob, width, low, high, file):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    last, days = history[-1], len(low) - 1
    x = np.arange(days + 1)
    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.plot(x, paths.T, color="#9c9c9c", lw=0.5, alpha=0.25, zorder=1)
    ax.fill_between(x, paths[best] * np.exp(-width), paths[best] * np.exp(width), color=blue, alpha=0.15, lw=0, zorder=2)
    ax.plot(x, low, color=muted, lw=1.2, ls="--", zorder=3)
    ax.plot(x, high, color=muted, lw=1.2, ls="--", zorder=3)
    ax.plot(np.arange(1 - len(history), 1), history, color=ink, lw=2, zorder=4)
    ax.plot(x, paths[best], color=blue, lw=2.5, zorder=5)
    ax.axvline(0, color=muted, lw=0.8)
    for y, text, color in ((high[-1], f"95th percentile {high[-1]:,.2f}", muted),
                           (paths[best][-1], f"Most probable path {paths[best][-1]:,.2f}", ink),
                           (low[-1], f"5th percentile {low[-1]:,.2f}", muted)):
        ax.annotate(text, (days, y), xytext=(8, 0), textcoords="offset points", va="center", color=color)
    ax.set_title(f"{ticker}: {len(paths)} simulated paths, last price {last:,.2f}\n"
                 f"{prob:.0%} chance of staying in the shaded zone around the blue path for all {days} days",
                 loc="left", color=ink)
    ax.set(xlabel="Trading days from the last close", ylabel="Price")
    ax.set_xlim(1 - len(history), days)
    # A few extreme paths would otherwise squash the rest of the chart.
    ax.set_ylim(min(history.min(), np.percentile(paths[:, -1], 0.5)) * 0.99, max(history.max(), np.percentile(paths[:, -1], 99.5)) * 1.01)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(file, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", help="Yahoo Finance symbol, e.g. ^NSEI, RELIANCE.NS, AAPL, BTC-USD")
    parser.add_argument("--days", type=int, default=20, help="trading days ahead, up to 90 (default 20)")
    parser.add_argument("--paths", type=int, default=500, help="paths to simulate and draw (default 500)")
    parser.add_argument("--backtest", action="store_true", help="also check the method on this ticker's past")
    args = parser.parse_args()
    if not (1 <= args.days <= 90 and 1 <= args.paths <= 5000):  # arch needs 5x more history than horizon
        parser.error("--days must be 1 to 90 and --paths 1 to 5000")

    prices = fetch(args.ticker)
    returns = np.diff(np.log(prices))
    if len(returns) < 500:
        sys.exit(f"{args.ticker} has only {len(returns)} days of history; the model needs at least 500")

    sims = simulate(returns[-TRAIN:], args.days, args.paths + POOL)
    best, prob, typical, width = most_probable(sims[: args.paths], sims[args.paths :])
    last = prices[-1]
    fan = last * np.exp(np.pad(sims, ((0, 0), (1, 0))))  # column 0 is today's price
    low, low50, high50, high = np.percentile(fan, [5, 25, 75, 95], axis=0)
    file = re.sub(r"\W+", "_", args.ticker).strip("_") + ".png"
    plot(args.ticker, prices[-60:], fan[: args.paths], best, prob, width, low, high, file)

    print(f"{args.ticker}: last price {last:,.2f}, {args.paths} paths, {args.days} trading days ahead")
    print(f"  Most probable path ends at {fan[best, -1]:,.2f}")
    print(f"  Chance the price stays within {np.expm1(width):.1%} of it on every day: {prob:.0%} (typical path: {typical:.0%})")
    print(f"  50% range at the end: {low50[-1]:,.2f} to {high50[-1]:,.2f}")
    print(f"  90% range at the end: {low[-1]:,.2f} to {high[-1]:,.2f}")
    print(f"  Chart: {file}")
    if args.backtest:
        backtest(returns, args.days, args.paths)


if __name__ == "__main__":
    main()
