import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import convolve, freqz
import warnings

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# 1. SYNTHETIC STOCK DATA GENERATOR
#    (Geometric Brownian Motion — no internet required)
# ──────────────────────────────────────────────────────────────────────────────

def generate_stock_data(n_days: int = 365, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic stock price data using Geometric Brownian Motion (GBM).

    GBM model:
        S(t) = S(0) * exp((mu - 0.5*sigma^2)*t + sigma*W(t))
    where W(t) is a Wiener process (standard Brownian motion).

    Parameters
    ----------
    n_days : int
        Number of trading days to simulate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    days   : np.ndarray  — integer day indices [0, n_days)
    prices : np.ndarray  — simulated closing prices
    """
    rng = np.random.default_rng(seed)

    S0 = 100.0  # initial price (USD)
    mu = 0.0003  # daily drift  (~7.5% annual)
    sigma = 0.018  # daily volatility (~28% annual)
    dt = 1.0  # one trading day

    # Daily log-returns ~ N((mu - 0.5*sigma^2)*dt,  sigma^2*dt)
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_days)

    prices = S0 * np.exp(np.cumsum(log_returns))
    prices = np.insert(prices, 0, S0)[:-1]  # starts at S0

    # Inject a realistic news-shock spike at day ~130
    prices[128:135] += np.linspace(0, 12, 7)
    prices[135:142] -= np.linspace(12, 0, 7)

    days = np.arange(n_days)
    return days, prices


# ──────────────────────────────────────────────────────────────────────────────
# 2. CONVOLUTION-BASED MOVING AVERAGE (CUSTOM IMPLEMENTATION)
# ──────────────────────────────────────────────────────────────────────────────

def ma_kernel(N: int) -> np.ndarray:
    """
    Return a rectangular (box) FIR kernel of length N.

    h[k] = 1/N  for k = 0 .. N-1

    Parameters
    ----------
    N : int  — window length

    Returns
    -------
    h : np.ndarray of shape (N,)
    """
    return np.ones(N) / N


def moving_average_conv(x: np.ndarray, N: int) -> np.ndarray:
    """
    Compute causal moving average of x using linear convolution.

    Implements:
        y[n] = (x * h)[n]  where  h = ma_kernel(N)

    Uses scipy.signal.convolve with mode='full', then trims to
    len(x) to preserve causality (no future samples used).

    Parameters
    ----------
    x : np.ndarray  — input signal (raw prices)
    N : int         — MA window length

    Returns
    -------
    y : np.ndarray of shape (len(x),)  — smoothed signal
    """
    h = ma_kernel(N)
    # full convolution: length = len(x) + N - 1
    y_full = convolve(x, h, mode='full')
    # keep first len(x) samples (causal output)
    y = y_full[:len(x)]

    # The first N-1 samples are "warm-up" — mark them NaN for honest plotting
    y_out = y.copy().astype(float)
    y_out[:N - 1] = np.nan
    return y_out


def moving_average_numpy_ref(x: np.ndarray, N: int) -> np.ndarray:
    """
    Reference implementation using np.convolve (for validation).

    Equivalent to moving_average_conv but uses NumPy directly.
    """
    h = ma_kernel(N)
    y = np.convolve(x, h, mode='full')[:len(x)]
    y = y.astype(float)
    y[:N - 1] = np.nan
    return y


def verify_implementations(x: np.ndarray, N: int = 5) -> None:
    """
    Verify that custom scipy implementation matches numpy reference.
    Prints a pass/fail message.
    """
    y_scipy = moving_average_conv(x, N)
    y_numpy = moving_average_numpy_ref(x, N)

    mask = ~np.isnan(y_scipy) & ~np.isnan(y_numpy)
    max_err = np.max(np.abs(y_scipy[mask] - y_numpy[mask]))

    print(f"  [Verification] SciPy vs NumPy max absolute error (N={N}): {max_err:.2e}")
    if max_err < 1e-10:
        print("  [PASS] Both implementations produce identical results.\n")
    else:
        print("  [WARN] Discrepancy detected — check implementation.\n")


# ──────────────────────────────────────────────────────────────────────────────
# 3. SIGNAL QUALITY METRICS
# ──────────────────────────────────────────────────────────────────────────────

def snr_db(original: np.ndarray, smoothed: np.ndarray) -> float:
    """
    Signal-to-Noise Ratio improvement in dB.

    Treats the smoothed signal as the 'true' signal and the difference
    (original − smoothed) as noise:

        SNR_improvement = 10 * log10(var(original) / var(noise))

    Parameters
    ----------
    original : np.ndarray
    smoothed : np.ndarray  — must be same length; NaN warm-up trimmed internally

    Returns
    -------
    snr : float  — SNR improvement (dB)
    """
    mask = ~np.isnan(smoothed)
    sig = original[mask]
    smth = smoothed[mask]
    noise = sig - smth

    if np.var(noise) == 0:
        return np.inf
    return 10 * np.log10(np.var(sig) / np.var(noise))


def lag_samples(N: int) -> float:
    """
    Theoretical group delay (lag) of a length-N rectangular MA filter.

    For a causal FIR MA of length N:
        group delay = (N - 1) / 2  samples

    Parameters
    ----------
    N : int  — window length

    Returns
    -------
    lag : float  — lag in samples (trading days)
    """
    return (N - 1) / 2


# ──────────────────────────────────────────────────────────────────────────────
# 4. FREQUENCY DOMAIN ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def compute_filter_response(N: int, worN: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the magnitude frequency response of the MA filter.

    Uses scipy.signal.freqz to evaluate H(e^{jw}) at `worN` frequencies
    in [0, pi] (normalised to Nyquist = 0.5 cycles/sample).

    Parameters
    ----------
    N    : int  — window length
    worN : int  — number of frequency points

    Returns
    -------
    freqs  : np.ndarray  — normalised frequencies [0, 0.5] cycles/sample
    mag_db : np.ndarray  — magnitude response in dB
    """
    h = ma_kernel(N)
    w, H = freqz(h, worN=worN, fs=1.0)  # fs=1 → freqs in [0, 0.5]
    mag_db = 20 * np.log10(np.abs(H) + 1e-12)
    return w, mag_db


# ──────────────────────────────────────────────────────────────────────────────
# 5. VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

WINDOWS = [5, 20, 50]
COLORS = ["#e34948", "#1baf7a", "#4a3aa7"]
STYLE_RAW = dict(color="#b4b2a9", lw=0.9, alpha=0.8, label="Raw price")


def plot_all(days, prices, window_results):
    """
    Produce a four-panel figure:
      A) Raw + smoothed prices
      B) Residuals (noise removed by each filter)
      C) Frequency response of each MA kernel
      D) Summary metrics table
    """
    fig = plt.figure(figsize=(14, 10), facecolor="#fafaf9")
    fig.suptitle(
        "Stock Data Smoothing via Moving Average Convolution\n"
        "SEEE2073 — Project #25",
        fontsize=14, fontweight="bold", y=0.98, color="#2c2c2a"
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    ax_price = fig.add_subplot(gs[0, :])  # spans both columns
    ax_resid = fig.add_subplot(gs[1, 0])
    ax_freq = fig.add_subplot(gs[1, 1])

    # ── Panel A: Price + smoothed overlays ──────────────────────────────────
    ax_price.plot(days, prices, **STYLE_RAW, zorder=1)
    for (N, y_ma), color in zip(window_results, COLORS):
        ax_price.plot(days, y_ma, color=color, lw=1.8,
                      label=f"SMA-{N}", zorder=2)

    ax_price.set_title("Moving Average Smoothing", fontsize=11, color="#2c2c2a")
    ax_price.set_xlabel("Trading Day", fontsize=9, color="#52514e")
    ax_price.set_ylabel("Price (USD)", fontsize=9, color="#52514e")
    ax_price.legend(fontsize=9, framealpha=0.7, loc="upper left")
    ax_price.tick_params(labelsize=8, colors="#52514e")
    ax_price.set_facecolor("#f7f6f3")
    ax_price.grid(True, color="#e1e0d9", lw=0.5, zorder=0)
    ax_price.spines[["top", "right"]].set_visible(False)

    # Annotate the news-shock
    ax_price.annotate(
        "News shock\n(simulated)",
        xy=(131, prices[131]),
        xytext=(155, prices[131] + 8),
        fontsize=7.5, color="#5f5e5a",
        arrowprops=dict(arrowstyle="->", color="#5f5e5a", lw=0.8),
    )

    # ── Panel B: Residuals ──────────────────────────────────────────────────
    for (N, y_ma), color in zip(window_results, COLORS):
        mask = ~np.isnan(y_ma)
        residual = np.full_like(prices, np.nan)
        residual[mask] = prices[mask] - y_ma[mask]
        ax_resid.plot(days, residual, color=color, lw=0.9,
                      alpha=0.85, label=f"SMA-{N}")

    ax_resid.axhline(0, color="#c3c2b7", lw=0.8, ls="--")
    ax_resid.set_title("Residuals (price − smoothed)", fontsize=10, color="#2c2c2a")
    ax_resid.set_xlabel("Trading Day", fontsize=9, color="#52514e")
    ax_resid.set_ylabel("Residual (USD)", fontsize=9, color="#52514e")
    ax_resid.legend(fontsize=8, framealpha=0.7)
    ax_resid.tick_params(labelsize=8, colors="#52514e")
    ax_resid.set_facecolor("#f7f6f3")
    ax_resid.grid(True, color="#e1e0d9", lw=0.5, zorder=0)
    ax_resid.spines[["top", "right"]].set_visible(False)

    # ── Panel C: Frequency response ─────────────────────────────────────────
    for N, color in zip(WINDOWS, COLORS):
        freqs, mag_db = compute_filter_response(N)
        ax_freq.plot(freqs, mag_db, color=color, lw=1.5, label=f"SMA-{N}")

    ax_freq.axhline(-3, color="#898781", lw=0.8, ls=":", label="−3 dB")
    ax_freq.set_xlim(0, 0.5)
    ax_freq.set_ylim(-60, 5)
    ax_freq.set_title("Frequency Response (Magnitude)", fontsize=10, color="#2c2c2a")
    ax_freq.set_xlabel("Normalised Frequency (cycles/sample)", fontsize=9, color="#52514e")
    ax_freq.set_ylabel("Magnitude (dB)", fontsize=9, color="#52514e")
    ax_freq.legend(fontsize=8, framealpha=0.7)
    ax_freq.tick_params(labelsize=8, colors="#52514e")
    ax_freq.set_facecolor("#f7f6f3")
    ax_freq.grid(True, color="#e1e0d9", lw=0.5, zorder=0)
    ax_freq.spines[["top", "right"]].set_visible(False)

    plt.savefig("stock_smoothing_results.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  [Output] Figure saved to: stock_smoothing_results.png")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# 6. OPTIONAL: REAL DATA via yfinance
# ──────────────────────────────────────────────────────────────────────────────

def load_real_data(ticker: str = "AAPL", period: str = "1y") -> tuple[np.ndarray, np.ndarray] | None:
    """
    Attempt to download real OHLCV data from Yahoo Finance.

    Requires: pip install yfinance

    Parameters
    ----------
    ticker : str   — Yahoo Finance ticker symbol (e.g. 'AAPL', 'MSFT')
    period : str   — look-back period ('6mo', '1y', '2y', etc.)

    Returns
    -------
    (days, prices) if successful, else None
    """
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError("Empty dataframe returned.")
        prices = df["Close"].values.flatten().astype(float)
        days = np.arange(len(prices))
        print(f"  [Real data] Downloaded {len(prices)} days of {ticker} close prices.")
        return days, prices
    except Exception as e:
        print(f"  [Real data] Could not fetch {ticker}: {e}")
        print("  [Fallback ] Using synthetic GBM data instead.\n")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_table(prices, window_results):
    """Print a formatted metrics table to stdout."""
    header = f"{'Window':>8}  {'SNR (dB)':>10}  {'Lag (days)':>12}  {'3-dB Cutoff':>14}"
    sep = "─" * len(header)
    print("\n  " + sep)
    print("  " + header)
    print("  " + sep)

    for N, y_ma in window_results:
        snr = snr_db(prices, y_ma)
        lag = lag_samples(N)
        # 3-dB cutoff: normalised frequency where |H(e^jw)| = -3 dB
        freqs, mag_db = compute_filter_response(N, worN=4096)
        idx_3db = np.where(mag_db <= -3.0)[0]
        cutoff = freqs[idx_3db[0]] if len(idx_3db) else 0.5
        print(f"  SMA-{N:>3}   {snr:>10.2f}  {lag:>12.1f}  {cutoff:>12.4f} c/s")

    print("  " + sep + "\n")
    print("  Notes:")
    print("    SNR    — 10·log₁₀(var(signal) / var(residual)); higher = more noise removed")
    print("    Lag    — group delay = (N−1)/2 days; longer window → more lag")
    print("    Cutoff — normalised frequency (cycles/sample) at −3 dB")


def main():
    print("=" * 62)
    print("  SEEE2073 | Project #25: Stock Data Smoothing")
    print("  Moving Average Convolution Analysis")
    print("=" * 62 + "\n")

    # ── Step 1: Load data ────────────────────────────────────────────────
    result = load_real_data("AAPL", "2y")
    if result is None:
        days, prices = generate_stock_data(n_days=365, seed=42)
        data_source = "Synthetic GBM (seed=42)"
    else:
        days, prices = result
        data_source = "Yahoo Finance — AAPL (2y)"

    print(f"  Data source : {data_source}")
    print(f"  Total days  : {len(prices)}")
    print(f"  Price range : ${prices.min():.2f} — ${prices.max():.2f}\n")

    # ── Step 2: Verify implementations ──────────────────────────────────
    print("  [Verification]")
    verify_implementations(prices, N=5)

    # ── Step 3: Apply moving averages ───────────────────────────────────
    window_results = []
    for N in WINDOWS:
        y_ma = moving_average_conv(prices, N)
        window_results.append((N, y_ma))
        valid = np.sum(~np.isnan(y_ma))
        print(f"  SMA-{N:>3}: convolution applied, {valid} valid output samples")

    print()

    # ── Step 4: Print summary metrics ───────────────────────────────────
    print_summary_table(prices, window_results)

    # ── Step 5: Plot results ─────────────────────────────────────────────
    print("  [Plotting] Generating result figures …")
    plot_all(days, prices, window_results)

    print("\n  Done. Check stock_smoothing_results.png for the figures.")
    print("=" * 62)


if __name__ == "__main__":
    main()
