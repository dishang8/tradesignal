"""
TradeSignal Pro — FastAPI Backend
Fetches OHLCV data from Yahoo Finance (yfinance) and computes:
  MACD, Signal, RSI(14), EMA(20), Volume Ratio
Returns structured BUY / WATCH / NO signals.

Run:  uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="TradeSignal Pro API", version="1.0.0")

# ── CORS: allow your frontend domain (update in production) ──────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Replace with your domain e.g. ["https://yoursite.com"]
    allow_methods=["GET"],
    allow_headers=["*"],
)

STOCKS = {
    "JUPITERWAG": {"symbol": "JUPITERWAG.NS", "name": "Jupiter Wagons Ltd"},
    "IOC":        {"symbol": "IOC.NS",         "name": "Indian Oil Corporation"},
    "NATCOPHARM": {"symbol": "NATCOPHARM.NS",  "name": "Natco Pharma Ltd"},
    "PENNARINT":  {"symbol": "PENNARINT.NS",   "name": "Pennar Industries Ltd"},
    "NHPC":       {"symbol": "NHPC.NS",        "name": "NHPC Ltd"},
}

# ── Indicator Functions ───────────────────────────────────────────────

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def calc_macd(closes: pd.Series):
    ema12   = ema(closes, 12)
    ema26   = ema(closes, 26)
    macd    = ema12 - ema26
    signal  = ema(macd, 9)
    hist    = macd - signal
    return macd, signal, hist

def calc_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def get_signal(row: dict) -> str:
    conditions = [
        row["macd_crossover"],
        row["macd_positive"],
        row["rsi_ok"],
        row["price_above_ema20"],
        row["volume_breakout"],
    ]
    passed = sum(conditions)
    if passed == 5:
        return "BUY"
    elif passed >= 3:
        return "WATCH"
    return "NO"

# ── Core Analysis ─────────────────────────────────────────────────────

def analyze(symbol: str, period: str = "6mo", interval: str = "1d") -> dict:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)

    if df is None or len(df) < 40:
        raise ValueError(f"Not enough data for {symbol}")

    df = df.dropna(subset=["Close", "Volume"])
    closes  = df["Close"]
    volumes = df["Volume"]

    # ── Compute indicators ──
    macd_line, signal_line, histogram = calc_macd(closes)
    rsi_series  = calc_rsi(closes)
    ema20_series = ema(closes, 20)
    avg_vol     = volumes.rolling(20).mean()

    # ── Latest values ──
    latest = df.index[-1]
    close     = float(closes.iloc[-1])
    prev_close= float(closes.iloc[-2])
    open_p    = float(df["Open"].iloc[-1])
    high      = float(df["High"].iloc[-1])
    low       = float(df["Low"].iloc[-1])
    volume    = float(volumes.iloc[-1])
    avg_v     = float(avg_vol.iloc[-1])

    macd_val  = float(macd_line.iloc[-1])
    macd_prev = float(macd_line.iloc[-2])
    sig_val   = float(signal_line.iloc[-1])
    sig_prev  = float(signal_line.iloc[-2])
    hist_val  = float(histogram.iloc[-1])
    rsi_val   = float(rsi_series.iloc[-1])
    ema20_val = float(ema20_series.iloc[-1])

    # ── Signal conditions ──
    macd_crossover   = (macd_prev < sig_prev) and (macd_val > sig_val)
    macd_positive    = macd_val > 0
    rsi_ok           = 50 <= rsi_val <= 70
    price_above_ema  = close > ema20_val
    vol_ratio        = volume / avg_v if avg_v > 0 else 0
    volume_breakout  = vol_ratio > 1.5

    row = {
        "macd_crossover":    macd_crossover,
        "macd_positive":     macd_positive,
        "rsi_ok":            rsi_ok,
        "price_above_ema20": price_above_ema,
        "volume_breakout":   volume_breakout,
    }
    signal = get_signal(row)
    conditions_met = sum(row.values())

    # ── Trade levels (ATR-based) ──
    atr = high - low
    entry   = close
    sl      = round(close - atr * 1.5, 2)
    target1 = round(close + atr * 2.0, 2)
    target2 = round(close + atr * 3.0, 2)
    rr = round((target1 - entry) / (entry - sl), 2) if entry != sl else 0

    # ── HTF trend (price vs 10-bar SMA) ──
    sma10 = float(closes.rolling(10).mean().iloc[-1])
    htf_bullish = close > sma10

    # ── Sparkline data (last 40 bars) ──
    price_history = [round(v, 2) for v in closes.tail(40).tolist()]
    macd_history  = [round(v, 4) for v in macd_line.tail(40).tolist()]
    sig_history   = [round(v, 4) for v in signal_line.tail(40).tolist()]
    hist_history  = [round(v, 4) for v in histogram.tail(40).tolist()]

    pct_change = round((close - prev_close) / prev_close * 100, 2)

    return {
        "symbol":    symbol,
        "timestamp": datetime.utcnow().isoformat(),
        "price": {
            "close":      round(close, 2),
            "open":       round(open_p, 2),
            "high":       round(high, 2),
            "low":        round(low, 2),
            "pct_change": pct_change,
        },
        "indicators": {
            "macd":       round(macd_val, 4),
            "macd_signal":round(sig_val, 4),
            "macd_hist":  round(hist_val, 4),
            "rsi":        round(rsi_val, 2),
            "ema20":      round(ema20_val, 2),
            "volume":     int(volume),
            "avg_volume": int(avg_v),
            "vol_ratio":  round(vol_ratio, 2),
        },
        "conditions": {
            "macd_crossover":    macd_crossover,
            "macd_positive":     macd_positive,
            "rsi_ok":            rsi_ok,
            "price_above_ema20": price_above_ema,
            "volume_breakout":   volume_breakout,
        },
        "signal":          signal,
        "conditions_met":  conditions_met,
        "trade": {
            "entry":   round(entry, 2),
            "sl":      sl,
            "target1": target1,
            "target2": target2,
            "rr":      rr,
        },
        "htf_bullish": htf_bullish,
        "history": {
            "price":  price_history,
            "macd":   macd_history,
            "signal": sig_history,
            "hist":   hist_history,
        },
    }

# ── API Routes ────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "TradeSignal Pro API", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

@app.get("/stocks")
def list_stocks():
    return {"stocks": STOCKS}

@app.get("/signal/{ticker}")
def get_signal_for(ticker: str, interval: str = "1d"):
    ticker = ticker.upper()
    if ticker not in STOCKS:
        raise HTTPException(404, f"Unknown ticker: {ticker}. Valid: {list(STOCKS.keys())}")
    stock = STOCKS[ticker]
    period = "6mo" if interval == "1d" else "1y"
    try:
        data = analyze(stock["symbol"], period=period, interval=interval)
        data["name"] = stock["name"]
        data["short"] = ticker
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(f"Error analyzing {ticker}: {e}")
        raise HTTPException(500, str(e))

@app.get("/signals")
def get_all_signals(interval: str = "1d"):
    """Fetch signals for ALL 5 stocks in one call."""
    results = []
    errors  = []
    period  = "6mo" if interval == "1d" else "1y"

    for ticker, stock in STOCKS.items():
        try:
            data = analyze(stock["symbol"], period=period, interval=interval)
            data["name"]  = stock["name"]
            data["short"] = ticker
            results.append(data)
        except Exception as e:
            logger.error(f"Error {ticker}: {e}")
            errors.append({"ticker": ticker, "error": str(e)})

    # Sort: BUY → WATCH → NO
    order = {"BUY": 0, "WATCH": 1, "NO": 2}
    results.sort(key=lambda x: order.get(x["signal"], 2))

    buy_count   = sum(1 for r in results if r["signal"] == "BUY")
    watch_count = sum(1 for r in results if r["signal"] == "WATCH")
    no_count    = sum(1 for r in results if r["signal"] == "NO")

    return {
        "timestamp":   datetime.utcnow().isoformat(),
        "interval":    interval,
        "summary":     {"buy": buy_count, "watch": watch_count, "no": no_count, "total": len(STOCKS)},
        "results":     results,
        "errors":      errors,
    }
