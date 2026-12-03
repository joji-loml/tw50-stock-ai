#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
台灣 0050 代表性權值股 每日自動化分析系統（後端）

- 資料來源：yfinance（台股代號加 .TW），過去 1 年日 K
- 短線波段動能（5~10 日）：RSI(14)、MACD 柱狀體、20MA 乖離率、5 日量能放大倍數
    -> RandomForest 預測未來 5 個交易日上漲機率；資料不足時退回多因子動能評分（0~100）
- 中長線健康體質（1~3 個月）：收盤 vs 季線(60MA)/年線(200MA)、多頭排列、60 日年化波動率 -> 0~100
- 輸出：data/predictions.json

單一股票失敗不會中斷整體流程；失敗清單會記錄在 JSON 的 failed_symbols。
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# 設定
# --------------------------------------------------------------------------- #
TZ_TAIPEI = timezone(timedelta(hours=8))

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "data" / "predictions.json"

MARKET_SYMBOL = "0050.TW"
MARKET_NAME = "元大台灣50"

# 0050 前段班代表性權值股（可自行增減，成分股會定期調整）
STOCKS: dict[str, str] = {
    "2330.TW": "台積電",
    "2317.TW": "鴻海",
    "2454.TW": "聯發科",
    "2308.TW": "台達電",
    "2382.TW": "廣達",
    "2881.TW": "富邦金",
    "2882.TW": "國泰金",
    "2891.TW": "中信金",
    "2412.TW": "中華電",
    "2303.TW": "聯電",
    "2886.TW": "兆豐金",
    "3711.TW": "日月光投控",
    "2884.TW": "玉山金",
    "2357.TW": "華碩",
    "2345.TW": "智邦",
    "3231.TW": "緯創",
    "2892.TW": "第一金",
    "2885.TW": "元大金",
    "1216.TW": "統一",
    "2002.TW": "中鋼",
}

HISTORY_PERIOD = "1y"
FETCH_RETRIES = 3
REQUEST_SLEEP_SEC = 0.6          # each request spacing, avoid rate limiting
MIN_ROWS_REQUIRED = 60           # 少於此天數直接視為失敗
MIN_TRAIN_SAMPLES = 120          # 少於此樣本數 -> 退回動能評分
FORWARD_DAYS = 5                 # 預測未來 5 個交易日
CHART_DAYS = 30                  # 前端走勢圖資料天數

FEATURE_COLS = [
    "rsi",
    "hist_norm",
    "hist_chg_norm",
    "bias20",
    "vol_ratio5",
    "ret1",
    "ret5",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("predict")


# --------------------------------------------------------------------------- #
# 資料抓取
# --------------------------------------------------------------------------- #
def fetch_history(symbol: str) -> pd.DataFrame:
    """抓取 1 年日 K，含重試機制；失敗時丟出 RuntimeError。"""
    last_err: Exception | None = None
    for attempt in range(1, FETCH_RETRIES + 1):
        try:
            df = yf.Ticker(symbol).history(
                period=HISTORY_PERIOD,
                interval="1d",
                auto_adjust=True,
                actions=False,
            )
            if df is not None and not df.empty:
                cols = ["Open", "High", "Low", "Close", "Volume"]
                missing = [c for c in cols if c not in df.columns]
                if missing:
                    raise ValueError(f"缺少欄位: {missing}")
                df = df[cols].copy()
                df = df.dropna(subset=["Close"])
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df["Volume"] = df["Volume"].fillna(0)
                if len(df) >= MIN_ROWS_REQUIRED:
                    return df
                last_err = ValueError(f"資料筆數不足: {len(df)}")
            else:
                last_err = ValueError("回傳空資料")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        log.warning("%s 第 %d/%d 次抓取失敗: %s", symbol, attempt, FETCH_RETRIES, last_err)
        time.sleep(2 * attempt)
    raise RuntimeError(f"{symbol} 抓取失敗: {last_err}")


# --------------------------------------------------------------------------- #
# 技術指標
# --------------------------------------------------------------------------- #
def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI。"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # avg_loss == 0 且 avg_gain > 0 -> RSI = 100
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    return rsi


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """建立短線特徵。"""
    close = df["Close"]
    volume = df["Volume"]

    feat = pd.DataFrame(index=df.index)
    feat["close"] = close

    feat["rsi"] = calc_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    feat["hist"] = hist
    feat["hist_norm"] = hist / close * 100                 # 標準化，跨價位可比
    feat["hist_chg_norm"] = hist.diff() / close * 100      # 柱狀體動能變化

    ma20 = close.rolling(20).mean()
    feat["ma20"] = ma20
    feat["bias20"] = (close / ma20 - 1) * 100

    vol_ma5 = volume.rolling(5).mean()
    vol_ma20 = volume.rolling(20).mean()
    feat["vol_ratio5"] = (vol_ma5 / vol_ma20.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    feat["ret1"] = close.pct_change(1) * 100
    feat["ret5"] = close.pct_change(5) * 100
    return feat


# --------------------------------------------------------------------------- #
# 短線：多因子動能評分（fallback）
# --------------------------------------------------------------------------- #
def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def momentum_score(row: pd.Series) -> float:
    """多因子動能評分 0~100。"""
    rsi = float(row["rsi"])
    hist = float(row["hist"])
    hist_chg = float(row["hist_chg_norm"])
    bias = float(row["bias20"])
    vol_ratio = float(row["vol_ratio5"]) if pd.notna(row["vol_ratio5"]) else 1.0
    ret5 = float(row["ret5"]) if pd.notna(row["ret5"]) else 0.0

    # RSI：30~70 線性對應 0~100，過熱(>75)反向扣分
    rsi_s = _clip01((rsi - 30) / 40) * 100
    if rsi > 75:
        rsi_s = max(0.0, 100 - (rsi - 75) * 6)

    # MACD 柱狀體：正且擴張最強、負且收斂次之
    if hist > 0 and hist_chg >= 0:
        macd_s = 100.0
    elif hist > 0:
        macd_s = 65.0
    elif hist_chg >= 0:
        macd_s = 40.0
    else:
        macd_s = 10.0

    # 20MA 乖離：-8%~+8% 線性，過度乖離(>8%)扣分
    bias_s = _clip01((bias + 8) / 16) * 100
    if bias > 8:
        bias_s = max(0.0, 100 - (bias - 8) * 8)

    # 量能：價漲放量偏多、價跌放量偏空
    sign = 1.0 if ret5 >= 0 else -1.0
    vol_s = 50 + sign * (min(max(vol_ratio - 1, -0.5), 1.0) * 50)
    vol_s = min(100.0, max(0.0, vol_s))

    score = 0.30 * rsi_s + 0.30 * macd_s + 0.20 * bias_s + 0.20 * vol_s
    return round(float(score), 1)


def short_signal_label(prob_pct: float) -> str:
    if prob_pct >= 65:
        return "強勢看多"
    if prob_pct >= 55:
        return "偏多觀察"
    if prob_pct >= 45:
        return "中性"
    return "偏空"


# --------------------------------------------------------------------------- #
# 短線：RandomForest 預測
# --------------------------------------------------------------------------- #
def rf_predict_up_prob(feat: pd.DataFrame) -> tuple[float | None, float | None, int]:
    """
    回傳 (上漲機率 0~1, 時序驗證準確率 0~1, 訓練樣本數)。
    資料不足或單一類別時回傳 (None, None, n)。
    """
    data = feat.copy()
    data["future_close"] = data["close"].shift(-FORWARD_DAYS)
    data["label"] = (data["future_close"] > data["close"]).astype(float)
    data.loc[data["future_close"].isna(), "label"] = np.nan

    train = data.dropna(subset=FEATURE_COLS + ["label"])
    n = len(train)
    if n < MIN_TRAIN_SAMPLES or train["label"].nunique() < 2:
        return None, None, n

    latest = data[FEATURE_COLS].iloc[[-1]]
    if latest.isna().any(axis=None):
        return None, None, n

    X = train[FEATURE_COLS].values
    y = train["label"].astype(int).values

    def make_model() -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )

    # 時序驗證（前 80% 訓練、後 20% 驗證，中間留 FORWARD_DAYS 天避免標籤洩漏）
    accuracy: float | None = None
    split = int(n * 0.8)
    if split - FORWARD_DAYS > 30 and n - split >= 10:
        try:
            m = make_model()
            m.fit(X[: split - FORWARD_DAYS], y[: split - FORWARD_DAYS])
            accuracy = float((m.predict(X[split:]) == y[split:]).mean())
        except Exception as exc:  # noqa: BLE001
            log.debug("驗證失敗: %s", exc)

    model = make_model()
    model.fit(X, y)
    proba = model.predict_proba(latest.values)[0]
    classes = list(model.classes_)
    if 1 not in classes:
        return None, accuracy, n
    return float(proba[classes.index(1)]), accuracy, n


# --------------------------------------------------------------------------- #
# 中長線：健康體質評分
# --------------------------------------------------------------------------- #
def long_term_health(df: pd.DataFrame) -> dict[str, Any]:
    close = df["Close"]
    n = len(close)
    last = float(close.iloc[-1])

    ma60 = close.rolling(60).mean()
    ma200 = close.rolling(200).mean() if n >= 200 else pd.Series(np.nan, index=close.index)

    ma60_v = float(ma60.iloc[-1]) if pd.notna(ma60.iloc[-1]) else None
    ma200_v = float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else None

    ret = close.pct_change().dropna()
    vol60 = float(ret.tail(60).std() * math.sqrt(252)) if len(ret) >= 20 else None

    earned = 0.0
    maximum = 0.0

    # 1) 收盤 vs 季線 (20)
    if ma60_v is not None:
        maximum += 20
        if last > ma60_v:
            earned += 20
        elif last > ma60_v * 0.97:
            earned += 8

    # 2) 收盤 vs 年線 (20)
    if ma200_v is not None:
        maximum += 20
        if last > ma200_v:
            earned += 20
        elif last > ma200_v * 0.97:
            earned += 8

    # 3) 多頭排列 收盤 > 季線 > 年線 (25)
    bullish = False
    if ma60_v is not None and ma200_v is not None:
        maximum += 25
        bullish = last > ma60_v > ma200_v
        if bullish:
            earned += 25
        elif ma60_v > ma200_v:
            earned += 12

    # 4) 季線斜率（與 10 日前比較）(10)
    ma60_up = None
    if ma60_v is not None and n >= 71 and pd.notna(ma60.iloc[-11]):
        maximum += 10
        ma60_up = ma60_v > float(ma60.iloc[-11])
        if ma60_up:
            earned += 10

    # 5) 近 60 日年化波動率 (25)：15% 以下滿分、60% 以上 0 分
    if vol60 is not None:
        maximum += 25
        earned += 25 * _clip01((0.60 - vol60) / (0.60 - 0.15))

    score = round(earned / maximum * 100, 1) if maximum > 0 else None

    if score is None:
        label = "資料不足"
    elif score >= 75:
        label = "體質強健"
    elif score >= 55:
        label = "體質穩健"
    elif score >= 35:
        label = "轉弱觀察"
    else:
        label = "體質偏弱"

    return {
        "score": score,
        "label": label,
        "ma60": round(ma60_v, 2) if ma60_v is not None else None,
        "ma200": round(ma200_v, 2) if ma200_v is not None else None,
        "above_ma60": (last > ma60_v) if ma60_v is not None else None,
        "above_ma200": (last > ma200_v) if ma200_v is not None else None,
        "bullish_alignment": bullish if (ma60_v is not None and ma200_v is not None) else None,
        "ma60_rising": ma60_up,
        "volatility_60d_pct": round(vol60 * 100, 2) if vol60 is not None else None,
        "ma200_available": ma200_v is not None,
    }


# --------------------------------------------------------------------------- #
# 單一標的完整分析
# --------------------------------------------------------------------------- #
def analyze_symbol(symbol: str, name: str) -> dict[str, Any]:
    df = fetch_history(symbol)
    feat = build_features(df)

    last_row = feat.iloc[-1]
    if last_row[["rsi", "hist", "hist_chg_norm", "bias20"]].isna().any():
        raise ValueError("最新一筆技術指標含 NaN，資料不足")

    close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    change_pct = (close / prev_close - 1) * 100 if prev_close else 0.0

    # 短線
    mom = momentum_score(last_row)
    prob, acc, n_train = None, None, 0
    try:
        prob, acc, n_train = rf_predict_up_prob(feat)
    except Exception as exc:  # noqa: BLE001
        log.warning("%s RandomForest 失敗，退回動能評分: %s", symbol, exc)

    if prob is not None:
        prob_pct = round(prob * 100, 1)
        method = "random_forest"
    else:
        prob_pct = mom
        method = "momentum_score_fallback"

    # 長線
    long_info = long_term_health(df)

    # 走勢圖資料（近 30 個交易日）
    tail = feat.tail(CHART_DAYS)
    chart = {
        "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
        "close": [round(float(v), 2) for v in tail["close"]],
        "ma20": [round(float(v), 2) if pd.notna(v) else None for v in tail["ma20"]],
    }

    return {
        "code": symbol,
        "name": name,
        "last_trade_date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(close, 2),
        "change_pct": round(change_pct, 2),
        "short_term": {
            "up_prob_pct": prob_pct,
            "signal": short_signal_label(prob_pct),
            "momentum_score": mom,
            "method": method,
            "model_accuracy_pct": round(acc * 100, 1) if acc is not None else None,
            "train_samples": n_train,
            "rsi14": round(float(last_row["rsi"]), 1),
            "macd_hist": round(float(last_row["hist"]), 3),
            "bias20_pct": round(float(last_row["bias20"]), 2),
            "vol_ratio5": round(float(last_row["vol_ratio5"]), 2)
            if pd.notna(last_row["vol_ratio5"])
            else None,
        },
        "long_term": long_info,
        "chart": chart,
        # 扁平欄位，方便前端直接取用
        "short_up_prob": prob_pct,
        "short_signal": short_signal_label(prob_pct),
        "long_score": long_info["score"],
        "long_label": long_info["label"],
    }


# --------------------------------------------------------------------------- #
# 大盤摘要
# --------------------------------------------------------------------------- #
def build_market_summary(m: dict[str, Any]) -> dict[str, Any]:
    st = m["short_term"]
    lt = m["long_term"]

    parts_short = [
        f"{MARKET_SYMBOL} 收 {m['close']}（{m['change_pct']:+.2f}%）",
        f"未來 5 日上漲機率約 {st['up_prob_pct']}%，訊號為「{st['signal']}」",
        f"RSI {st['rsi14']}、20MA 乖離 {st['bias20_pct']:+.2f}%",
    ]

    parts_long = [f"健康度 {lt['score']} 分（{lt['label']}）"]
    if lt["above_ma60"] is not None:
        parts_long.append("站上季線" if lt["above_ma60"] else "跌破季線")
    if lt["above_ma200"] is not None:
        parts_long.append("站上年線" if lt["above_ma200"] else "跌破年線")
    if lt["bullish_alignment"]:
        parts_long.append("呈多頭排列")
    if lt["volatility_60d_pct"] is not None:
        parts_long.append(f"近 60 日年化波動率 {lt['volatility_60d_pct']}%")

    return {
        "symbol": MARKET_SYMBOL,
        "name": MARKET_NAME,
        "close": m["close"],
        "change_pct": m["change_pct"],
        "last_trade_date": m["last_trade_date"],
        "short_term": {
            "up_prob_pct": st["up_prob_pct"],
            "signal": st["signal"],
            "summary": "，".join(parts_short) + "。",
        },
        "long_term": {
            "score": lt["score"],
            "label": lt["label"],
            "summary": "，".join(parts_long) + "。",
        },
    }


# --------------------------------------------------------------------------- #
# 輸出
# --------------------------------------------------------------------------- #
def to_native(obj: Any) -> Any:
    """遞迴轉為可 JSON 序列化的原生型別，NaN/Inf -> None。"""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_native(payload), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# 主程式
# --------------------------------------------------------------------------- #
def main() -> int:
    now_tw = datetime.now(TZ_TAIPEI)
    log.info("開始分析，共 %d 檔個股 + 大盤 %s", len(STOCKS), MARKET_SYMBOL)

    # 大盤
    market_result: dict[str, Any] | None = None
    market_summary: dict[str, Any]
    try:
        market_result = analyze_symbol(MARKET_SYMBOL, MARKET_NAME)
        market_summary = build_market_summary(market_result)
        log.info("大盤 OK：%s", market_summary["short_term"]["summary"])
    except Exception as exc:  # noqa: BLE001
        log.error("大盤分析失敗: %s", exc)
        market_summary = {"symbol": MARKET_SYMBOL, "name": MARKET_NAME, "error": str(exc)}

    # 個股
    results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for symbol, name in STOCKS.items():
        time.sleep(REQUEST_SLEEP_SEC)
        try:
            res = analyze_symbol(symbol, name)
            results.append(res)
            log.info(
                "%s %s OK | 收 %.2f (%+.2f%%) | 短線 %.1f%% %s | 長線 %s",
                symbol, name, res["close"], res["change_pct"],
                res["short_up_prob"], res["short_signal"], res["long_score"],
            )
        except Exception as exc:  # noqa: BLE001
            log.error("%s %s 分析失敗，已略過: %s", symbol, name, exc)
            failed.append({"code": symbol, "name": name, "error": str(exc)})

    # 全部失敗 -> 不覆蓋舊檔，回傳非 0 讓 CI 顯示失敗
    if not results and market_result is None:
        log.critical("所有標的皆失敗，保留既有 predictions.json 不覆蓋。")
        return 1

    # 依短線上漲機率由高到低排序（前端可自行重排）
    results.sort(key=lambda r: (r["short_up_prob"] is None, -(r["short_up_prob"] or 0)))

    payload = {
        "last_updated": now_tw.strftime("%Y-%m-%d %H:%M:%S") + " (UTC+8)",
        "last_updated_iso": now_tw.isoformat(),
        "market_summary": market_summary,
        "stocks": results,
        "failed_symbols": failed,
        "disclaimer": "本資料僅供程式研究與學習，非投資建議，投資請自行評估風險。",
    }

    write_json_atomic(OUTPUT_PATH, payload)
    log.info("完成：成功 %d 檔、失敗 %d 檔 -> %s", len(results), len(failed), OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
