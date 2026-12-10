from __future__ import annotations

"""
用 Shioaji API 下載小台指期 (MXF) 歷史 1 分鐘 K 線，並聚合為 5 分鐘 K 線
=============================================================================
- 使用 MXFR1（近月連續合約）
- 逐日下載 1 分 K → 聚合成 5 分 K → 存 Parquet
- 自動跳過週末 & 已下載日期

Shioaji kbars API 限制：
  - 期貨資料起始：2020-03-22
  - 回傳 1 分鐘 K 線（OHLCV）
  - 日期範圍越大，回傳越慢
"""
import os
import sys
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

# 載入 .env（沿用 intraday-scanner 的 credentials）
env_paths = [
    os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"),
    r"D:\Antigravity\intraday-scanner\.env",
]
for p in env_paths:
    if os.path.exists(p):
        load_dotenv(p)
        break

try:
    import shioaji as sj
except ImportError:
    sj = None

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
KBAR_1M_DIR = os.path.join(DATA_DIR, "kbar_1m")
KBAR_5M_PATH = os.path.join(DATA_DIR, "mxf_5min.parquet")

os.makedirs(KBAR_1M_DIR, exist_ok=True)


def _login() -> sj.Shioaji:
    """登入 Shioaji（使用模擬帳號即可取歷史資料）"""
    if sj is None:
        raise ImportError("shioaji is required for downloading new kbar data")

    api_key = os.getenv("API_KEY", os.getenv("SHIOAJI_API_KEY", ""))
    secret_key = os.getenv("SECRET_KEY", os.getenv("SHIOAJI_SECRET_KEY", ""))

    if not api_key or not secret_key:
        print("❌ 找不到 API_KEY / SECRET_KEY，請確認 .env 設定")
        sys.exit(1)

    api = sj.Shioaji(simulation=True)
    api.login(
        api_key=api_key,
        secret_key=secret_key,
        contracts_timeout=10000,
    )
    print(f"✅ Shioaji 登入成功（模擬環境）")
    return api


def _get_trading_dates(start: str, end: str) -> list:
    """產生日期列表（排除週末）"""
    dates = pd.bdate_range(start=start, end=end)
    return [d.strftime("%Y-%m-%d") for d in dates]


def download_1m_kbars(api, start_date: str, end_date: str, chunk_days: int = 14):
    """
    分批下載 MXF 1 分鐘 K 線並按日存為 CSV（預設每次抓取 14 天，失敗自動退回單日重試）。
    """
    contract = api.Contracts.Futures.MXF.MXFR1
    print(f"📦 合約: {contract.code} ({contract.name})")

    dates = _get_trading_dates(start_date, end_date)
    missing_dates = [
        d for d in dates
        if not os.path.exists(os.path.join(KBAR_1M_DIR, f"{d}.csv"))
    ]
    skipped = len(dates) - len(missing_dates)
    if not missing_dates:
        print(f"📥 所有日期皆已存在快取，跳過 {skipped} 天")
        return

    # 依連續日曆跨度將缺漏日期切分為 <= chunk_days 天的批次
    chunks = []
    cur_chunk = [missing_dates[0]]
    cur_start_dt = pd.Timestamp(missing_dates[0])
    for d in missing_dates[1:]:
        d_dt = pd.Timestamp(d)
        if (d_dt - cur_start_dt).days < max(1, chunk_days):
            cur_chunk.append(d)
        else:
            chunks.append(cur_chunk)
            cur_chunk = [d]
            cur_start_dt = d_dt
    chunks.append(cur_chunk)

    print(
        f"⏳ 共有 {len(missing_dates)} 個交易日待下載（已跳過 {skipped} 天），"
        f"切分為 {len(chunks)} 批 (每批最多 {chunk_days} 日曆天)..."
    )

    downloaded_days = 0
    total_chunks = len(chunks)

    def _save_day_df(df_sub: pd.DataFrame, date_str: str) -> bool:
        csv_path = os.path.join(KBAR_1M_DIR, f"{date_str}.csv")
        if df_sub.empty or os.path.exists(csv_path):
            return False
        df_sub.to_csv(csv_path, index=False)
        return True

    for idx, chunk in enumerate(chunks):
        c_start = chunk[0]
        c_end = chunk[-1]
        try:
            kbars = api.kbars(
                contract=contract,
                start=c_start,
                end=c_end,
            )
            df = pd.DataFrame({**kbars})
            if not df.empty:
                df["ts"] = pd.to_datetime(df["ts"])
                df = df.rename(columns={"ts": "datetime"})
                df["_day"] = df["datetime"].dt.strftime("%Y-%m-%d")
                chunk_set = set(chunk)
                for d_str, grp in df.groupby("_day"):
                    if d_str in chunk_set:
                        if _save_day_df(grp.drop(columns=["_day"]), d_str):
                            downloaded_days += 1

            if (idx + 1) % 5 == 0 or idx == total_chunks - 1:
                print(
                    f"  [{idx+1}/{total_chunks}] 區間 {c_start} ~ {c_end} | "
                    f"累計新增: {downloaded_days} 天"
                )
            time.sleep(0.4)

        except Exception as e:
            print(f"  ⚠️ 批次 {c_start}~{c_end} 失敗 ({e})，改採單日重試...")
            time.sleep(1.5)
            for d_str in chunk:
                csv_path = os.path.join(KBAR_1M_DIR, f"{d_str}.csv")
                if os.path.exists(csv_path):
                    continue
                try:
                    kbars = api.kbars(contract=contract, start=d_str, end=d_str)
                    df = pd.DataFrame({**kbars})
                    if not df.empty:
                        df["ts"] = pd.to_datetime(df["ts"])
                        df = df.rename(columns={"ts": "datetime"})
                        if _save_day_df(df, d_str):
                            downloaded_days += 1
                    time.sleep(0.5)
                except Exception as e2:
                    print(f"    ⚠️ {d_str} 單日下載失敗: {e2}")
                    time.sleep(2)

    print(f"\n📥 下載完成！新增 {downloaded_days} 天，跳過 {skipped} 天")


def aggregate_to_5min() -> pd.DataFrame:
    """將所有 1 分 K CSV 聚合成 5 分鐘 K 線"""
    csv_files = sorted([
        f for f in os.listdir(KBAR_1M_DIR)
        if f.endswith(".csv")
    ])

    if not csv_files:
        print("❌ 沒有 1 分 K 資料，請先執行下載")
        return pd.DataFrame()

    print(f"🔄 聚合 {len(csv_files)} 天的 1 分 K → 5 分 K...")

    all_dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(os.path.join(KBAR_1M_DIR, f), parse_dates=["datetime"])
            all_dfs.append(df)
        except Exception as e:
            print(f"  ⚠️ 讀取 {f} 失敗: {e}")

    if not all_dfs:
        return pd.DataFrame()

    df_1m = pd.concat(all_dfs, ignore_index=True)
    df_1m = df_1m.sort_values("datetime").reset_index(drop=True)

    # 加入日期欄位（用於當沖分組）
    df_1m["date"] = df_1m["datetime"].dt.date

    # 以 5 分鐘為窗口聚合
    df_5m = df_1m.set_index("datetime").groupby("date").resample("5min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna().reset_index()

    # 清理
    df_5m = df_5m.drop(columns=["date"])
    df_5m = df_5m.rename(columns={"datetime": "Date"})
    df_5m = df_5m.set_index("Date")

    # 存 Parquet（若目前環境沒有 pyarrow/fastparquet，仍回傳 DataFrame 供驗證使用）
    try:
        df_5m.to_parquet(KBAR_5M_PATH)
        print(f"✅ 5 分 K 已存至 {KBAR_5M_PATH}")
    except ImportError:
        print("⚠️ Parquet engine unavailable; using rebuilt DataFrame without saving parquet.")
    print(f"   範圍: {df_5m.index[0]} ~ {df_5m.index[-1]} | 共 {len(df_5m)} 根 K 棒")

    return df_5m


def load_5min_data() -> pd.DataFrame:
    """讀取已聚合的 5 分鐘 K 線"""
    if os.path.exists(KBAR_5M_PATH):
        try:
            return pd.read_parquet(KBAR_5M_PATH)
        except ImportError:
            print("⚠️ Parquet engine unavailable; rebuilding 5-minute bars from CSV cache...")
            return aggregate_to_5min()
    else:
        print("⚠️ 5 分 K 資料不存在，嘗試聚合...")
        return aggregate_to_5min()


def resample_to_60min(df_5m: pd.DataFrame) -> pd.DataFrame:
    """將 5 分鐘 K 線聚合成 60 分鐘 K 線（保留日夜盤全時段）。"""
    if df_5m.empty:
        return pd.DataFrame()
    return (
        df_5m.resample("60min")
        .agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        })
        .dropna()
    )


def load_60min_data() -> pd.DataFrame:
    """從本地 5 分 K 快取聚合並讀取 60 分鐘 K 線。"""
    return resample_to_60min(load_5min_data())


def build_back_adjusted_series(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Panama 逆向換月價差調整工具：
    偵測每月第三個週三結算日 15:00 新合約開盤相對於前一筆收盤的跳空缺口 (gap = Open_new - Close_prev)，
    並將該結算時點以前的所有歷史 OHLC 價格同步平移，用來檢驗除權息換月基差對趨勢指標與報酬的敏感度。
    """
    if df.empty:
        return df.copy(), pd.DataFrame(columns=["date", "prev_ts", "new_ts", "prev_close", "new_open", "gap_pts"])

    adj = df.copy()
    dates = sorted(set(adj.index.date))
    rollover_records = []
    ohlc_cols = [c for c in ("Open", "High", "Low", "Close") if c in adj.columns]
    night_start = pd.Timestamp("15:00").time()

    for d in dates:
        dt = pd.Timestamp(d)
        if not (dt.weekday() == 2 and 15 <= dt.day <= 21):
            continue

        day_mask = adj.index.date == d
        day_idx = adj.index[day_mask]
        night_bars = day_idx[day_idx.time >= night_start]
        if len(night_bars) == 0:
            continue

        new_ts = night_bars[0]
        prior_mask = adj.index < new_ts
        if not prior_mask.any():
            continue

        prev_ts = adj.index[prior_mask][-1]
        prev_close = float(adj.loc[prev_ts, "Close"])
        new_open = float(adj.loc[new_ts, "Open"])
        gap_pts = new_open - prev_close

        if gap_pts != 0.0:
            adj.loc[prior_mask, ohlc_cols] = adj.loc[prior_mask, ohlc_cols] + gap_pts

        rollover_records.append({
            "date": str(d),
            "prev_ts": prev_ts,
            "new_ts": new_ts,
            "prev_close": prev_close,
            "new_open": new_open,
            "gap_pts": gap_pts,
        })

    roll_df = pd.DataFrame(rollover_records)
    return adj, roll_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="下載 MXF 歷史 1 分 K 並聚合為 5 分 K")
    parser.add_argument("--start", type=str, default="2026-01-02",
                        help="起始日期 (default: 2026-01-02)")
    parser.add_argument("--end", type=str, default=datetime.now().strftime("%Y-%m-%d"),
                        help="結束日期 (default: 今天)")
    parser.add_argument("--chunk-days", type=int, default=14,
                        help="每次 API 抓取的日曆天數跨度 (default: 14)")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="只做聚合，不下載")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_to_5min()
    else:
        api = _login()
        try:
            download_1m_kbars(api, args.start, args.end, chunk_days=args.chunk_days)
            aggregate_to_5min()
        finally:
            api.logout()
            print("🔌 已登出 Shioaji")
