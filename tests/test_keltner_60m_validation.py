"""
60 分 K 純因果 Keltner Channel 全週期量化驗證與壓力測試 (2020–2026)
==================================================================
以修正後之真實回測基準（Open[t+1] 進出場、0.002% 期交稅、真實日年化 Sharpe、
skip_settlement_day 結算日保護）執行：
1. 分年度市況拆解（涵蓋 2020 疫後、2021 牛市、2022 熊市、2023 盤整、2024–2026 行情）
   並輸出 reports/keltner_60m_yearly_breakdown.csv
2. 30 組參數高原網格檢驗（2020–2024 多空混合訓練期 vs 2025–2026 樣本外盲測）
   並輸出 reports/keltner_60m_grid_results.csv
3. 連續合約換月跳空基差調整敏感度檢驗 (Raw MXFR1 vs Settlement-Gap-Adjusted)
4. 滑價壓力測試（1/2/3 點滑價 + 期交稅）與 Buy & Hold / 舊版 5 分 K 橫向比較
5. 10,000 次 Bootstrap / MCPT、前 5/10 筆肥尾集中度、最長連虧次數與最大台幣回撤
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.download_kbar import build_back_adjusted_series, load_5min_data, load_60min_data
from core.intraday_backtester import IntradayBacktester
from core.strategies import keltner_pure, keltner_pure_long_only, swing_keltner_hybrid


def calc_tail_metrics(stats: dict, initial_capital: float = 500_000, n_simulations: int = 10_000):
    trades = np.array([t["pnl_cash"] for t in stats.get("trade_list", [])], dtype=float)
    n_trades = len(trades)
    if n_trades == 0:
        return {}

    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, n_trades, size=(n_simulations, n_trades))
    boot_returns = trades[boot_idx].sum(axis=1) / initial_capital * 100.0

    mcpt_mdds = np.empty(n_simulations, dtype=float)
    for i in range(n_simulations):
        shuffled = rng.permutation(trades)
        eq = np.empty(n_trades + 1, dtype=float)
        eq[0] = initial_capital
        eq[1:] = initial_capital + np.cumsum(shuffled)
        rmax = np.maximum.accumulate(eq)
        mcpt_mdds[i] = ((eq - rmax) / rmax * 100.0).min()

    sorted_desc = np.sort(trades)[::-1]
    total_net = float(trades.sum())
    top5_share = sorted_desc[:5].sum() / total_net * 100.0 if total_net != 0 else 0.0
    top10_share = sorted_desc[:10].sum() / total_net * 100.0 if total_net != 0 else 0.0

    max_streak = 0
    cur_streak = 0
    for p in trades:
        if p <= 0:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    return {
        "prob_positive": float(np.mean(boot_returns > 0) * 100.0),
        "boot_p5": float(np.percentile(boot_returns, 5.0)),
        "boot_p2_5": float(np.percentile(boot_returns, 2.5)),
        "boot_p50": float(np.percentile(boot_returns, 50.0)),
        "boot_p97_5": float(np.percentile(boot_returns, 97.5)),
        "mcpt_mean_mdd": float(np.mean(mcpt_mdds)),
        "mcpt_fragile_p": float(np.mean(mcpt_mdds < stats["max_drawdown_pct"])),
        "top5_share_pct": float(top5_share),
        "top10_share_pct": float(top10_share),
        "max_losing_streak": int(max_streak),
    }


def run_validation():
    df_60 = load_60min_data()
    df_5 = load_5min_data()
    if df_60.empty:
        print("❌ 無法載入 60 分 K 資料")
        return

    min_ts = df_60.index.min()
    max_ts = df_60.index.max()
    has_pre_2025 = min_ts < pd.Timestamp("2025-01-01")

    if has_pre_2025:
        is_label = f"{min_ts.strftime('%Y-%m-%d')} ~ 2024-12-31 (Multi-Regime IS)"
        oos_label = f"2025-01-01 ~ {max_ts.strftime('%Y-%m-%d')} (OOS)"
        df60_is = df_60[df_60.index <= "2024-12-31 23:59:59"].copy()
        df60_oos = df_60[df_60.index >= "2025-01-01"].copy()
        df5_is = df_5[df_5.index <= "2024-12-31 23:59:59"].copy()
        df5_oos = df_5[df_5.index >= "2025-01-01"].copy()
    else:
        is_label = "2025-01-01 ~ 2025-12-31 (IS)"
        oos_label = f"2026-01-01 ~ {max_ts.strftime('%Y-%m-%d')} (OOS)"
        df60_is = df_60[(df_60.index >= "2025-01-01") & (df_60.index <= "2025-12-31 23:59:59")].copy()
        df60_oos = df_60[df_60.index >= "2026-01-01"].copy()
        df5_is = df_5[(df_5.index >= "2025-01-01") & (df_5.index <= "2025-12-31 23:59:59")].copy()
        df5_oos = df_5[df_5.index >= "2026-01-01"].copy()

    df60_full = df_60.copy()
    df5_full = df_5.copy()

    bt = IntradayBacktester(
        initial_capital=500_000,
        commission=20,
        slippage=1,
        multiplier=50,
        tax_rate=0.00002,
        force_close_time=None,
        rollover_mode="skip_settlement_day",
    )

    reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    os.makedirs(reports_dir, exist_ok=True)

    print("=" * 112)
    print(f"📅 完整資料區間: {min_ts} ~ {max_ts} | 60m={len(df60_full):,} 根 | 5m={len(df5_full):,} 根")
    print(f"   - IS  切分: {is_label} ({len(df60_is):,} 根)")
    print(f"   - OOS 切分: {oos_label} ({len(df60_oos):,} 根)")
    print("=" * 112)

    # ── 1. 分年度市況拆解 ──────────────────────────────────────────────────────
    bh_fn = lambda d: pd.Series(1, index=d.index)
    years = sorted(df60_full.index.year.unique())
    yearly_rows = []
    period_slices = [(str(y), df60_full[df60_full.index.year == y].copy()) for y in years]
    period_slices.append(("FULL", df60_full))

    print("\n📆 分年度不同市況績效拆解（基準資金 500,000 TWD, Open[t+1] + 0.002% 期交稅 + 1pt 滑價）：")
    print("-" * 112)
    for p_label, sub in period_slices:
        if len(sub) < 30:
            continue
        p_info = f"{p_label} ({sub['Close'].iloc[0]:.0f}->{sub['Close'].iloc[-1]:.0f})"
        row_strs = []
        for s_label, fn, kw in [
            ("L/S", keltner_pure, {"ema_len": 20, "atr_mult": 2.0}),
            ("LongOnly", keltner_pure_long_only, {"ema_len": 20, "atr_mult": 2.0}),
            ("Buy&Hold", bh_fn, {}),
        ]:
            st = bt.run(sub, fn, **kw)
            yearly_rows.append({
                "period": p_label,
                "strategy": s_label,
                "start_close": round(float(sub["Close"].iloc[0]), 1),
                "end_close": round(float(sub["Close"].iloc[-1]), 1),
                "return_pct": round(st["total_return_pct"], 2),
                "daily_sharpe": round(st["sharpe_ratio"], 3),
                "max_drawdown_pct": round(st["max_drawdown_pct"], 2),
                "max_drawdown_twd": int(round(st["max_drawdown_twd"])),
                "profit_factor": round(st["profit_factor"], 2) if st["profit_factor"] != float("inf") else 999.0,
                "trades": st["total_trades"],
                "win_rate_pct": round(st["win_rate_pct"], 1),
                "avg_gross_pts": round(st["avg_gross_points_per_trade"], 1),
            })
            row_strs.append(
                f"{s_label}: {st['total_return_pct']:+6.1f}% (SR {st['sharpe_ratio']:+.2f}, MDD {st['max_drawdown_twd']:+,.0f})"
            )
        print(f"  {p_info:<20} | " + " | ".join(row_strs))

    yearly_df = pd.DataFrame(yearly_rows)
    yearly_path = os.path.join(reports_dir, "keltner_60m_yearly_breakdown.csv")
    yearly_df.to_csv(yearly_path, index=False, encoding="utf-8-sig")

    # ── 2. 30 組參數高原網格檢驗 ──────────────────────────────────────────────
    ema_lens = [10, 15, 20, 30, 40, 60]
    atr_mults = [1.5, 1.75, 2.0, 2.25, 2.5]

    grid_rows = []
    for mode_label, fn in [
        ("L/S", keltner_pure),
        ("Long-Only", keltner_pure_long_only),
    ]:
        for el in ema_lens:
            for mult in atr_mults:
                s_is = bt.run(df60_is, fn, ema_len=el, atr_mult=mult)
                s_oos = bt.run(df60_oos, fn, ema_len=el, atr_mult=mult)
                s_full = bt.run(df60_full, fn, ema_len=el, atr_mult=mult)
                grid_rows.append({
                    "mode": mode_label,
                    "ema_len": el,
                    "atr_mult": mult,
                    "IS_Ret": round(s_is["total_return_pct"], 2),
                    "IS_SR": round(s_is["sharpe_ratio"], 3),
                    "IS_MDD": round(s_is["max_drawdown_pct"], 2),
                    "IS_MDD_TWD": int(round(s_is["max_drawdown_twd"])),
                    "IS_Trades": s_is["total_trades"],
                    "OOS_Ret": round(s_oos["total_return_pct"], 2),
                    "OOS_SR": round(s_oos["sharpe_ratio"], 3),
                    "OOS_MDD": round(s_oos["max_drawdown_pct"], 2),
                    "OOS_MDD_TWD": int(round(s_oos["max_drawdown_twd"])),
                    "OOS_Trades": s_oos["total_trades"],
                    "FULL_Ret": round(s_full["total_return_pct"], 2),
                    "FULL_SR": round(s_full["sharpe_ratio"], 3),
                    "FULL_MDD": round(s_full["max_drawdown_pct"], 2),
                    "FULL_MDD_TWD": int(round(s_full["max_drawdown_twd"])),
                    "FULL_PF": round(s_full["profit_factor"], 2),
                    "FULL_Trades": s_full["total_trades"],
                    "FULL_AvgGrossPts": round(s_full["avg_gross_points_per_trade"], 1),
                })

    grid_df = pd.DataFrame(grid_rows)
    grid_path = os.path.join(reports_dir, "keltner_60m_grid_results.csv")
    grid_df.to_csv(grid_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 112)
    print(f"🔬 60 分 K 純因果 Keltner Channel 參數高原檢驗 (IS={is_label} vs OOS={oos_label})")
    print("=" * 112)
    for mode_label in ["L/S", "Long-Only"]:
        sub = grid_df[grid_df["mode"] == mode_label]
        is_pos = (sub["IS_Ret"] > 0).sum()
        oos_pos = (sub["OOS_Ret"] > 0).sum()
        both_pos = ((sub["IS_Ret"] > 0) & (sub["OOS_Ret"] > 0)).sum()
        print(
            f"▶ [{mode_label:<9}] N={len(sub)} | "
            f"IS>0: {is_pos}/{len(sub)} ({is_pos/len(sub)*100:.1f}%) | "
            f"OOS>0: {oos_pos}/{len(sub)} ({oos_pos/len(sub)*100:.1f}%) | "
            f"IS+OOS雙贏: {both_pos}/{len(sub)} ({both_pos/len(sub)*100:.1f}%)"
        )
        print(
            sub.sort_values("FULL_SR", ascending=False)
            .head(6)[["ema_len", "atr_mult", "IS_Ret", "IS_SR", "OOS_Ret", "OOS_SR", "FULL_Ret", "FULL_SR", "FULL_MDD_TWD", "FULL_Trades"]]
            .to_string(index=False)
        )
        print()

    # ── 3. 橫向基準比較 ───────────────────────────────────────────────────────
    print("=" * 112)
    print("📊 橫向基準比較（相同 Open[t+1] + 0.002% 期交稅 + skip_settlement_day 引擎）")
    print("=" * 112)
    benchmarks = [
        ("60m Keltner Pure (20,2.0) L/S", df60_is, df60_oos, df60_full, keltner_pure, {"ema_len": 20, "atr_mult": 2.0}),
        ("60m Keltner Pure (20,2.0) Long", df60_is, df60_oos, df60_full, keltner_pure_long_only, {"ema_len": 20, "atr_mult": 2.0}),
        ("Buy & Hold MXF (60m bars)", df60_is, df60_oos, df60_full, bh_fn, {}),
        ("Legacy 5m Swing+KC Hybrid", df5_is, df5_oos, df5_full, swing_keltner_hybrid, {}),
    ]
    for name, d_is, d_oos, d_full, fn, kw in benchmarks:
        r_is = bt.run(d_is, fn, **kw)
        r_oos = bt.run(d_oos, fn, **kw)
        r_full = bt.run(d_full, fn, **kw)
        print(
            f"{name:<32} | "
            f"IS: {r_is['total_return_pct']:+7.2f}% (SR {r_is['sharpe_ratio']:+.2f}) | "
            f"OOS: {r_oos['total_return_pct']:+7.2f}% (SR {r_oos['sharpe_ratio']:+.2f}) | "
            f"FULL: {r_full['total_return_pct']:+7.2f}% (SR {r_full['sharpe_ratio']:+.2f}, "
            f"MDD {r_full['max_drawdown_pct']:.2f}% / {r_full['max_drawdown_twd']:+,.0f} TWD, "
            f"PF {r_full['profit_factor']:.2f}, Trades {r_full['total_trades']}, "
            f"Gross/Trade {r_full['avg_gross_points_per_trade']:+.1f}pts)"
        )

    # ── 4. 換月跳空基差調整敏感度檢驗 ────────────────────────────────────────
    print("\n" + "=" * 112)
    print("🔄 連續合約 MXFR1 結算換月基差敏感度檢驗 (Raw vs Settlement-Gap-Adjusted)")
    print("=" * 112)
    adj_df60, roll_log = build_back_adjusted_series(df60_full)
    if not roll_log.empty:
        top_gaps = roll_log.reindex(roll_log["gap_pts"].abs().sort_values(ascending=False).index).head(10)
        print(f"偵測到 {len(roll_log)} 次結算換月轉折點，前 10 大跳空缺口 (Open_15:00 - Close_prev)：")
        for _, r in top_gaps.iterrows():
            print(f"  - {r['date']}: {r['prev_ts']} ({r['prev_close']:.0f}) -> {r['new_ts']} ({r['new_open']:.0f}) | gap = {r['gap_pts']:+.1f} pts")

    for lbl, fn in [("60m Pure KC (20,2.0) L/S", keltner_pure), ("60m Pure KC (20,2.0) Long", keltner_pure_long_only)]:
        st_raw = bt.run(df60_full, fn, ema_len=20, atr_mult=2.0)
        st_adj = bt.run(adj_df60, fn, ema_len=20, atr_mult=2.0)
        print(
            f"  {lbl:<28} | Raw: {st_raw['total_return_pct']:+7.2f}% (SR {st_raw['sharpe_ratio']:+.3f}, MDD {st_raw['max_drawdown_twd']:+,.0f}) | "
            f"Gap-Adj: {st_adj['total_return_pct']:+7.2f}% (SR {st_adj['sharpe_ratio']:+.3f}, MDD {st_adj['max_drawdown_twd']:+,.0f})"
        )

    # ── 5. 滑價壓力測試 ───────────────────────────────────────────────────────
    print("\n📉 滑價壓力測試 (Full 含 0.002% 期交稅 + 20元手續費)：")
    for slip in [1, 2, 3]:
        bt_s = IntradayBacktester(
            initial_capital=500_000,
            commission=20,
            slippage=slip,
            multiplier=50,
            tax_rate=0.00002,
            force_close_time=None,
            rollover_mode="skip_settlement_day",
        )
        for lbl, fn in [("60m Pure KC L/S", keltner_pure), ("60m Pure KC Long", keltner_pure_long_only)]:
            st = bt_s.run(df60_full, fn, ema_len=20, atr_mult=2.0)
            print(
                f"  Slip={slip}pt | {lbl:<18} | Ret: {st['total_return_pct']:+7.2f}% | "
                f"DailySR: {st['sharpe_ratio']:+6.3f} | MDD: {st['max_drawdown_pct']:6.2f}% ({st['max_drawdown_twd']:+,.0f} TWD)"
            )

    # ── 6. 10,000 次 Bootstrap / MCPT 與肥尾風險揭露 ──────────────────────────
    print("\n" + "=" * 112)
    print("🎲 10,000 次 Bootstrap / MCPT 與肥尾風險揭露 (Full 全期, Slip=1pt + 0.002% 期交稅)")
    print("=" * 112)
    for lbl, fn in [("60m Keltner Pure (20,2.0) L/S", keltner_pure), ("60m Keltner Pure (20,2.0) Long", keltner_pure_long_only)]:
        st = bt.run(df60_full, fn, ema_len=20, atr_mult=2.0)
        tm = calc_tail_metrics(st, initial_capital=bt.initial_capital, n_simulations=10_000)
        print(f"▶ {lbl}")
        print(
            f"   - 報酬: {st['total_return_pct']:+.2f}% | DailySR: {st['sharpe_ratio']:+.3f} | "
            f"MDD: {st['max_drawdown_pct']:.2f}% ({st['max_drawdown_twd']:+,.0f} TWD) | "
            f"交易: {st['total_trades']} 筆 (勝率 {st['win_rate_pct']:.1f}%, PF {st['profit_factor']:.2f})"
        )
        print(
            f"   - Bootstrap 10,000x: 獲利機率 {tm['prob_positive']:.2f}% | "
            f"95% CI [{tm['boot_p2_5']:+.2f}%, {tm['boot_p97_5']:+.2f}%] | "
            f"5% 下界 {tm['boot_p5']:+.2f}%"
        )
        print(
            f"   - MCPT 10,000x: 模擬平均 MDD {tm['mcpt_mean_mdd']:.2f}% | "
            f"fragile-tail p = {tm['mcpt_fragile_p']:.4f}"
        )
        print(
            f"   - 肥尾與連虧風險: 前 5 筆佔淨利 {tm['top5_share_pct']:.1f}% | "
            f"前 10 筆佔淨利 {tm['top10_share_pct']:.1f}% | 最長連虧 {tm['max_losing_streak']} 筆"
        )

    print(f"\n✅ 參數高原 CSV 已寫入: {grid_path}")
    print(f"✅ 分年度拆解 CSV 已寫入: {yearly_path}")


if __name__ == "__main__":
    run_validation()
