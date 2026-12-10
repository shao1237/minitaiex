"""
當沖回測引擎 (Intraday / Day-Trading Backtester)
===================================================
專為 5 分鐘 K 線 + 當沖模式設計：
  - 每日收盤前強制平倉（不留倉過夜）
  - 計算每筆交易（不是每根 K 棒）的勝率
  - 統計當沖專用指標：平均持倉時間、每日交易次數、Profit Factor
"""
import pandas as pd
import numpy as np
from typing import Dict, Callable
import traceback


class IntradayBacktester:
    """
    當沖回測器

    Parameters
    ----------
    initial_capital : float  初始資金 (TWD)
    commission : float  單邊手續費 (TWD/口)
    slippage : float  單邊滑價 (點數)
    multiplier : float  契約乘數 (小台=50)
    force_close_time : str  強制平倉時間 (HH:MM)
    """

    def __init__(self, initial_capital=500_000, commission=20, slippage=1,
                 multiplier=50, force_close_time=None, rollover_mode="settlement_close",
                 tax_rate: float = 0.00002):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.multiplier = multiplier
        self.force_close_time = pd.Timestamp(force_close_time).time() if force_close_time else None
        self.rollover_mode = rollover_mode  # "settlement_close" (13:25~15:00) or "skip_settlement_day" (05:00~15:00)
        self.tax_rate = tax_rate

    def run(self, df: pd.DataFrame, strategy_func: Callable, **kwargs) -> Dict:
        """
        執行 5 分 K 回測（支援含夜盤連續持倉與結算日換倉保護）

        Parameters
        ----------
        df : pd.DataFrame  5 分鐘 K 線（index=datetime，含 Open/High/Low/Close/Volume）
        strategy_func : Callable  策略函數

        Returns
        -------
        dict : 回測結果
        """
        # 1. 計算策略信號
        try:
            signals = strategy_func(df, **kwargs)
        except Exception as e:
            print(f"策略執行錯誤: {e}")
            traceback.print_exc()
            return {}

        # 2. 訊號延遲一根 K 棒（信號出現 → 下一根開盤執行）
        raw_position = signals.shift(1).fillna(0).astype(int)

        # 3. 處理跨日與結算日換倉
        position = raw_position.copy()
        dates = df.index.date
        unique_dates = sorted(set(dates))

        for d in unique_dates:
            day_mask = dates == d
            day_idx = df.index[day_mask]
            if len(day_idx) == 0:
                continue

            # 若有設定每日強制平倉時間（純日盤當沖模式）
            if self.force_close_time is not None:
                close_bars = day_idx[day_idx.time >= self.force_close_time]
                if len(close_bars) > 0:
                    close_from = close_bars[0]
                    position.loc[close_from:day_idx[-1]] = 0
                continue

            dt = pd.Timestamp(d)
            # 判斷是否為台指期月結算日 (每個月第三個星期三)
            if dt.weekday() == 2 and 15 <= dt.day <= 21:
                if self.rollover_mode == "skip_settlement_day":
                    # 結算日日盤完全不交易 (05:00 夜盤收盤後即空手，直到 15:00 新合約夜盤開盤)
                    close_time = pd.Timestamp("05:00").time()
                else:
                    # 結算日 13:25 強制平倉避開換倉跳動，直到 15:00 新合約夜盤開盤
                    close_time = pd.Timestamp("13:25").time()

                close_bars = day_idx[day_idx.time >= close_time]
                if len(close_bars) > 0:
                    close_from = close_bars[0]
                    night_bars = day_idx[day_idx.time >= pd.Timestamp("15:00").time()]
                    if len(night_bars) > 0:
                        clear_end = night_bars[0] - pd.Timedelta(minutes=1)
                    else:
                        clear_end = day_idx[-1]

                    position.loc[close_from:clear_end] = 0

        # 4. 逐 bar 計算損益（嚴格對齊實盤：t 收線產生訊號 → t+1 開盤價 Open[t+1] 成交）
        prev_pos = position.shift(1).fillna(0)
        gap_points = (df["Open"] - df["Close"].shift(1)).fillna(0)
        intra_points = (df["Close"] - df["Open"]).fillna(0)
        bar_pnl_points = prev_pos * gap_points + position * intra_points

        # 5. 交易成本（每次換倉：手續費 + 滑價 + 期交稅）
        trades_indicator = position.diff().abs().fillna(position.abs())
        tax_per_side = df["Open"] * self.multiplier * self.tax_rate
        cost_per_side = self.commission + self.slippage * self.multiplier + tax_per_side
        total_costs = trades_indicator * cost_per_side

        # 6. 淨損益
        gross_bar_pnl = (bar_pnl_points * self.multiplier).fillna(0)
        bar_pnl = (gross_bar_pnl - total_costs).fillna(0)

        # 7. 權益曲線
        equity_curve = self.initial_capital + bar_pnl.cumsum()

        # 8. 逐筆交易統計
        trade_list = self._extract_trades(df, position)

        # 9. 統計指標
        stats = self._calc_stats(equity_curve, bar_pnl, trade_list, df, gross_bar_pnl, total_costs)
        stats["equity_curve"] = equity_curve

        return stats

    def _extract_trades(self, df, position) -> list:
        """從持倉變化中提取每筆交易（進場 Open → 出場 Open）"""
        trades = []
        if len(df) == 0:
            return trades

        in_trade = False
        entry_bar = None
        entry_price = 0.0
        direction = 0

        if position.iloc[0] != 0:
            in_trade = True
            entry_bar = df.index[0]
            entry_price = float(df["Open"].iloc[0])
            direction = int(position.iloc[0])

        for i in range(1, len(df)):
            prev_pos = int(position.iloc[i - 1])
            curr_pos = int(position.iloc[i])

            # 開倉
            if prev_pos == 0 and curr_pos != 0:
                in_trade = True
                entry_bar = df.index[i]
                entry_price = float(df["Open"].iloc[i])
                direction = curr_pos

            # 平倉或反手
            elif in_trade and curr_pos != direction:
                exit_price = float(df["Open"].iloc[i])
                pnl_points = (exit_price - entry_price) * direction
                tax_cash = (entry_price + exit_price) * self.multiplier * self.tax_rate
                pnl_cash = (
                    pnl_points * self.multiplier
                    - self.commission * 2
                    - self.slippage * self.multiplier * 2
                    - tax_cash
                )

                duration = (df.index[i] - entry_bar).total_seconds() / 60

                trades.append({
                    "entry_time": entry_bar,
                    "exit_time": df.index[i],
                    "direction": "LONG" if direction == 1 else "SHORT",
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_points": pnl_points,
                    "pnl_cash": pnl_cash,
                    "duration_min": duration,
                })

                # 如果是反手，立即以同一根 Open 開新倉
                if curr_pos != 0:
                    entry_bar = df.index[i]
                    entry_price = float(df["Open"].iloc[i])
                    direction = curr_pos
                else:
                    in_trade = False
                    direction = 0

        return trades

    def _calc_stats(self, equity_curve, bar_pnl, trade_list, df,
                    gross_bar_pnl=None, total_costs_series=None) -> Dict:
        """計算統計指標（以真實日報酬率年化 Sharpe）"""
        total_return = (equity_curve.iloc[-1] - self.initial_capital) / self.initial_capital

        # 交易統計
        n_trades = len(trade_list)
        if n_trades > 0:
            pnl_list = [t["pnl_cash"] for t in trade_list]
            wins = [p for p in pnl_list if p > 0]
            losses = [p for p in pnl_list if p <= 0]

            win_rate = len(wins) / n_trades * 100
            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float("inf")
            avg_duration = np.mean([t["duration_min"] for t in trade_list])

            # 每日交易次數
            trading_days = len(set(df.index.date))
            trades_per_day = n_trades / trading_days if trading_days > 0 else 0
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
            avg_duration = 0
            trades_per_day = 0

        # Max Drawdown (% & TWD)
        rolling_max = equity_curve.cummax()
        drawdown_twd = equity_curve - rolling_max
        drawdown = drawdown_twd / rolling_max
        max_drawdown = drawdown.min()
        max_drawdown_twd = float(drawdown_twd.min())

        # 真實日年化 Sharpe (以每日淨損益 / 初始資金 * sqrt(252))
        daily_pnl = bar_pnl.groupby(bar_pnl.index.date).sum() / self.initial_capital
        sharpe = (
            float((daily_pnl.mean() / daily_pnl.std()) * np.sqrt(252))
            if len(daily_pnl) > 1 and daily_pnl.std() != 0
            else 0.0
        )

        gross_pnl = float(gross_bar_pnl.sum()) if gross_bar_pnl is not None else float(bar_pnl.sum())
        total_costs_val = float(total_costs_series.sum()) if total_costs_series is not None else 0.0
        avg_gross_points_per_trade = float(gross_pnl / self.multiplier / n_trades) if n_trades > 0 else 0.0

        return {
            "total_return_pct": total_return * 100,
            "total_trades": n_trades,
            "win_rate_pct": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "avg_duration_min": avg_duration,
            "trades_per_day": trades_per_day,
            "max_drawdown_pct": max_drawdown * 100,
            "max_drawdown_twd": max_drawdown_twd,
            "sharpe_ratio": sharpe,
            "final_equity": equity_curve.iloc[-1],
            "gross_pnl": gross_pnl,
            "total_costs": total_costs_val,
            "avg_gross_points_per_trade": avg_gross_points_per_trade,
            "trade_list": trade_list,
        }
