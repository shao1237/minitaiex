"""
自動化交易系統 — 風控模組
============================
保護帳戶免受極端虧損，是整個系統最重要的安全機制。
"""
import json
import os
from datetime import datetime, date, time as dt_time
from typing import Dict, List
import config
from core import notifier


class RiskManager:
    """
    風控模組

    功能：
    1. 日盤與夜盤交易時段管控（支援跨午夜夜盤 15:00 ~ 次日 05:00）
    2. 每日虧損與連虧次數追蹤（預設對肥尾趨勢追蹤僅告警不自動停機，可透過旗標開啟熔斷）
    3. 部位上限控制（開倉受風控約束，但平倉訊號永遠不被攔截）

    觸發停機時透過 Telegram 通知。
    """

    def __init__(
        self,
        allow_night_session: bool = None,
        enable_consecutive_loss_halt: bool = None,
        enable_daily_loss_halt: bool = None,
    ):
        self.allow_night_session = (
            getattr(config, "ALLOW_NIGHT_SESSION", True)
            if allow_night_session is None
            else allow_night_session
        )
        self.enable_consecutive_loss_halt = (
            getattr(config, "ENABLE_CONSECUTIVE_LOSS_HALT", False)
            if enable_consecutive_loss_halt is None
            else enable_consecutive_loss_halt
        )
        self.enable_daily_loss_halt = (
            getattr(config, "ENABLE_DAILY_LOSS_HALT", False)
            if enable_daily_loss_halt is None
            else enable_daily_loss_halt
        )

        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_wins = 0
        self.consecutive_losses = 0
        self.is_halted = False
        self.halt_reason = ""
        self._today = date.today()

        # 載入今日狀態（如果程式重啟）
        self._state_path = os.path.join(config.LOG_DIR, "risk_state.json")
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self._load_state()

    # ═══════════════════════════════════════════════════════════
    # 核心檢查
    # ═══════════════════════════════════════════════════════════

    def is_market_open(self, now: datetime = None) -> tuple:
        """
        判斷給定時刻是否為台指期交易時段：
        - allow_night_session=True（預設）：
          * 週一至週五 日盤 08:45 ~ 13:45
          * 週一至週五 夜盤前半 15:00 ~ 23:59
          * 週二至週六 跨午夜夜盤 00:00 ~ 05:00
        - allow_night_session=False：沿用 config 的日盤起訖設定
        """
        now = now or datetime.now()
        t = now.time()

        if self.allow_night_session:
            wd = now.weekday()  # 0=Mon .. 6=Sun
            in_day = wd in (0, 1, 2, 3, 4) and (dt_time(8, 45) <= t <= dt_time(13, 45))
            in_night_eve = wd in (0, 1, 2, 3, 4) and (t >= dt_time(15, 0))
            in_night_late = wd in (1, 2, 3, 4, 5) and (t <= dt_time(5, 0))
            if in_day or in_night_eve or in_night_late:
                return True, "OK"
            return False, f"非台指期交易時段 ({now.strftime('%a %H:%M')})"

        market_open = now.replace(
            hour=config.TRADING_START_HOUR,
            minute=config.TRADING_START_MINUTE,
            second=0,
            microsecond=0,
        )
        market_close = now.replace(
            hour=config.TRADING_END_HOUR,
            minute=config.TRADING_END_MINUTE,
            second=0,
            microsecond=0,
        )
        if not (market_open <= now <= market_close):
            return False, f"非交易時段 ({now.strftime('%H:%M')})"
        return True, "OK"

    def can_open_new_position(self, now: datetime = None) -> tuple:
        """
        檢查是否允許開立新倉（不影響既有部位的平倉動作）。

        Returns
        -------
        tuple : (allowed: bool, reason: str)
        """
        if now is None and date.today() != self._today:
            self._reset_daily()

        market_open, market_reason = self.is_market_open(now)
        if not market_open:
            return False, market_reason

        if self.is_halted:
            return False, f"交易已暫停: {self.halt_reason}"

        max_daily_loss = getattr(config, "MAX_DAILY_LOSS", 50_000)
        if self.enable_daily_loss_halt and self.daily_pnl <= -max_daily_loss:
            self._halt(f"當日虧損已達上限 ({self.daily_pnl:,.0f} TWD)")
            return False, self.halt_reason

        max_consec = getattr(config, "MAX_CONSECUTIVE_LOSSES", 5)
        if self.enable_consecutive_loss_halt and self.consecutive_losses >= max_consec:
            self._halt(
                f"連續虧損 {self.consecutive_losses} 次，"
                f"已達上限 {max_consec} 次"
            )
            return False, self.halt_reason

        return True, "OK"

    def can_trade(self, now: datetime = None) -> tuple:
        """
        向後相容介面：等同 can_open_new_position。
        """
        return self.can_open_new_position(now)

    def check_position_limit(self, current_contracts: int) -> tuple:
        """
        檢查部位是否超過上限。

        Returns
        -------
        tuple : (allowed: bool, reason: str)
        """
        if current_contracts >= config.MAX_CONTRACTS:
            return False, f"持倉已達上限 ({current_contracts}/{config.MAX_CONTRACTS})"
        return True, "OK"

    # ═══════════════════════════════════════════════════════════
    # 交易結果回報
    # ═══════════════════════════════════════════════════════════

    def record_trade(self, pnl: float):
        """
        回報一筆交易的損益，更新風控狀態。

        Parameters
        ----------
        pnl : float  該筆交易的淨損益 (TWD)
        """
        self.daily_pnl += pnl
        self.daily_trades += 1

        if pnl > 0:
            self.daily_wins += 1
            self.consecutive_losses = 0
        elif pnl < 0:
            self.consecutive_losses += 1

        self._save_state()

        # 檢查是否觸發風控（預設僅告警不自動停機，避免誤殺趨勢追蹤策略）
        max_daily_loss = getattr(config, "MAX_DAILY_LOSS", 50_000)
        if self.daily_pnl <= -max_daily_loss:
            if self.enable_daily_loss_halt:
                self._halt(f"當日虧損已達上限 ({self.daily_pnl:,.0f} TWD)")
            else:
                print(f"[RiskManager] ⚠️ 當日虧損提醒 ({self.daily_pnl:,.0f} TWD)，未啟用自動停機")

        max_consec = getattr(config, "MAX_CONSECUTIVE_LOSSES", 5)
        if self.consecutive_losses >= max_consec:
            if self.enable_consecutive_loss_halt:
                self._halt(f"連續虧損 {self.consecutive_losses} 次")
            else:
                print(
                    f"[RiskManager] ⚠️ 連續虧損 {self.consecutive_losses} 次"
                    "（趨勢追蹤策略正常現象，未停機）"
                )

    def get_daily_summary(self) -> Dict:
        """取得今日交易摘要。"""
        return {
            "date": self._today.isoformat(),
            "daily_pnl": self.daily_pnl,
            "daily_trades": self.daily_trades,
            "daily_wins": self.daily_wins,
            "consecutive_losses": self.consecutive_losses,
            "is_halted": self.is_halted,
            "halt_reason": self.halt_reason,
        }

    # ═══════════════════════════════════════════════════════════
    # 內部方法
    # ═══════════════════════════════════════════════════════════

    def _halt(self, reason: str):
        """暫停交易並發送通知。"""
        self.is_halted = True
        self.halt_reason = reason
        self._save_state()
        notifier.notify_risk_alert("交易暫停", reason)
        print(f"[RiskManager] 🚨 {reason}")

    def _reset_daily(self):
        """每日重置。"""
        self._today = date.today()
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_wins = 0
        self.is_halted = False
        self.halt_reason = ""
        # 注意：consecutive_losses 不重置，跨日延續
        self._save_state()
        print(f"[RiskManager] 📅 每日重置完成 ({self._today})")

    def _save_state(self):
        """儲存狀態到磁碟（程式重啟後可恢復）。"""
        state = {
            "date": self._today.isoformat(),
            "daily_pnl": self.daily_pnl,
            "daily_trades": self.daily_trades,
            "daily_wins": self.daily_wins,
            "consecutive_losses": self.consecutive_losses,
            "is_halted": self.is_halted,
            "halt_reason": self.halt_reason,
        }
        try:
            with open(self._state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[RiskManager] 狀態儲存失敗: {e}")

    def _load_state(self):
        """從磁碟載入狀態。"""
        if not os.path.exists(self._state_path):
            return

        try:
            with open(self._state_path, "r", encoding="utf-8") as f:
                state = json.load(f)

            saved_date = date.fromisoformat(state.get("date", "2000-01-01"))
            if saved_date == date.today():
                # 同一天 → 恢復狀態
                self.daily_pnl = state.get("daily_pnl", 0)
                self.daily_trades = state.get("daily_trades", 0)
                self.daily_wins = state.get("daily_wins", 0)
                self.consecutive_losses = state.get("consecutive_losses", 0)
                self.is_halted = state.get("is_halted", False)
                self.halt_reason = state.get("halt_reason", "")
                print(f"[RiskManager] 已恢復今日狀態 (PnL: {self.daily_pnl:,.0f})")
            else:
                # 不同天 → 重置（但保留 consecutive_losses）
                self.consecutive_losses = state.get("consecutive_losses", 0)
                print(f"[RiskManager] 新的一天，連續虧損次數延續: {self.consecutive_losses}")

        except Exception as e:
            print(f"[RiskManager] 狀態載入失敗: {e}")
