"""
台指期自動化交易系統 — 60 分 K 純因果 Keltner 主控程式（日夜盤連續 + 結算日保護）
==================================================================================
系統入口：預設執行經第一性原理重構與真實 Open[t+1] + 期交稅回測驗證之
「📈 Keltner Pure (60m L/S)」策略（可透過 --long-only 切換純多頭版本，
或透過 --timeframe 5min 指定舊版 5 分 K 策略）。

核心特性：
  1. 即時聚合 Shioaji 60 分鐘 K 線（涵蓋日盤 08:45~13:45 與夜盤 15:00~05:00）
  2. 倉位跨日盤與夜盤保留，且以持久化部位作為狀態機初始態，避免有限視窗重置
  3. 每月第三個週三「結算日日盤完全不交易 (05:00~15:00 強制空手)」避開換月價差跳空
  4. 風控僅限制新開倉，永遠允許平倉訊號執行，不放生既有部位

使用方式：
    # Paper Trading（模擬盤，預設 60m L/S）
    python auto_trader.py

    # 純多頭模式
    python auto_trader.py --long-only

    # 實盤交易（需要 Shioaji API 憑證）
    python auto_trader.py --live

    # 單次唯讀信號檢查（不觸發下單、寫檔或 Telegram 推播）
    python auto_trader.py --once --sim --dry-run
"""
import os
import sys
import time
import json
import signal
import argparse
import tempfile
import threading
import traceback
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import config
from core import notifier
from core.broker_api import BrokerAPI
from core.risk_manager import RiskManager
from core.strategy_engine import StrategyEngine


DEFAULT_STRATEGY = "📈 Keltner Pure (60m L/S)"
LONG_ONLY_STRATEGY = "📈 Keltner Pure (60m Long-Only)"


class AutoTrader:
    """
    台指期自動化交易主控程式（支援日夜盤連續持倉、狀態種子化與平倉優先風控）
    """

    def __init__(
        self,
        paper_trading: bool = True,
        strategy_name: str = None,
        timeframe: str = "60min",
        dry_run: bool = False,
    ):
        self.paper_trading = paper_trading
        self.timeframe = timeframe
        self.dry_run = dry_run
        self.running = False
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self.state_path = os.path.join(config.LOG_DIR, "position_state.json")
        self.balance_path = os.path.join(config.LOG_DIR, "balance.json")
        self._balance_lock = threading.Lock()
        self._cached_balance = 0.0
        if not self.dry_run:
            self._init_balance_file()
        else:
            self._cached_balance = self._safe_get_balance()

        resolved_strategy = strategy_name or DEFAULT_STRATEGY
        tf_label = "60 分 K" if timeframe == "60min" else "5 分 K"

        print("=" * 72)
        print(f"🚀 台指期 {tf_label} 自動化交易系統 (日夜盤連續 + 結算日不交易保護)")
        mode_str = "🧪 Paper Trading (模擬盤)" if paper_trading else "🔥 Live Trading (實盤交易)"
        if dry_run:
            mode_str += " [DRY RUN]"
        print(f"   模式: {mode_str}")
        print(f"   策略: {resolved_strategy}")
        print(f"   結算規則: 每月第三個週三 05:00~15:00 日盤完全不交易 ({config.ROLLOVER_MODE})")
        print("=" * 72)

        self.broker = BrokerAPI(paper_trading=paper_trading)
        self.risk_mgr = RiskManager()
        self.engine = StrategyEngine(strategy_name=resolved_strategy)

        self.current_position = 0  # 0=空手, 1=多, -1=空
        self.entry_price = 0.0
        self._last_bar_ts = None

        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    # ═══════════════════════════════════════════════════════════
    # 啟動 / 關閉
    # ═══════════════════════════════════════════════════════════

    def start(self, run_once: bool = False):
        if not self.broker.connect():
            print("❌ 無法連接券商 API，系統終止。")
            return

        self._restore_position()

        mode = "Paper Trading" if self.paper_trading else "實盤交易"
        tf_label = "60分K (含夜盤)" if self.timeframe == "60min" else "5分K (含夜盤)"
        if not self.dry_run:
            cum_pnl = self._safe_get_balance()
            notifier.notify_system(
                "系統啟動",
                f"策略: {self.engine.strategy_name}\n週期: {tf_label}\n模式: {mode}\n累積損益: {cum_pnl:+,.0f} TWD",
            )

        if run_once:
            self._check_and_trade(bypass_market_hours=True)
            self._print_status()
            self.broker.disconnect()
            return

        self.running = True
        print(f"\n🔄 開始持續監控（每 {config.SIGNAL_CHECK_INTERVAL} 秒檢查最新已完成 {tf_label}）")
        print("   按 Ctrl+C 退出\n")

        while self.running:
            try:
                self._check_and_trade()
                self._print_status()
                time.sleep(config.SIGNAL_CHECK_INTERVAL)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"\n❌ 異常: {e}")
                traceback.print_exc()
                if not self.dry_run:
                    notifier.notify_system("系統異常", str(e))
                time.sleep(30)

        self._shutdown()

    def _shutdown(self):
        print("\n🛑 正在關閉系統...")
        if not self.dry_run:
            notifier.notify_system("系統關閉", "交易系統已停止運行。")
        self.broker.disconnect()
        self.running = False

    def _handle_shutdown(self, signum, frame):
        self.running = False

    # ═══════════════════════════════════════════════════════════
    # 核心交易邏輯
    # ═══════════════════════════════════════════════════════════

    def _check_and_trade(self, bypass_market_hours: bool = False):
        if not bypass_market_hours:
            market_open, market_reason = self.risk_mgr.is_market_open()
            if not market_open:
                print(f"   ⏸️ {market_reason}")
                return

        if not self.paper_trading:
            self._reconcile_with_broker(context="訊號檢查前")

        warmup_bars = getattr(config, "WARMUP_BARS", 120)
        if self.timeframe == "60min":
            df = self.broker.get_60min_kbars(bars=max(warmup_bars, 120))
        else:
            df = self.broker.get_5min_kbars(bars=max(warmup_bars, 300))

        if df.empty:
            print(f"   ⚠️ 無法取得 {self.timeframe} 行情數據")
            return

        latest_bar_ts = df.index[-1]

        # 設定引擎的上一次信號（與目前持倉同步，作為狀態機初始態）
        self.engine.set_last_signal(self.current_position)

        # 計算信號（內含結算日 05:00~15:00 自動強制空手邏輯）
        result = self.engine.compute_signal(df)
        action = result["action_needed"]
        price = result["price"]

        # 若最新完成的 K 棒時間戳未變且無需動作，僅略過重複觸發
        if self._last_bar_ts == latest_bar_ts and action == "HOLD":
            return

        self._last_bar_ts = latest_bar_ts

        print(
            f"   📊 [{result['date']}] 信號: {result['signal']:+d} | 動作: {action} | "
            f"價格: {price:.0f} | {result['reason']}"
        )

        if action == "HOLD":
            return

        self._execute_action(action, result)

    def _execute_action(self, action: str, signal_result: dict):
        price = signal_result["price"]
        if self.dry_run:
            print(f"   🧪 [DRY RUN] 跳過實際下單與狀態寫入（動作: {action} @ {price:.0f}）")
            return

        # ── 平倉永遠優先執行，不被任何風控停機攔截 ──
        if action in ("CLOSE", "REVERSE_LONG", "REVERSE_SHORT"):
            if self.current_position != 0:
                closed_ok, pnl = self._close_position(price)
                if closed_ok:
                    self.risk_mgr.record_trade(pnl)
                else:
                    print("   ⛔ 平倉未完成，中止後續反手開倉，等待下次對帳")
                    return

        # ── 開倉需通過風控審查與無殘留部位防呆 ──
        if action in ("OPEN_LONG", "REVERSE_LONG", "OPEN_SHORT", "REVERSE_SHORT"):
            if self.current_position != 0:
                print("   ⛔ 尚有既有持倉，拒絕重複開倉")
                return

            allowed, risk_reason = self.risk_mgr.can_open_new_position()
            if not allowed:
                print(f"   ⛔ 風控攔截開倉（已允許平倉）: {risk_reason}")
                return

            if action in ("OPEN_LONG", "REVERSE_LONG"):
                self._open_position(1, price, signal_result["reason"])
            else:
                self._open_position(-1, price, signal_result["reason"])

    def _open_position(self, direction: int, price: float, reason: str) -> bool:
        allowed, msg = self.risk_mgr.check_position_limit(abs(self.current_position))
        if not allowed:
            print(f"   ⛔ {msg}")
            return False

        dir_text = "LONG" if direction == 1 else "SHORT"
        result = self.broker.place_order(direction, config.MAX_CONTRACTS, price, octype="Auto")

        if result["success"]:
            fill_price = float(result.get("price") or price)
            self.current_position = direction
            self.entry_price = fill_price
            self.broker.update_paper_position(direction, fill_price)
            self._save_position()

            notifier.notify_trade(
                "OPEN",
                dir_text,
                fill_price,
                reason,
                strategy_name=self.engine.strategy_name,
                paper_trading=self.paper_trading,
            )
            print(f"   ✅ 開倉成功: {dir_text} @ {fill_price:.0f}")
            if not self.paper_trading:
                self._reconcile_with_broker(context="開倉後對帳")
            return True
        else:
            print(f"   ❌ 開倉失敗: {result['msg']}")
            notifier.notify_system("下單失敗", result["msg"])
            if not self.paper_trading:
                self._reconcile_with_broker(context="開倉異常對帳")
            return False

    def _close_position(self, price: float) -> tuple:
        if self.current_position == 0:
            return True, 0.0

        dir_text = "LONG" if self.current_position == 1 else "SHORT"
        close_direction = -self.current_position
        result = self.broker.place_order(close_direction, config.MAX_CONTRACTS, price, octype="Auto")

        if result["success"]:
            exit_price = float(result.get("price") or price)
            pnl_points = (exit_price - self.entry_price) * self.current_position
            tax_rate = getattr(config, "FUTURES_TAX_RATE", 0.00002)
            tax_cash = (
                (self.entry_price + exit_price)
                * config.CONTRACT_MULTIPLIER
                * config.MAX_CONTRACTS
                * tax_rate
            )
            pnl_cash = (
                pnl_points * config.CONTRACT_MULTIPLIER * config.MAX_CONTRACTS
                - config.COMMISSION_PER_SIDE * 2 * config.MAX_CONTRACTS
                - tax_cash
            )

            updated_balance = self._update_balance(pnl_cash)
            cum_str = f" | 累積: {updated_balance:+,.0f} TWD" if updated_balance is not None else ""
            pnl_emoji = "💰" if pnl_cash > 0 else "💸"
            print(f"   {pnl_emoji} 平倉: {dir_text} @ {exit_price:.0f} | 損益: {pnl_cash:+,.0f} TWD{cum_str}")

            notifier.notify_trade(
                "CLOSE",
                dir_text,
                exit_price,
                f"損益: {pnl_cash:+,.0f} TWD (點數: {pnl_points:+.0f})",
                strategy_name=self.engine.strategy_name,
                paper_trading=self.paper_trading,
                cumulative_pnl=updated_balance,
            )

            self.current_position = 0
            self.entry_price = 0.0
            self.broker.update_paper_position(0, 0.0)
            self._save_position()
            if not self.paper_trading:
                self._reconcile_with_broker(context="平倉後對帳")

            return True, pnl_cash
        else:
            print(f"   ❌ 平倉失敗: {result['msg']}")
            notifier.notify_system("平倉失敗", result["msg"])
            if not self.paper_trading:
                self._reconcile_with_broker(context="平倉異常對帳")
            return False, 0.0

    # ═══════════════════════════════════════════════════════════
    # 狀態持久化、對帳與恢復
    # ═══════════════════════════════════════════════════════════

    def _reconcile_with_broker(self, context: str = "") -> dict:
        """實盤雙向對帳：以券商實際持倉為準修正本地狀態，避免重複開倉或漏平倉。"""
        pos = self.broker.get_position()
        if self.paper_trading:
            return pos

        broker_dir = int(pos.get("direction", 0) or 0)
        broker_entry = float(pos.get("entry_price", 0.0) or 0.0)
        prefix = f"[{context}] " if context else ""

        if broker_dir != self.current_position:
            msg = (
                f"{prefix}偵測部位不一致：本地={self.current_position} (@{self.entry_price:.0f}) "
                f"vs 券商={broker_dir} (@{broker_entry:.0f})，已強制同步為券商部位。"
            )
            print(f"   ⚠️ {msg}")
            self.current_position = broker_dir
            self.entry_price = broker_entry
            if not self.dry_run:
                self._save_position()
                notifier.notify_system("部位對帳修正", msg)
        elif self.current_position != 0 and broker_entry > 0 and abs(broker_entry - self.entry_price) > 1e-6:
            self.entry_price = broker_entry
            if not self.dry_run:
                self._save_position()

        return pos

    @staticmethod
    def _atomic_write_json(path: str, data: dict):
        """以暫存檔 + fsync + replace 原子寫入 JSON，避免中斷損毀檔案。"""
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _init_balance_file(self):
        """初始化 logs/balance.json；若已有檔案則驗證格式，損毀時保留原檔不歸零。"""
        with self._balance_lock:
            try:
                if not os.path.exists(self.balance_path):
                    self._atomic_write_json(
                        self.balance_path,
                        {"equity": 0.0, "total_trades": 0, "last_update": ""},
                    )
                    self._cached_balance = 0.0
                else:
                    with open(self.balance_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self._cached_balance = float(data.get("equity", 0.0))
            except Exception as e:
                print(f"[AutoTrader] ⚠️ 檢查/初始化餘額檔失敗 ({self.balance_path})，保留原檔不歸零: {e}")

    def _get_balance(self) -> float:
        """讀取累積損益（檔案不存在時回傳 0.0；格式損毀時拋出例外以保護歷史餘額）。"""
        if not os.path.exists(self.balance_path):
            return 0.0
        with open(self.balance_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data.get("equity", 0.0))

    def _safe_get_balance(self) -> float:
        """安全讀取累積損益，若讀取失敗則回傳快取值。"""
        try:
            with self._balance_lock:
                self._cached_balance = self._get_balance()
            return self._cached_balance
        except Exception:
            return self._cached_balance

    def _update_balance(self, pnl: float) -> Optional[float]:
        """平倉後累加已實現損益並原子寫入 logs/balance.json。"""
        if self.dry_run:
            return None
        with self._balance_lock:
            try:
                if os.path.exists(self.balance_path):
                    with open(self.balance_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                else:
                    data = {}
            except Exception as e:
                print(f"[AutoTrader] ❌ 讀取餘額檔失敗，中止寫入以保護歷史餘額不被歸零: {e}")
                return None

            new_equity = float(data.get("equity", 0.0)) + float(pnl)
            total_trades = int(data.get("total_trades", 0)) + 1
            try:
                self._atomic_write_json(
                    self.balance_path,
                    {
                        "equity": new_equity,
                        "total_trades": total_trades,
                        "last_update": datetime.now().isoformat(),
                    },
                )
                self._cached_balance = new_equity
                return new_equity
            except Exception as e:
                print(f"[AutoTrader] ⚠️ 寫入餘額檔失敗: {e}")
                return None

    def _save_position(self):
        state = {
            "direction": self.current_position,
            "entry_price": self.entry_price,
            "strategy": self.engine.strategy_name,
            "updated_at": datetime.now().isoformat(),
        }
        try:
            self._atomic_write_json(self.state_path, state)
        except Exception as e:
            print(f"[AutoTrader] ⚠️ 儲存持倉狀態失敗: {e}")

    def _restore_position(self):
        if self.paper_trading and os.path.exists(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                self.current_position = int(state.get("direction", 0))
                self.entry_price = float(state.get("entry_price", 0.0))
                self.broker.update_paper_position(self.current_position, self.entry_price)
            except Exception as e:
                print(f"[AutoTrader] ⚠️ 讀取本地持倉狀態失敗: {e}")
        elif not self.paper_trading:
            pos = self.broker.get_position()
            self.current_position = int(pos.get("direction", 0) or 0)
            self.entry_price = float(pos.get("entry_price", 0.0) or 0.0)
            if not self.dry_run:
                self._save_position()

        if self.current_position != 0:
            dir_text = "多單" if self.current_position == 1 else "空單"
            print(f"📌 恢復持倉: {dir_text} @ {self.entry_price:.0f}")
        else:
            print("📌 目前空手")

    def _print_status(self):
        now = datetime.now().strftime("%H:%M:%S")
        pos_text = {0: "空手", 1: "多單", -1: "空單"}
        summary = self.risk_mgr.get_daily_summary()
        print(
            f"   ⏰ {now} | 持倉: {pos_text.get(self.current_position, '未知')} | "
            f"今日 PnL: {summary['daily_pnl']:+,.0f} | 累積 PnL: {self._cached_balance:+,.0f} | "
            f"交易: {summary['daily_trades']} 筆"
        )


def main():
    parser = argparse.ArgumentParser(
        description="台指期自動化交易系統 (60 分 K 純 Keltner 預設)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--live", action="store_true", help="實盤模式（預設為模擬盤）")
    parser.add_argument("--sim", action="store_true", help="強制使用模擬盤模式")
    parser.add_argument("--once", action="store_true", help="僅檢查一次信號後退出")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="唯讀驗證模式（不執行下單、不寫入狀態檔、不推送 Telegram）",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=DEFAULT_STRATEGY,
        help=f"指定策略名稱（預設: {DEFAULT_STRATEGY}）",
    )
    parser.add_argument(
        "--long-only",
        action="store_true",
        help=f"改用純多頭版本 ({LONG_ONLY_STRATEGY})",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        choices=["60min", "5min"],
        default="60min",
        help="K 線週期（預設: 60min）",
    )
    args = parser.parse_args()

    paper = True if args.sim else (not args.live)
    strategy = LONG_ONLY_STRATEGY if args.long_only else args.strategy
    trader = AutoTrader(
        paper_trading=paper,
        strategy_name=strategy,
        timeframe=args.timeframe,
        dry_run=args.dry_run,
    )
    trader.start(run_once=args.once)


if __name__ == "__main__":
    main()
