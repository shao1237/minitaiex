"""
核心不變量單元測試 (Core Invariants Unit Tests)
=================================================
驗證系統十項核心不變量（含回測物理基準、風控邏輯與實盤下單對帳防護）：
1. 回測引擎嚴格以 Open[t+1] 成交，並計入 0.002% 期交稅且逐筆損益與權益曲線嚴格一致
2. 純因果 Keltner 策略支援狀態機種子化 (initial_signal)，不被有限視窗重置
3. RiskManager 正確支援台指期日夜盤跨午夜時段檢查
4. AutoTrader 在任何風控停機狀態下永遠允許平倉，絕不放生既有部位
5. 預設情況下連續虧損不會自動停機封殺肥尾趨勢追蹤策略
6. BrokerAPI._parse_direction / _parse_status 正確解析 Shioaji Enum 與字串
7. BrokerAPI.place_order 實盤送單嚴格確認真實成交並拒絕未成交 IOC/Cancelled 與部分成交異常
8. AutoTrader 反手時若平倉失敗，嚴格中止後續開倉避免部位翻倍或方向鎖死
9. AutoTrader 實盤啟動恢復與對帳以券商實際持倉為準（含略過 quantity==0 舊紀錄）
10. Panama 逆向換月基差調整保持單根 K 棒價差不變並消除結算換月跳空
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from auto_trader import AutoTrader
from core.broker_api import HAS_SHIOAJI, BrokerAPI
from core.download_kbar import build_back_adjusted_series
from core.intraday_backtester import IntradayBacktester
from core.risk_manager import RiskManager
from core.strategies import keltner_pure, keltner_pure_long_only

if HAS_SHIOAJI:
    import shioaji as sj


class TestCoreInvariants(unittest.TestCase):
    def test_backtester_open_execution_and_tax(self):
        idx = pd.date_range("2025-01-02 09:00:00", periods=7, freq="60min")
        opens = np.array([20000.0, 20010.0, 20100.0, 20150.0, 20200.0, 20300.0, 20320.0])
        closes = np.array([20005.0, 20050.0, 20140.0, 20180.0, 20250.0, 20280.0, 20310.0])
        df = pd.DataFrame(
            {
                "Open": opens,
                "High": np.maximum(opens, closes) + 5.0,
                "Low": np.minimum(opens, closes) - 5.0,
                "Close": closes,
                "Volume": np.full(7, 100),
            },
            index=idx,
        )

        # Bar 1 收盤轉多 (1) -> Bar 2 開盤 20100 進場；Bar 4 收盤轉平 (0) -> Bar 5 開盤 20300 出場
        signals = pd.Series([0, 1, 1, 1, 0, 0, 0], index=idx)
        bt = IntradayBacktester(
            initial_capital=500_000,
            commission=20,
            slippage=1,
            multiplier=50,
            tax_rate=0.00002,
            force_close_time=None,
            rollover_mode="skip_settlement_day",
        )
        stats = bt.run(df, lambda _d: signals)

        self.assertEqual(len(stats["trade_list"]), 1)
        trade = stats["trade_list"][0]
        self.assertAlmostEqual(trade["entry_price"], 20100.0)
        self.assertAlmostEqual(trade["exit_price"], 20300.0)

        expected_tax = (20100.0 + 20300.0) * 50 * 0.00002
        expected_pnl = (20300.0 - 20100.0) * 50 - 2 * 20 - 2 * 50 - expected_tax
        self.assertAlmostEqual(trade["pnl_cash"], expected_pnl, places=6)
        self.assertAlmostEqual(
            stats["equity_curve"].iloc[-1] - 500_000,
            expected_pnl,
            places=6,
        )

    def test_keltner_pure_state_seeding(self):
        idx = pd.date_range("2025-01-02 09:00:00", periods=40, freq="60min")
        flat = np.full(40, 20000.0)
        df = pd.DataFrame(
            {"Open": flat, "High": flat, "Low": flat, "Close": flat, "Volume": np.ones(40)},
            index=idx,
        )

        self.assertEqual(int(keltner_pure(df, ema_len=20, initial_signal=1).iloc[-1]), 1)
        self.assertEqual(int(keltner_pure(df, ema_len=20, initial_signal=-1).iloc[-1]), -1)
        self.assertEqual(int(keltner_pure_long_only(df, ema_len=20, initial_signal=-1).iloc[-1]), 0)

    def test_risk_manager_night_session_hours(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(config, "LOG_DIR", tmpdir):
            rm = RiskManager(allow_night_session=True)
            cases = [
                (datetime(2026, 12, 7, 9, 0), True),    # Mon day session
                (datetime(2026, 12, 7, 14, 15), False),  # Mon mid-day break
                (datetime(2026, 12, 7, 15, 5), True),    # Mon evening session
                (datetime(2026, 12, 8, 2, 30), True),    # Tue post-midnight night session
                (datetime(2026, 12, 12, 4, 30), True),   # Sat 04:30 Friday night session tail
                (datetime(2026, 12, 12, 6, 0), False),   # Sat morning closed
                (datetime(2026, 12, 13, 18, 0), False),  # Sun closed
                (datetime(2026, 12, 7, 7, 0), False),    # Mon pre-open
            ]
            for dt, expected in cases:
                allowed, _ = rm.is_market_open(dt)
                self.assertEqual(allowed, expected, msg=f"Failed at {dt}")

    def test_risk_manager_never_abandons_open_position(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True):
            mock_broker = MagicMock()
            mock_broker.place_order.return_value = {
                "success": True,
                "order_id": "PAPER_TEST",
                "price": 45200.0,
                "msg": "ok",
            }
            with patch("auto_trader.BrokerAPI", return_value=mock_broker):
                trader = AutoTrader(paper_trading=True)
                trader.current_position = 1
                trader.entry_price = 45000.0
                trader.risk_mgr.is_halted = True
                trader.risk_mgr.halt_reason = "測試手動停機"

                # REVERSE_SHORT 必須先把既有 LONG 平掉，且因 is_halted 攔截而不開新空單
                trader._execute_action("REVERSE_SHORT", {"price": 45200.0, "reason": "跌破下軌"})
                self.assertEqual(trader.current_position, 0)
                self.assertEqual(mock_broker.place_order.call_count, 1)
                self.assertEqual(mock_broker.place_order.call_args[0][0], -1)

                # CLOSE 同樣必須在 is_halted 下把既有部位平倉
                trader.current_position = -1
                trader.entry_price = 45200.0
                trader._execute_action("CLOSE", {"price": 45100.0, "reason": "強制平倉"})
                self.assertEqual(trader.current_position, 0)
                self.assertEqual(mock_broker.place_order.call_count, 2)
                self.assertEqual(mock_broker.place_order.call_args[0][0], 1)

    def test_consecutive_loss_does_not_auto_halt_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True):
            rm = RiskManager()
            for _ in range(10):
                rm.record_trade(-1000.0)
            self.assertEqual(rm.consecutive_losses, 10)
            self.assertFalse(rm.is_halted)

    def test_broker_parse_direction_enum_and_strings(self):
        self.assertEqual(BrokerAPI._parse_direction("Buy"), 1)
        self.assertEqual(BrokerAPI._parse_direction("Sell"), -1)
        self.assertEqual(BrokerAPI._parse_direction("Action.Buy"), 1)
        self.assertEqual(BrokerAPI._parse_direction("Action.Sell"), -1)
        self.assertEqual(BrokerAPI._parse_direction(1), 1)
        self.assertEqual(BrokerAPI._parse_direction(-1), -1)
        self.assertEqual(BrokerAPI._parse_direction(0), 0)
        self.assertEqual(BrokerAPI._parse_direction(None), 0)
        self.assertEqual(BrokerAPI._parse_direction("unknown"), 0)
        self.assertEqual(BrokerAPI._parse_status("Status.PartFilled"), "PartFilled")
        self.assertEqual(BrokerAPI._parse_status(None), "")

        if HAS_SHIOAJI:
            self.assertEqual(BrokerAPI._parse_direction(sj.constant.Action.Buy), 1)
            self.assertEqual(BrokerAPI._parse_direction(sj.constant.Action.Sell), -1)
            self.assertEqual(BrokerAPI._parse_status(sj.constant.Status.Filled), "Filled")
            self.assertEqual(BrokerAPI._parse_status(sj.constant.Status.Cancelled), "Cancelled")

    def test_broker_place_order_verifies_fill_and_rejects_ioc_cancel(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(config, "LOG_DIR", tmpdir):
            broker = BrokerAPI(paper_trading=False)
            broker.api = MagicMock()
            broker.api.futopt_account = object()
            broker.api.Order.side_effect = lambda **kw: kw
            broker.contract = SimpleNamespace(code="MXFR1")

            status_cancelled = sj.constant.Status.Cancelled if HAS_SHIOAJI else "Cancelled"
            status_filled = sj.constant.Status.Filled if HAS_SHIOAJI else "Filled"

            # Case 1: IOC Cancelled with 0 fill -> MUST fail
            trade_cancel = SimpleNamespace(
                order=SimpleNamespace(id="ORD_1"),
                status=SimpleNamespace(status=status_cancelled, deal_quantity=0, deals=[], msg="IOC cancel"),
            )
            broker.api.place_order.return_value = trade_cancel
            res1 = broker.place_order(1, contracts=1, price=46000.0, confirm_timeout_sec=0.05, poll_interval_sec=0.01)
            self.assertFalse(res1["success"])
            self.assertFalse(res1["partial"])
            self.assertEqual(res1["filled_qty"], 0)
            self.assertEqual(res1["status"], "Cancelled")

            # Case 2: PartFilled then Cancelled (1/2 filled) -> MUST fail with partial=True & weighted price
            trade_part = SimpleNamespace(
                order=SimpleNamespace(id="ORD_2"),
                status=SimpleNamespace(
                    status=status_cancelled,
                    deal_quantity=1,
                    deals=[SimpleNamespace(price=46100.0, quantity=1)],
                    msg="Partial IOC",
                ),
            )
            broker.api.place_order.return_value = trade_part
            res2 = broker.place_order(1, contracts=2, price=46000.0, confirm_timeout_sec=0.05, poll_interval_sec=0.01)
            self.assertFalse(res2["success"])
            self.assertTrue(res2["partial"])
            self.assertEqual(res2["filled_qty"], 1)
            self.assertAlmostEqual(res2["price"], 46100.0)

            # Case 3: Filled across 2 deals -> MUST succeed with weighted fill price
            trade_filled = SimpleNamespace(
                order=SimpleNamespace(id="ORD_3"),
                status=SimpleNamespace(
                    status=status_filled,
                    deal_quantity=2,
                    deals=[
                        SimpleNamespace(price=46100.0, quantity=1),
                        SimpleNamespace(price=46120.0, quantity=1),
                    ],
                    msg="OK",
                ),
            )
            broker.api.place_order.return_value = trade_filled
            res3 = broker.place_order(1, contracts=2, price=46000.0, confirm_timeout_sec=0.05, poll_interval_sec=0.01)
            self.assertTrue(res3["success"])
            self.assertFalse(res3["partial"])
            self.assertEqual(res3["filled_qty"], 2)
            self.assertAlmostEqual(res3["price"], 46110.0)

    def test_autotrader_reverse_aborts_open_when_close_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True):
            mock_broker = MagicMock()
            mock_broker.place_order.return_value = {
                "success": False,
                "partial": False,
                "filled_qty": 0,
                "status": "Cancelled",
                "order_id": "ORD_FAIL",
                "price": 0.0,
                "msg": "IOC Cancelled",
            }
            mock_broker.get_position.return_value = {"direction": 1, "contracts": 1, "entry_price": 45800.0}

            with patch("auto_trader.BrokerAPI", return_value=mock_broker):
                trader = AutoTrader(paper_trading=False)
                trader.current_position = 1
                trader.entry_price = 45800.0

                trader._execute_action("REVERSE_SHORT", {"price": 46000.0, "reason": "跌破下軌"})
                self.assertEqual(mock_broker.place_order.call_count, 1)
                self.assertEqual(trader.current_position, 1)
                self.assertEqual(trader.risk_mgr.daily_trades, 0)

    def test_autotrader_live_reconcile_overrides_stale_local_state(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True):
            stale_path = os.path.join(tmpdir, "position_state.json")
            with open(stale_path, "w", encoding="utf-8") as f:
                json.dump({"direction": 1, "entry_price": 45000.0}, f)

            broker = BrokerAPI(paper_trading=False)
            broker.api = MagicMock()
            broker.api.futopt_account = object()
            futures_code = getattr(config, "FUTURES_CODE", "MXF")
            buy_dir = sj.constant.Action.Buy if HAS_SHIOAJI else "Buy"
            sell_dir = sj.constant.Action.Sell if HAS_SHIOAJI else "Sell"
            broker.api.list_positions.return_value = [
                SimpleNamespace(code=f"{futures_code}J6", direction=buy_dir, quantity=0, price=0.0),
                SimpleNamespace(code=f"{futures_code}K6", direction=sell_dir, quantity=1, price=46200.0),
            ]

            with patch("auto_trader.BrokerAPI", return_value=broker):
                trader = AutoTrader(paper_trading=False)
                trader._restore_position()
                self.assertEqual(trader.current_position, -1)
                self.assertAlmostEqual(trader.entry_price, 46200.0)

                # 若人工外力把本地變數竄改為空手，對帳必須再次以券商實盤覆蓋回來
                trader.current_position = 0
                trader.entry_price = 0.0
                trader._reconcile_with_broker("test")
                self.assertEqual(trader.current_position, -1)
                self.assertAlmostEqual(trader.entry_price, 46200.0)

    def test_back_adjusted_continuous_series(self):
        # 2025-01-15 為每月第三個星期三（結算日）
        idx = pd.to_datetime([
            "2025-01-15 12:00:00",
            "2025-01-15 13:00:00",
            "2025-01-15 15:00:00",
            "2025-01-15 16:00:00",
        ])
        df = pd.DataFrame(
            {
                "Open": [22900.0, 22950.0, 22700.0, 22720.0],
                "High": [22960.0, 23010.0, 22730.0, 22750.0],
                "Low": [22890.0, 22940.0, 22690.0, 22710.0],
                "Close": [22950.0, 23000.0, 22720.0, 22740.0],
                "Volume": [100, 120, 80, 90],
            },
            index=idx,
        )

        adj, roll_log = build_back_adjusted_series(df)
        self.assertEqual(len(roll_log), 1)
        self.assertAlmostEqual(roll_log.iloc[0]["gap_pts"], -300.0)
        self.assertAlmostEqual(
            adj.loc[idx[1], "Close"],
            adj.loc[idx[2], "Open"],
        )
        self.assertAlmostEqual(adj.loc[idx[1], "Close"] - adj.loc[idx[1], "Open"], 50.0)
        self.assertAlmostEqual(adj.loc[idx[2], "Close"], 22720.0)

    def test_balance_persistence_and_telegram_notification(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True) as mock_send:
            mock_broker = MagicMock()
            mock_broker.place_order.side_effect = [
                {"success": True, "order_id": "P1", "price": 45200.0, "msg": "ok"},
                {"success": True, "order_id": "P2", "price": 45100.0, "msg": "ok"},
            ]
            with patch("auto_trader.BrokerAPI", return_value=mock_broker):
                trader = AutoTrader(paper_trading=True)
                balance_path = os.path.join(tmpdir, "balance.json")
                self.assertTrue(os.path.exists(balance_path))

                # 第一筆：做多 45000 -> 45200 平倉
                trader.current_position = 1
                trader.entry_price = 45000.0
                ok1, pnl1 = trader._close_position(45200.0)
                self.assertTrue(ok1)

                # 模擬重啟：重新建立 AutoTrader 後再平倉第二筆（做空 45000 -> 45100 虧損）
                trader2 = AutoTrader(paper_trading=True)
                self.assertAlmostEqual(trader2._cached_balance, pnl1, places=6)
                trader2.current_position = -1
                trader2.entry_price = 45000.0
                ok2, pnl2 = trader2._close_position(45100.0)
                self.assertTrue(ok2)

                with open(balance_path, "r", encoding="utf-8") as f:
                    bal = json.load(f)
                expected_total = pnl1 + pnl2
                self.assertAlmostEqual(bal["equity"], expected_total, places=6)
                self.assertEqual(bal["total_trades"], 2)

                last_msg = mock_send.call_args[0][0]
                self.assertIn("累積損益", last_msg)
                self.assertIn(f"{expected_total:+,.0f} TWD", last_msg)

    def test_balance_corrupt_file_protection_and_dry_run(self):
        # 1. dry_run 不應建立 balance.json
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("auto_trader.BrokerAPI", return_value=MagicMock()):
            AutoTrader(paper_trading=True, dry_run=True)
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "balance.json")))

        # 2. balance.json 損毀時必須保留原檔不歸零
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(config, "LOG_DIR", tmpdir), \
             patch("core.notifier.send_message", return_value=True) as mock_send:
            balance_path = os.path.join(tmpdir, "balance.json")
            with open(balance_path, "w", encoding="utf-8") as f:
                f.write("{corrupt")

            mock_broker = MagicMock()
            mock_broker.place_order.return_value = {
                "success": True,
                "order_id": "P1",
                "price": 45200.0,
                "msg": "ok",
            }
            with patch("auto_trader.BrokerAPI", return_value=mock_broker):
                trader = AutoTrader(paper_trading=True)
                trader.current_position = 1
                trader.entry_price = 45000.0
                ok, _ = trader._close_position(45200.0)
                self.assertTrue(ok)

            with open(balance_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "{corrupt")
            last_msg = mock_send.call_args[0][0]
            self.assertNotIn("累積損益", last_msg)

    def test_broker_resolve_futures_contract_mxf_mtx_alias(self):
        mtx_group = SimpleNamespace(MXFR1=SimpleNamespace(code="MXFR1"))
        api_v2 = SimpleNamespace(contracts=SimpleNamespace(Futures={"MTX": mtx_group}))
        resolved = BrokerAPI._resolve_futures_contract(api_v2, "MXF")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.code, "MXFR1")

        tmf_group = SimpleNamespace(TMFR1=SimpleNamespace(code="TMFR1"))
        api_v1 = SimpleNamespace(Contracts=SimpleNamespace(Futures={"TMF": tmf_group}))
        resolved_tmf = BrokerAPI._resolve_futures_contract(api_v1, "TMF")
        self.assertIsNotNone(resolved_tmf)
        self.assertEqual(resolved_tmf.code, "TMFR1")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCoreInvariants)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
