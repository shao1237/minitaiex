"""
自動化交易系統 — 券商 API 抽象層
===================================
封裝永豐金 Shioaji API，統一介面。
支援：
  1. 即時 1 分 K 抓取並聚合為已完成之 5 分 K（涵蓋日盤 08:45~13:45 與夜盤 15:00~05:00）
  2. Paper Trading（模擬環境連線取即時 K 棒與模擬下單）與 Live Trading（實盤下單）
"""
import os
import sys
import json
import time
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import config

try:
    import shioaji as sj
    HAS_SHIOAJI = True
except ImportError:
    HAS_SHIOAJI = False
    print("[BrokerAPI] ⚠️ shioaji 未安裝，僅支援本地歷史資料模擬模式。")


class BrokerAPI:
    """
    券商 API 抽象層
    """

    def __init__(self, paper_trading: bool = True):
        self.paper_trading = paper_trading
        self.api = None
        self.connected = False
        self.contract = None  # 期貨合約物件 (MXFR1)

        # 模擬盤用的假部位與損益追蹤
        self._paper_position = 0  # 0=空手, 1=多, -1=空
        self._paper_entry_price = 0.0
        self._paper_trades: List[Dict] = []
        self._paper_equity = config.INITIAL_CAPITAL

        # 交易日誌
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self._trade_log_path = os.path.join(
            config.LOG_DIR,
            f"trades_{datetime.now().strftime('%Y%m%d')}.json"
        )

    # ═══════════════════════════════════════════════════════════
    # 連線 / 斷線
    # ═══════════════════════════════════════════════════════════

    def connect(self) -> bool:
        """連接券商 API（Paper 模式使用 simulation=True 取即時 K 棒；若無憑證則降級為本地資料）。"""
        if not HAS_SHIOAJI or not config.SHIOAJI_API_KEY or not config.SHIOAJI_SECRET_KEY:
            if self.paper_trading:
                print("[BrokerAPI] 🧪 Paper Trading 離線模式（使用本地 5 分 K 資料）。")
                self.connected = True
                return True
            print("[BrokerAPI] ❌ 實盤模式需要安裝 shioaji 並設定 API_KEY / SECRET_KEY。")
            return False

        try:
            use_sim = True if self.paper_trading else config.SHIOAJI_SIMULATION
            self.api = sj.Shioaji(simulation=use_sim)
            self.api.login(
                api_key=config.SHIOAJI_API_KEY,
                secret_key=config.SHIOAJI_SECRET_KEY,
                receive_window=60000,
            )

            # 啟用憑證（僅實盤下單必要）
            if not self.paper_trading and config.SHIOAJI_CA_PATH:
                self.api.activate_ca(
                    ca_path=config.SHIOAJI_CA_PATH,
                    ca_passwd=config.SHIOAJI_CA_PASSWORD,
                    person_id=config.SHIOAJI_PERSON_ID,
                )

            # 取得近月連續合約（支援 Shioaji contracts v2 / Contracts v1 與小台 MXF/MTX 群組）
            self.contract = self._resolve_futures_contract(self.api, config.FUTURES_CODE)
            if self.contract is None:
                raise KeyError(f"找不到 {config.FUTURES_CODE} 近月期貨合約")
            self.connected = True

            mode_text = "🧪 模擬環境 (Simulation)" if use_sim else "🔥 實盤環境 (Live)"
            print(f"[BrokerAPI] ✅ 已連接永豐金 API {mode_text}，合約: {self.contract.code}")
            return True

        except Exception as e:
            print(f"[BrokerAPI] ⚠️ Shioaji 連線失敗 ({e})")
            if self.paper_trading:
                print("[BrokerAPI] 🧪 降級為本地 Parquet 5 分 K 資料模式。")
                self.api = None
                self.connected = True
                return True
            return False

    @staticmethod
    def _lookup_in_container(container, key: str):
        if container is None:
            return None
        try:
            item = container[key]
            if item is not None:
                return item
        except Exception:
            pass
        try:
            item = getattr(container, key, None)
            if item is not None and not callable(item):
                return item
        except Exception:
            pass
        return None

    @classmethod
    def _resolve_futures_contract(cls, api, futures_code: str):
        """解析 Shioaji 期貨近月合約（相容 contracts v2 / Contracts v1 與 MXF/MTX 群組別名）。"""
        code_upper = str(futures_code or "MXF").strip().upper()
        group_keys = ["MXF", "MTX"] if code_upper in ("MXF", "MTX") else [code_upper]
        cand_syms = ["MXFR1", "MTXR1"] if code_upper in ("MXF", "MTX") else [f"{code_upper}R1"]

        containers = []
        for root_attr in ("contracts", "Contracts"):
            root = getattr(api, root_attr, None)
            futures = getattr(root, "Futures", None) if root is not None else None
            if futures is not None:
                containers.append(futures)

        for futures in containers:
            for gk in group_keys:
                grp = cls._lookup_in_container(futures, gk)
                if grp is None:
                    continue
                for sym in cand_syms:
                    c = cls._lookup_in_container(grp, sym)
                    if c is not None:
                        return c
            for sym in cand_syms:
                c = cls._lookup_in_container(futures, sym)
                if c is not None:
                    return c
        return None

    def disconnect(self):
        """斷開連線。"""
        if self.api:
            try:
                self.api.logout()
            except Exception:
                pass
        self.connected = False
        print("[BrokerAPI] 已斷開連線。")

    # ═══════════════════════════════════════════════════════════
    # 行情數據（5 分 K 即時聚合 + 日夜盤全時段）
    # ═══════════════════════════════════════════════════════════

    def _fetch_resampled_live_kbars(self, rule: str, fetch_days: int) -> pd.DataFrame:
        """從 Shioaji 抓取近 N 天 1 分 K 並聚合成指定週期，嚴格剔除尚未收線的當根 K 棒。"""
        if not (self.api and self.contract):
            return pd.DataFrame()

        now = datetime.now()
        days_candidates = [fetch_days] if fetch_days <= 7 else [fetch_days, 7]
        last_err = None

        for days in days_candidates:
            try:
                start_str = (now - timedelta(days=days)).strftime("%Y-%m-%d")
                end_str = (now + timedelta(days=1)).strftime("%Y-%m-%d")
                kbars = self.api.kbars(
                    contract=self.contract,
                    start=start_str,
                    end=end_str,
                )
                df_1m = pd.DataFrame({**kbars})
                if df_1m.empty or "ts" not in df_1m.columns:
                    return pd.DataFrame()

                df_1m["datetime"] = pd.to_datetime(df_1m["ts"])
                df_1m = df_1m.sort_values("datetime").reset_index(drop=True)
                df_1m["date"] = df_1m["datetime"].dt.date

                df_res = (
                    df_1m.set_index("datetime")
                    .groupby("date")
                    .resample(rule)
                    .agg({
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        "Volume": "sum",
                    })
                    .dropna()
                    .reset_index()
                )
                df_res = df_res.drop(columns=["date"]).rename(columns={"datetime": "Date"}).set_index("Date")

                # 剔除當前尚未收完的 K 棒（避免盤中未收線假突破）
                current_bucket = pd.Timestamp(now).floor(rule)
                return df_res[df_res.index < current_bucket]
            except Exception as e:
                last_err = e

        if last_err is not None:
            print(f"[BrokerAPI] ⚠️ 即時 {rule} K 抓取失敗，使用本地快取: {last_err}")
        return pd.DataFrame()

    @staticmethod
    def _combine_kbars(local_df: pd.DataFrame, live_df: pd.DataFrame, bars: int) -> pd.DataFrame:
        """拼接本地與即時 K 棒並去重排序。"""
        if not local_df.empty and not live_df.empty:
            combined = pd.concat([local_df, live_df])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            return combined.iloc[-bars:] if len(combined) > bars else combined
        if not live_df.empty:
            return live_df.iloc[-bars:] if len(live_df) > bars else live_df
        if not local_df.empty:
            return local_df.iloc[-bars:] if len(local_df) > bars else local_df
        return pd.DataFrame()

    def get_5min_kbars(self, bars: int = 300) -> pd.DataFrame:
        """
        取得最新已完成之 5 分鐘 K 線（包含日盤與夜盤）。
        1. 若已連接 Shioaji API，抓取近 7 天 1 分 K 即時聚合成 5 分 K，並剔除尚未收盤的當根 K 棒。
        2. 若離線或處於休市測試，自動讀取本地 data/mxf_5min.parquet 並與即時 K 棒拼接。
        """
        local_df = pd.DataFrame()
        try:
            from core.download_kbar import load_5min_data
            local_df = load_5min_data()
        except Exception:
            pass

        live_df = self._fetch_resampled_live_kbars("5min", fetch_days=7)
        return self._combine_kbars(local_df, live_df, bars)

    def get_60min_kbars(self, bars: int = 120, fetch_days: int = 14) -> pd.DataFrame:
        """
        取得最新已完成之 60 分鐘 K 線（包含日盤與夜盤）。
        1. 若已連接 Shioaji API，抓取近 14 天（失敗時退回 7 天）1 分 K 即時聚合成 60 分 K，並剔除未收完當根。
        2. 自動讀取本地 60 分 K 快取並與即時 K 棒拼接。
        """
        local_df = pd.DataFrame()
        try:
            from core.download_kbar import load_60min_data
            local_df = load_60min_data()
        except Exception:
            pass

        live_df = self._fetch_resampled_live_kbars("60min", fetch_days=fetch_days)
        return self._combine_kbars(local_df, live_df, bars)

    def get_historical_data(self, days: int = 120) -> pd.DataFrame:
        """相容舊介面：預設回傳 5 分 K 資料。"""
        if getattr(config, "TIMEFRAME", "5min") in ("5min", "5T"):
            return self.get_5min_kbars(bars=max(days * 5, config.WARMUP_BARS))
        try:
            from core.download_data import load_local_data
            df = load_local_data()
            return df.iloc[-days:] if len(df) > days else df
        except Exception as e:
            print(f"[BrokerAPI] 本地數據讀取失敗: {e}")
            return pd.DataFrame()

    def get_current_price(self) -> float:
        """取得目前最新價格。"""
        if self.api and self.contract:
            try:
                snapshot = self.api.snapshots([self.contract])
                if snapshot and snapshot[0].close > 0:
                    return float(snapshot[0].close)
            except Exception as e:
                print(f"[BrokerAPI] 取得即時報價失敗: {e}")

        df = self.get_5min_kbars(bars=5)
        if not df.empty:
            return float(df["Close"].iloc[-1])
        return 0.0

    # ═══════════════════════════════════════════════════════════
    # 下單
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def _parse_direction(raw_dir) -> int:
        """相容解析 Shioaji Action Enum 或字串為部位方向 (1=Buy, -1=Sell, 0=無)。"""
        if raw_dir is None:
            return 0
        if isinstance(raw_dir, (int, float)) and not isinstance(raw_dir, bool):
            return 1 if raw_dir > 0 else (-1 if raw_dir < 0 else 0)
        val = str(getattr(raw_dir, "value", raw_dir)).strip().lower().split(".")[-1]
        if val in ("buy", "b", "long"):
            return 1
        if val in ("sell", "s", "short"):
            return -1
        return 0

    @staticmethod
    def _parse_status(raw_status) -> str:
        """相容解析 Shioaji Status Enum 或字串為狀態名稱。"""
        if raw_status is None:
            return ""
        val = str(getattr(raw_status, "value", raw_status)).strip()
        return val.split(".")[-1]

    def place_order(
        self,
        direction: int,
        contracts: int = 1,
        price: Optional[float] = None,
        octype: str = "Auto",
        confirm_timeout_sec: float = 5.0,
        poll_interval_sec: float = 0.25,
    ) -> Dict:
        """下單（1=做多, -1=做空），實盤模式嚴格等待委託狀態確認並計算真實成交均價。"""
        current_price = price or self.get_current_price()
        action = "Buy" if direction == 1 else "Sell"

        if self.paper_trading:
            return self._paper_order(direction, contracts, current_price)

        if not self.api or not self.contract:
            return {
                "success": False,
                "partial": False,
                "filled_qty": 0,
                "status": "Disconnected",
                "order_id": "",
                "price": 0.0,
                "msg": "API 未連接",
            }

        try:
            order_kwargs = dict(
                price=0,
                quantity=contracts,
                action=sj.constant.Action.Buy if direction == 1 else sj.constant.Action.Sell,
                price_type=sj.constant.FuturesPriceType.MKT,
                order_type=sj.constant.OrderType.IOC,
            )
            if HAS_SHIOAJI and hasattr(sj.constant, "FuturesOCType"):
                order_kwargs["octype"] = getattr(
                    sj.constant.FuturesOCType,
                    octype,
                    sj.constant.FuturesOCType.Auto,
                )
            try:
                order = self.api.Order(**order_kwargs)
            except TypeError:
                order_kwargs.pop("octype", None)
                order = self.api.Order(**order_kwargs)

            trade = self.api.place_order(self.contract, order)
        except Exception as e:
            return {
                "success": False,
                "partial": False,
                "filled_qty": 0,
                "status": "Error",
                "order_id": "",
                "price": 0.0,
                "msg": f"下單失敗: {e}",
            }

        order_id = str(getattr(getattr(trade, "order", None), "id", "") or "")
        deadline = time.monotonic() + max(confirm_timeout_sec, 0.0)
        status_str = ""
        deal_qty = 0
        fill_price = float(current_price or 0.0)
        status_msg = ""

        while True:
            try:
                self.api.update_status(self.api.futopt_account, trade=trade)
            except TypeError:
                try:
                    self.api.update_status(self.api.futopt_account)
                except Exception:
                    pass
            except Exception:
                pass

            status_obj = getattr(trade, "status", None)
            status_str = self._parse_status(getattr(status_obj, "status", None))
            deals = getattr(status_obj, "deals", None) or []
            deal_qty = int(getattr(status_obj, "deal_quantity", 0) or 0)
            if deal_qty == 0 and deals:
                deal_qty = sum(int(getattr(d, "quantity", 0) or 0) for d in deals)

            if deals:
                total_d_qty = sum(int(getattr(d, "quantity", 0) or 0) for d in deals)
                if total_d_qty > 0:
                    fill_price = sum(
                        float(getattr(d, "price", 0.0) or 0.0) * int(getattr(d, "quantity", 0) or 0)
                        for d in deals
                    ) / total_d_qty
            elif getattr(status_obj, "modified_price", 0):
                fill_price = float(status_obj.modified_price)

            status_msg = str(getattr(status_obj, "msg", "") or "")

            if status_str == "Filled" or deal_qty >= contracts:
                filled = deal_qty or contracts
                return {
                    "success": True,
                    "partial": False,
                    "filled_qty": filled,
                    "status": "Filled",
                    "order_id": order_id,
                    "price": fill_price,
                    "msg": f"實盤成交: {action} {filled}口 @ {fill_price:.0f}",
                }

            if status_str in ("Cancelled", "Failed", "Inactive"):
                if deal_qty > 0:
                    return {
                        "success": False,
                        "partial": True,
                        "filled_qty": deal_qty,
                        "status": status_str,
                        "order_id": order_id,
                        "price": fill_price,
                        "msg": f"部分成交後{status_str} ({deal_qty}/{contracts}口 @ {fill_price:.0f}): {status_msg}",
                    }
                return {
                    "success": False,
                    "partial": False,
                    "filled_qty": 0,
                    "status": status_str,
                    "order_id": order_id,
                    "price": 0.0,
                    "msg": f"委託未成交 ({status_str}): {status_msg}",
                }

            if time.monotonic() >= deadline:
                break
            time.sleep(min(poll_interval_sec, max(deadline - time.monotonic(), 0.01)))

        return {
            "success": False,
            "partial": deal_qty > 0,
            "filled_qty": deal_qty,
            "status": status_str or "Timeout",
            "order_id": order_id,
            "price": fill_price if deal_qty > 0 else 0.0,
            "msg": f"委託狀態逾時未確認 ({status_str or 'Timeout'}, 已成交 {deal_qty}/{contracts}口)",
        }

    def _paper_order(self, direction: int, contracts: int, price: float) -> Dict:
        """模擬下單（Paper Trading）。"""
        action = "Buy" if direction == 1 else "Sell"
        order_id = f"PAPER_{datetime.now().strftime('%H%M%S%f')}"

        trade_record = {
            "order_id": order_id,
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "direction": direction,
            "contracts": contracts,
            "price": price,
            "mode": "paper",
        }
        self._paper_trades.append(trade_record)
        self._save_trade_log(trade_record)

        return {
            "success": True,
            "partial": False,
            "filled_qty": contracts,
            "status": "Filled",
            "order_id": order_id,
            "price": price,
            "msg": f"🧪 模擬下單: {action} {contracts}口 @ {price:.0f}",
        }

    # ═══════════════════════════════════════════════════════════
    # 部位查詢
    # ═══════════════════════════════════════════════════════════

    def get_position(self) -> Dict:
        """查詢目前持倉。相容 Enum 方向與多列部位彙總，保證 contracts==0 時 direction==0。"""
        _EMPTY = {"direction": 0, "contracts": 0, "entry_price": 0.0, "codes": []}

        if self.paper_trading:
            direction = self._paper_position or 0
            contracts = abs(direction)
            if contracts == 0:
                direction = 0
            return {
                "direction": 1 if direction > 0 else (-1 if direction < 0 else 0),
                "contracts": contracts,
                "entry_price": self._paper_entry_price if contracts > 0 else 0.0,
                "codes": [],
            }

        if not self.api:
            return _EMPTY.copy()

        try:
            positions = self.api.list_positions(self.api.futopt_account)
            if not positions:
                return _EMPTY.copy()

            futures_code = str(getattr(config, "FUTURES_CODE", "MXF") or "MXF").upper()
            match_prefixes = ("MXF", "MTX") if futures_code in ("MXF", "MTX") else (futures_code,)
            matched_codes = []
            net_signed = 0
            long_qty = 0
            long_notional = 0.0
            short_qty = 0
            short_notional = 0.0

            for pos in positions:
                code = str(getattr(pos, "code", "") or "").upper()
                if not any(p in code for p in match_prefixes):
                    continue
                quantity = int(getattr(pos, "quantity", 0) or 0)
                if quantity <= 0:
                    continue
                direction = self._parse_direction(getattr(pos, "direction", None))
                if direction == 0:
                    continue

                matched_codes.append(code)
                net_signed += direction * quantity
                raw_price = float(getattr(pos, "price", 0.0) or 0.0)
                if direction == 1:
                    long_qty += quantity
                    long_notional += raw_price * quantity
                else:
                    short_qty += quantity
                    short_notional += raw_price * quantity

            if net_signed == 0:
                return {"direction": 0, "contracts": 0, "entry_price": 0.0, "codes": matched_codes}

            final_dir = 1 if net_signed > 0 else -1
            qty = abs(net_signed)
            avg_price = (
                (long_notional / long_qty)
                if (final_dir == 1 and long_qty > 0)
                else ((short_notional / short_qty) if (final_dir == -1 and short_qty > 0) else 0.0)
            )
            return {
                "direction": final_dir,
                "contracts": qty,
                "entry_price": avg_price,
                "codes": matched_codes,
            }
        except Exception as e:
            print(f"[BrokerAPI] 部位查詢失敗: {e}")

        return _EMPTY.copy()

    def update_paper_position(self, direction: int, entry_price: float):
        """更新模擬盤部位。"""
        self._paper_position = direction
        self._paper_entry_price = entry_price if direction != 0 else 0.0

    def _save_trade_log(self, record: Dict):
        """將交易紀錄追加到日誌檔案。"""
        try:
            logs = []
            if os.path.exists(self._trade_log_path):
                with open(self._trade_log_path, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            logs.append(record)
            with open(self._trade_log_path, "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[BrokerAPI] 日誌寫入失敗: {e}")
