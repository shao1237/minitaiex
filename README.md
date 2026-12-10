# 📈 Mini TAIEX Futures Auto-Trader & Backtest System (小台指期量化回測與自動交易系統)

本專案為針對**台灣小型台指期貨 (MXF)** 設計的量化研究、統計檢定與自動交易系統（串接永豐金 **Shioaji API** 與 **Telegram 即時推播**）。

系統採用**60 分 K 純因果 Keltner Channel 趨勢系統**（`📈 Keltner Pure (60m L/S)` 與 `📈 Keltner Pure (60m Long-Only)`，預設 `EMA=20, ATR=20, Mult=2.0`），並於實測端補齊 **2020–2026 完整 6.7 年多市況回測（涵蓋 2022 熊市與 2023 盤整）**、真實 `Open[t+1]` + `0.002%` 期交稅引擎，以及實盤級 **Shioaji 委託成交確認與雙向對帳防護**。

---

## ✨ 第一性原理重構與實盤工程升級摘要

1. **淘汰冗餘 `Swing High Low` 與 5 分 K 高週轉時鐘**
   - 5 分 K 舊版 `Swing + Keltner Hybrid` 在 2020–2026 全期交易高達 `3,925` 筆，單筆毛利僅 **`+9.9` 點**（MDD `-458,001 TWD`，Sharpe `+0.61`），對滑價與稅費極度脆弱。
   - 改為 60 分 K 純因果 `Keltner Pure (20, 2.0)` 後，多空雙向交易降至 `557` 筆（單筆毛利 `+49.3` 點）、純多頭降至 `277` 筆（單筆毛利 **`+101.9` 點**）。
2. **補齊 2020–2026 多市況回測揭露的重要事實**
   - `L/S` 多空雙向在 **2020–2024 五年合計僅 `+24.02%`（Sharpe `+0.17`）**，在 2022 熊市（`-11.8%`）與 2023 盤整（`-4.6%`）仍呈虧損，全期最大金額回撤達 **`-435,372 TWD`**，且 Bootstrap 95% CI 下界為負（`-29.39%`）。
   - **`Long-Only` 純多頭（`--long-only`）展現出顯著更穩健的長期風險報酬**：2020–2024 五年合計 `+96.59%`（Sharpe `+1.07`），2023 盤整年交出 `+17.1%`，2020–2026 全期達 **`+272.11%`**（Daily Sharpe **`+1.038`**，PF `1.75`，Bootstrap 95% CI `[+84.69%, +470.91%]`），且將 Buy & Hold 的 `-820,596 TWD` 最大回撤壓縮至 **`-265,841 TWD`（`-18.78%`）**。
3. **實盤下單成交確認、Enum 部位解析與雙向對帳**
   - [`BrokerAPI.place_order()`](core/broker_api.py) 實盤送出 `MKT + IOC` 後會輪詢 `update_status()` 直到確認 `Filled` / `Cancelled` / `Failed`，計算實際 `deals` 加權成交均價，並顯式拒收未成交或部分成交退單。
   - [`BrokerAPI.get_position()`](core/broker_api.py) 相容 `sj.constant.Action` Enum 與字串、跳過 `quantity == 0` 舊紀錄並彙總多列持倉。
   - [`AutoTrader`](auto_trader.py) 每次檢查訊號前、開／平倉後自動執行 `_reconcile_with_broker()` 雙向對帳；反手（`REVERSE_*`）時若平倉失敗則**嚴格中止後續開倉**，防止重複或反向翻倍風險。

---

## 📊 2020–2026 多市況量化驗證摘要 (`Open[t+1]` + `0.002%` 期交稅 + `skip_settlement_day`)

> 回測設定：小台指 `MXF`（每點 50 元台幣）、基準資金 `500,000` 元、手續費 `20` 元/邊、滑價 `1` 點/邊、期交稅 `0.002%`/邊（依開盤成交價計算），資料區間 **`2020-03-23 ~ 2026-12-08`**（`32,440` 根 60 分 K / `356,677` 根 5 分 K / `1,680` 個交易日）。

### 1. 全期橫向比較 (`IS: 2020–2024` vs `OOS: 2025–2026`)

| 策略 / 基準 | 2020–2024 IS (Sharpe) | 2025–2026 OOS (Sharpe) | 全期報酬 (Daily Sharpe) | 最大回撤 % (台幣金額) | PF | 交易筆數 (單筆毛利) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`📈 Keltner Pure (60m Long-Only)` (`20, 2.0`)** | **+96.59% (+1.07)** | +175.51% (+1.36) | **+272.11% (+1.04)** | **-18.78% (-265,841 TWD)** | **1.75** | 277 筆 (+101.9 點) |
| **`📈 Keltner Pure (60m L/S)` (`20, 2.0`)** | +24.02% (+0.17) | +232.28% (+1.14) | +254.08% (+0.61) | -43.65% (-435,372 TWD) | 1.27 | 557 筆 (+49.3 點) |
| **Buy & Hold MXF（60m 基準對照）** | +171.09% (+1.21) | +119.99% (+0.55) | +291.01% (+0.66) | -31.73% (-820,596 TWD) | 2.19 | 79 筆 (+372.0 點) |
| **Legacy 5m `Swing + Keltner Hybrid`** | +21.93% (+0.15) | +223.17% (+1.12) | +246.85% (+0.61) | -40.42% (-458,001 TWD) | 1.10 | 3,925 筆 (+9.9 點) |

### 2. 分年度市況拆解 (`reports/keltner_60m_yearly_breakdown.csv`)

| 年度 (收盤區間) | `60m Pure KC L/S` (Sharpe / MDD) | `60m Pure KC Long-Only` (Sharpe / MDD) | `Buy & Hold MXF` (Sharpe / MDD) |
| :--- | :---: | :---: | :---: |
| **2020** (`8,670 → 14,656`) | +22.4% (+1.34 / -71,729) | +41.9% (+3.27 / -27,509) | +65.2% (+3.72 / -43,700) |
| **2021** (`14,639 → 18,251`) | +2.1% (+0.07 / -113,990) | +20.6% (+1.12 / -78,267) | +42.4% (+1.40 / -120,000) |
| **2022 熊市** (`18,334 → 14,064`) | -11.8% (-0.42 / -150,379) | -20.7% (-1.29 / -159,246) | -28.9% (-1.03 / -247,204) |
| **2023 盤整** (`14,033 → 17,826`) | -4.6% (-0.23 / -92,178) | **+17.1% (+1.19 / -50,746)** | +41.3% (+2.17 / -61,619) |
| **2024** (`17,884 → 23,079`) | +10.9% (+0.26 / -173,575) | +32.0% (+1.22 / -102,543) | +50.1% (+1.20 / -250,088) |
| **2025** (`23,070 → 29,034`) | +33.7% (+0.61 / -197,321) | +50.3% (+1.51 / -163,901) | +68.7% (+1.30 / -330,021) |
| **2026** (`29,062 → 38,946`) | +190.2% (+1.46 / -435,372) | +116.9% (+1.41 / -265,841) | +51.0% (+0.35 / -820,596) |

### 3. 參數高原、換月基差、滑價與 Bootstrap / MCPT 檢定

- **30 組參數高原**（[`reports/keltner_60m_grid_results.csv`](reports/keltner_60m_grid_results.csv)）：
  - **Long-Only**：2020–2024 IS **`30/30 (100.0%)`**、2025–2026 OOS **`30/30 (100.0%)`**、IS+OOS 雙贏 **`30/30 (100.0%)`**。
  - **L/S**：2020–2024 IS **`27/30 (90.0%)`**、2025–2026 OOS **`30/30 (100.0%)`**、IS+OOS 雙贏 **`27/30 (90.0%)`**。
- **換月跳空基差敏感度**（[`build_back_adjusted_series`](core/download_kbar.py)，78 次結算轉折點，最大跳空 `+154.0` 點）：
  - **Long-Only**：Raw `+272.11%` (SR `+1.038`) vs Gap-Adj `+266.34%` (SR `+1.020`)。
  - **L/S**：Raw `+254.08%` (SR `+0.614`) vs Gap-Adj `+242.56%` (SR `+0.586`)。
- **3 點滑價壓力測試（含期交稅）**：Long-Only 維持 **`+261.03%`**（SR `+0.995`，MDD `-266,641 TWD`）；L/S 降至 `+231.78%`（SR `+0.559`，MDD `-436,572 TWD`）。
- **10,000 次 Bootstrap / MCPT**：
  - **Long-Only**：獲利機率 **`99.82%`**，95% CI **`[+84.69%, +470.91%]`**，5% 下界 `+115.56%`，MCPT `p = 0.6218`，前 10 筆佔 `82.9%` 淨利，最長連虧 `7` 筆。
  - **L/S**：獲利機率 `95.99%`，95% CI `[-29.39%, +516.52%]`（未通過 95% CI 下界），5% 下界 `+13.40%`，MCPT `p = 0.4067`，前 10 筆佔 `116.0%` 淨利，最長連虧 `10` 筆。

### 4. 上線前綜合評估與建議

- **優先推薦模式**：以 `6.7` 年實證而言，若要進入 Shioaji Simulation 模擬盤驗證，建議優先採用 **`--long-only`**（`📈 Keltner Pure (60m Long-Only)`），因為它沒有 `L/S` 在盤整與慢熊年的長期磨損問題，且歷史 MDD 較低（`-265,841 TWD` vs `-435,372 TWD`）。
- **實盤門檻**：仍需先在 Shioaji `simulation=True` 實測日夜盤整點收線、結算日換月與真實成交回報 **2–4 週**；在目前 `38,000–46,000` 點水準下，小台 1 口建議搭配 **`80–100 萬 TWD`**（或先改用微台指 `TMF` 小額測試）。

---

## 📂 專案目錄結構

```text
mini_taiex_backtest/
├── config.py                       # 全域交易設定、券商憑證與風控門檻
├── auto_trader.py                  # 主控入口：60 分 K 純 Keltner 自動交易系統（含實盤雙向對帳）
├── swing_trader.py                 # 舊版 15 分 K 自動交易系統
├── core/                           # 核心模組庫
│   ├── strategies.py               # 策略庫 (含 keltner_pure / keltner_pure_long_only 與舊版策略)
│   ├── strategy_engine.py          # 即時訊號引擎 (支援 initial_signal 種子化與結算日禁制)
│   ├── intraday_backtester.py      # 修正版回測引擎 (Open[t+1] 成交、0.002% 期交稅、真實日 Sharpe)
│   ├── broker_api.py               # Shioaji API 封裝 (委託成交確認輪詢、Enum 部位彙總、5m/60m 聚合)
│   ├── download_kbar.py            # 分批歷史 1m 下載、5m/60m 聚合與 Panama 換月基差調整工具
│   ├── risk_manager.py             # 風控模組 (跨午夜時段、平倉優先、可選連虧/日損熔斷)
│   └── notifier.py                 # Telegram 即時通知模組
├── tests/                          # 單元測試與量化檢定腳本
│   ├── test_core_invariants.py     # 10 項核心不變量單元測試
│   ├── test_keltner_60m_validation.py # 2020–2026 分年度、參數高原、換月基差與 Bootstrap/MCPT 驗證
│   ├── monte_carlo_test.py         # 10,000 次 Bootstrap / MCPT 與肥尾集中度測試
│   ├── advanced_validation.py      # Walk-Forward 與 Bonferroni 校正檢定
│   ├── test_swing_kc_5min.py       # 舊版 5 分 K 參數網格檢驗
│   └── run_backtest_5min.py        # 舊版 5 分 K 全策略回測排名
├── reports/                        # 回測輸出報表 (keltner_60m_grid_results.csv / yearly_breakdown.csv)
├── data/                           # 本地歷史 K 線快取 (kbar_1m/*.csv, mxf_5min.parquet) [Git Ignored]
└── logs/                           # 部位狀態持久化與每日交易紀錄 JSON
```

---

## 🛠️ 環境安裝與設定

建議使用包含 `shioaji` 的 Python 3.10+ 環境：

```bash
pip install shioaji pandas numpy scipy pyarrow python-dotenv requests yfinance
```

在專案根目錄建立 `.env` 檔案（不會納入 Git 版控），填入永豐金 Shioaji API 金鑰與憑證設定，以及選填的 Telegram 通知設定：

```ini
# 永豐金 Shioaji API 憑證
SHIOAJI_API_KEY=your_api_key_here
SHIOAJI_SECRET_KEY=your_secret_key_here

# 實盤下單所需憑證路徑與密碼 (模擬盤可不填)
SHIOAJI_CA_PATH=C:/ekey/551/YOUR_ID/S/Sinopac.pfx
SHIOAJI_CA_PASSWORD=your_ca_password
SHIOAJI_PERSON_ID=your_person_id

# Telegram 通知設定 (選填)
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

---

## 🚀 常用指令說明

### 1. 下載與更新歷史 K 線資料

```bash
# 分批下載指定區間 1 分 K 並聚合為 data/mxf_5min.parquet（預設每批 14 日曆天）
python core/download_kbar.py --start 2020-03-22 --end 2026-12-08 --chunk-days 14

# 若 1 分 K CSV 已存在，僅重新執行聚合
python core/download_kbar.py --aggregate-only
```

### 2. 執行單元測試與 2020–2026 量化驗證

```bash
# 1. 執行 10 項核心不變量單元測試（含 Shioaji 成交確認與部位對帳測試）
python tests/test_core_invariants.py

# 2. 執行 2020–2026 多市況拆解、參數高原、換月基差與 Bootstrap/MCPT 驗證
python tests/test_keltner_60m_validation.py
```

### 3. 啟動自動交易系統 ([`auto_trader.py`](auto_trader.py))

```bash
# 唯讀單次信號檢查（不寫檔、不推播、不下單）
python auto_trader.py --once --sim --dry-run

# 純多頭模式唯讀單次檢查（實證表現較佳之建議模式）
python auto_trader.py --once --sim --dry-run --long-only

# 啟動 Paper Trading 模擬盤（建議先跑 60m 純多頭版本）
python auto_trader.py --long-only

# 啟動 Paper Trading 模擬盤（60m 多空雙向版本）
python auto_trader.py

# 啟動實盤自動交易（需於 .env 配置完整憑證）
python auto_trader.py --live --long-only
```

---

## 🛡️ 風險管理與注意事項

- **資料同步**：實盤或模擬盤運行時，[`BrokerAPI.get_60min_kbars()`](core/broker_api.py) 會自動抓取近 14 日（失敗退回 7 日）即時 1 分 K 聚合成已完成之 60 分 K（並嚴格剔除尚未收線的當根 K 棒），與本地快取無縫拼接。
- **結算日空手時段**：每月第三個週三 `05:00 ~ 15:00` 系統會自動將目標部位設為 `0`（若持有部位則於 05:00 後第一根 K 棒自動平倉），待 `15:00` 新合約夜盤開盤後才恢復交易。
- **平倉優先與實盤對帳**：[`RiskManager`](core/risk_manager.py) 支援跨午夜夜盤時段並預設關閉連虧停機；任何風控狀態下 [`AutoTrader._execute_action()`](auto_trader.py) 永遠優先允許既有部位平倉，且反手平倉失敗時會自動中止新開倉並與券商部位強制對帳。
