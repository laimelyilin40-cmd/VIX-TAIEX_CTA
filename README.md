# RV Strategy Portfolio Showcase
## 專案摘要

研究核心在於觀察 `VIX` 與台股 `realized volatility` 之間的偏離，是否能在當前市場結構下持續提供風險控管訊號。展示區間為 `2022-01-01` 到 `2026-03-16`，重點內容包含：

- 策略說明
- 金融邏輯
- Sharpe / Return / Max Drawdown / Calmar
- threshold 數值變動對績效的敏感度圖
- 與 Buy-and-Hold 的回測比較
- 交易細節與訊號對照圖

## 當前 Regime 的解讀

`2022-2026` 的樣本顯示，當美股隱含波動對未來風險的定價顯著高於台股近期已實現波動時，台股後續報酬分布與回撤風險往往同步轉弱。這個現象在 spread、ratio 與 raw spread 三個版本中皆可重複觀察，因此目前 regime 下，該類訊號具備可解釋且可追蹤的實際價值。

## 入選策略

1. `z_vix_minus_rv40_w60`
   - 類型：Spread z-score
   - 核心邏輯：當 `VIX - RV40` 相對自身歷史分布抬升，代表隱含恐慌升溫速度快於台股近端已實現波動。

2. `z_vix_over_rv40_w60`
   - 類型：Ratio z-score
   - 核心邏輯：當 `VIX / RV40` 異常偏高，代表市場對未來風險的定價高於近期實際波動。

3. `vix_minus_rv60`
   - 類型：Raw spread
   - 核心邏輯：保留最直接的 spread 尺度，呈現較容易落地的簡潔版本。

## 敏感度分析如何閱讀

敏感度分析用來觀察績效對 threshold 的連續反應。若 Sharpe、報酬率與最大回撤在一段相鄰 threshold 區間內維持接近水準，代表策略對切點擾動的容忍度較高，訊號較接近結構性關係。若績效只集中在單一狹窄點位，則需對穩健性維持保留。

`threshold quantile` 與 `threshold value` 代表不同概念。前者是訊號在樣本分布中的百分位位置，後者是該百分位對應換算出的實際訊號數值，因此兩者原本就不會相同。

## 策略限制與 Regime 風險

這組策略依賴美股隱含波動向台股的風險傳導關係。若未來台股報酬驅動更偏向本地政策、產業權重或單一資金流，且 VIX 對台股的領先性下降，訊號效果可能同步衰減。高交易成本、長時間低波動壓縮、以及極端行情下的跳空風險，也都可能削弱實際可用性。

穩健度仍可持續透過 rolling window、walk-forward、子區間檢查、交易成本壓力測試與閾值平台檢查進一步追蹤。

## 資料

資料會儲存在 `data/` 目錄：

- `twse_taiex.csv`
- `vix_history.csv`
- `prepared_panel.csv`

Notebook 預設優先使用本地快取資料。若需更新資料，可在 notebook 中將 `REFRESH_DATA` 改為 `True` 後重新執行。

## 執行方式

1. 安裝 `requirements.txt`
2. 開啟 `RV_Strategy_Portfolio_Showcase.ipynb`
3. 直接由上而下執行全部 cells

## 主要輸出

執行後會在 `outputs/` 生成：

- `portfolio_strategy_summary.csv`
- `portfolio_strategy_rationale.csv`
- 各策略的 `threshold_scan.csv`
- 各策略的 `best_backtest_detail.csv`
- 各策略的 `trade_log.csv`
- 各策略的敏感度圖
- 各策略的回測圖
- 綜合比較圖

