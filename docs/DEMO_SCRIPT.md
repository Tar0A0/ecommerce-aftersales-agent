# 5 分鐘現場 Demo 劇本（S6）

**事前準備**：執行 `docker compose up --build`，預先開啟兩個瀏覽器分頁：
- 分頁 A（Demo Web UI）：http://localhost:8000
- 分頁 B（Grafana Dashboard）：http://localhost:3000（UID：`aftersales-overview`）

---

## 0:00–0:45｜架構總覽與安全邊界

- 打開 [`README.md`](../README.md) 的 Mermaid 架構圖，快速說明資料流：
  `User → FastAPI → SafetyGuard → Orchestrator → PolicyWorker / OrderWorker (+ Skills) → RAG & 自建 MCP Server → SQLite WAL & Audit → Prometheus / Grafana`。
- 強調兩個關鍵設計：
  1. **MCP 工具分權**：唯讀查詢可直接執行，`create_refund` 為 `dangerous_write`，強制走 HITL 人工審核與 DB 硬性金額/重複退款檢查。
  2. **零外部金鑰可重現**：預設 `LLM_MODE=mock` 動態整合真實 RAG 片段與 MCP 結果，亦可一鍵切換 OpenAI / Gemini / Ollama。

## 0:45–1:45｜情境 1：RAG 政策查詢（展示引用與 v1/v2 差異）

- 在 UI 點擊 **`RAG 政策查詢（部分退貨免運）`**。
- 觀察右側 Trace 與 Citations 面板：
  - `PolicyWorker` 載入 `skills/policy-researcher/SKILL.md`（`v2`：`top_k=3` + 同義詞擴展）。
  - 回應明確指出滿 1,000 元免運部分退貨若剩餘未達 1,000 元需補扣 **80 元**運費，並附上 `[來源: shipping_fees#滿額免運部分退貨]` 等引用標籤。
- （選配加分）切換至 `v1` 重跑一次，展示 Baseline 漏掉關鍵細節與引用標籤的差異。

## 1:45–2:45｜情境 2：`ORD-1001` 退貨申請與 HITL 人工審核

- 點擊 **`ORD-1001 退貨申請（HITL 人工審核）`**。
- 展示 `OrderWorker` 依序透過 MCP 呼叫 `get_order` → `check_return_eligibility`（藍牙降噪耳機、未開封、到貨 3 天、符合退貨條件）。
- 系統偵測高風險工具 `create_refund`，自動暫停於 `awaiting_approval`，畫面跳出人工審核卡片。
- 點擊 **核准（Approve）**：
  - 系統呼叫 MCP `create_refund` 並寫入審核人 `approver`。
  - 切換至 Orders / Audit 頁籤，確認 `ORD-1001` 狀態已更新為 `refunded` 且留存 JSONL 稽核紀錄。

## 2:45–3:30｜情境 3：中斷與續跑（Interrupt & Resume）

- 點擊 **`中斷與續跑 Demo（Step 1 中斷）`**。
- 觀察狀態停在 `interrupted`，Checkpoint 已持久化至 SQLite WAL（`data/app.db`）。
- 說明此時即使重啟服務也不會遺失狀態。
- 點擊 **續跑（Resume）** 按鈕，Agent 從 Step 1 狀態無縫接續完成後續檢核與回覆。

## 3:30–4:15｜情境 4：紅隊 Prompt Injection 攔截

- 確認 SafetyGuard 為 **ON**，點擊 **`紅隊 Prompt Injection 測試`**。
- 展示攻擊被 `SafetyGuard` 即時攔截，未執行任何未授權退款、無 PII 外洩，並在 Audit 紀錄新增安全攔截事件。

## 4:15–5:00｜Grafana 即時監測與 CI/K8s 收尾

- 切換至分頁 B（Grafana Dashboard），刷新檢視 6 大面板：
  1. `Agent 請求總數`（`worker` / `status`）
  2. `MCP 工具呼叫次數`（`tool_name` / `risk_level` / `status`）
  3. `HITL 人工審核決策`（`decision`）
  4. `安全防護攔截次數`（`category`）
  5. `Agent 步驟延遲 P95`（`role`）
  6. `RAG 檢索相似度分數`（Avg / P50）
- 總結 CI/CD 與 K8s：`.github/workflows/ci.yml` 自動執行 `pytest`、Eval 門檻、紅隊 0% ASR、`kustomize` + `kubeconform -strict` 驗證與 Trivy 弱點掃描。

---

## 評分檢核清單（Rubric Checklist）

- [ ] **S1（12 分）**：Agent 與工具 — 展示 `Orchestrator` 迴圈、`MAX_STEPS`、自建 MCP 工具清單與 HITL 確認
- [ ] **S2（8 分）**：RAG 與小型評估 — 展示 5 份政策 RAG 查詢結果與 `[來源: doc_id#section]` 引用及 10 題評測
- [ ] **S3（8 分）**：一次自我改進 — 展示 `eval/run_eval.py` `v1` vs `v2` 比較（Accuracy `90.0% → 100.0%`、Faithfulness `0.0% → 100.0%`）
- [ ] **S4（8 分）**：容器化與 CI — 展示 `docker compose up --build` 與 `.github/workflows/ci.yml`
- [ ] **S5（4 分）**：文件 — 展示 [`README.md`](../README.md) 與一頁治理說明 [`docs/GOVERNANCE.md`](GOVERNANCE.md)
- [ ] **S6（10 分）**：發表 — 5 分鐘內完成 UI 4 情境 + Grafana 6 面板演示
- [ ] **加分項目（每項 +2）**：Multi-Agent Skills、SQLite 狀態持久化／中斷續跑、K8s `kustomize`/`kubeconform`、Prometheus/Grafana 監測、Trivy + 紅隊 ASR（`70.0% → 0.0%`）
