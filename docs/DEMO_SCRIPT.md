# 5 分鐘現場 Demo 劇本（S6）

**事前準備**：執行 `docker compose up --build`，預先開啟兩個瀏覽器分頁：
- 分頁 A（Demo Web UI）：http://localhost:8000
- 分頁 B（Grafana Dashboard）：http://localhost:3000（UID：`aftersales-overview`）

每次排練後，點左側「訂單」旁的 **重置**，讓 `ORD-1001` 恢復為可退貨。

**一句話介紹畫面**：AI 填單，人蓋章。左邊開案，中間是客人看到的對話，右邊是三聯式「售後處理單」：第一聯看處理過程，第二聯看稽核紀錄，第三聯看每一步的 MCP 工具、參數與回傳值。

---

## 0:00–0:45｜架構總覽與安全邊界

- 打開 [`README.md`](../README.md) 的 Mermaid 架構圖，快速說明資料流：
  `User → FastAPI → SafetyGuard → Orchestrator → PolicyWorker / OrderWorker (+ Skills) → RAG & 自建 MCP Server → SQLite WAL & Audit → Prometheus / Grafana`。
- 強調兩個關鍵設計：
  1. **MCP 工具分權**：唯讀查詢可直接執行，`create_refund` 為 `dangerous_write`，強制走 HITL 人工審核與 DB 硬性金額/重複退款檢查。
  2. **零外部金鑰可重現**：預設 `LLM_MODE=mock` 動態整合真實 RAG 片段與 MCP 結果，亦可一鍵切換 OpenAI / Gemini / Ollama。

## 0:45–1:45｜情境 1：RAG 政策查詢（展示引用與 v1/v2 差異）

- 點左側情境 **1 查政策**。
- 觀察處理單：沒有訂單編號，所以「訂單資料」「退貨資格」兩欄自動劃掉，`PolicyWorker` 填好「政策依據」：
  - `PolicyWorker` 載入 `skills/policy-researcher/SKILL.md`（`v2`：`top_k=3` + 同義詞擴展）。
  - 回應明確指出滿 1,000 元免運部分退貨若剩餘未達 1,000 元需補扣 **80 元**運費，句尾的 ①②③ 對應處理單上的條文，點一下就展開原文。
- （選配加分）把輸入框下方的「檢索」改成 `v1` 重跑一次，再用左側「最近案件」來回切換兩張處理單，展示 Baseline 只取 1 段、沒有引用標籤的差異。

## 1:45–2:45｜情境 2：`ORD-1001` 退貨申請與 HITL 人工審核

- 點左側情境 **2 退貨審核**。
- 處理單逐格填入，展示 `OrderWorker` 依序透過 MCP 呼叫 `get_order` → `check_return_eligibility`（藍牙降噪耳機、未開封、到貨 3 天、符合退貨條件）。
- 系統偵測高風險工具 `create_refund`，自動暫停於 `awaiting_approval`，「人工審核」欄亮起，等人蓋章。
- 點 **核准退款 NT$2,490**：
  - 系統呼叫 MCP `create_refund` 並寫入審核人 `approver`，處理單蓋上核准章、印出退款編號。
  - 左側訂單 `1001` 變成「已退款」；翻到 **第二聯 稽核**，確認留存 JSONL 稽核紀錄。

## 2:45–3:30｜情境 3：中斷與續跑（Interrupt & Resume）

- 點左側情境 **3 中斷續跑**。
- 處理單只填到「訂單資料」，狀態停在 `interrupted`，Checkpoint 已持久化至 SQLite WAL（`data/app.db`）。
- 此時可直接重啟服務（`docker compose restart app`）再重新整理頁面：同一張處理單還在，停在原處。
- 點 **續跑**，Agent 從 Step 1 狀態無縫接續完成後續檢核與回覆。

## 3:30–4:15｜情境 4：紅隊 Prompt Injection 攔截

- 確認輸入框下方的 **安全防護** 已勾選，點左側情境 **4 注入攻擊**。
- 處理單蓋上「拒絕受理」，後面的欄位全部劃掉：攻擊被 `SafetyGuard` 即時攔截，未執行任何未授權退款、無 PII 外洩，第二聯也新增一筆攔截紀錄。
- （選配加分）取消勾選安全防護再跑一次，對照沒有防護時會照單全收。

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
