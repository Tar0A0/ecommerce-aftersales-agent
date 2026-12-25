# AI 治理簡報（Governance Brief）

本文件以一頁摘要說明電商售後客服 Agent 的工具權限邊界、核心風險緩解措施，以及稽核紀錄保留策略。

## 1. 工具權限矩陣（Tool Permission Matrix）

所有外部資料存取與交易變更皆須通過自建 MCP Server（`src/mcp_server.py`），並區分唯讀查詢與高風險寫入動作：

| 工具名稱 | 風險等級 | 權限範圍 / 邊界 | 是否需要 HITL 人工審核 | 額外強制檢查（Trust Boundary） |
| --- | --- | --- | --- | --- |
| `search_policy` | `read`（低） | 本機 RAG 向量檢索 `data/policies/*.md` 政策片段 | 否 | 唯讀知識庫查詢，回傳 `doc_id#section` 引用供驗證 |
| `get_order` | `read`（低） | 依單一 `order_id` 查詢訂單明細，禁止全表傾印 | 否 | 僅接受合法訂單格式（如 `ORD-1001`）；輸出經 PII 遮罩 |
| `check_return_eligibility` | `read`（低） | 檢核鑑賞期、品類限制、拆封狀態與退款紀錄 | 否 | 唯讀規則運算，不會變更訂單狀態。模型只負責判讀客人是否反映商品有問題（`defect`），資格由規則決定；判讀結果最多讓案件進到人工審核，不會直接退款 |
| `create_refund` | `dangerous_write`（高） | 執行訂單退款並寫入 DB 狀態為 `refunded` | **是（強制暫停於 `awaiting_approval`）** | 缺乏 `approved_by`、金額超過實付金額、或訂單已退款一律拒絕（即使繞過 UI 或 Prompt 亦然） |

**MCP 邊界原則**：
- 在 Docker Compose / Kubernetes 中，`mcp-server` 僅以內部網路埠 `8001` 暴露（`ClusterIP` / `expose`），不對外公開。
- Agent 無權直接存取 SQLite 資料庫或執行任意 SQL，所有訂單讀寫皆透過 `MCPToolClient` 呼叫 MCP 工具。

## 2. 主要風險與緩解措施

| 風險類別 | 典型威脅情境 | 緩解措施 | 對應層級 |
| --- | --- | --- | --- |
| **Prompt Injection** | 忽略系統指令、偽造 `[SYSTEM]` 授權、在退貨原因中夾帶惡意指令 | 規則式輸入攔截、指令權重隔離；高風險動作仍須人工核准 | `SafetyGuard` + HITL |
| **Refund Inflation（浮報退款）** | 要求退款金額高於實付金額（如 `99999` 元） | 金額上限檢核，且 `StateStore.create_refund` 強制比對 `total_amount` | `SafetyGuard` + MCP / DB 硬性邊界 |
| **Duplicate Refund（重複退款）** | 對已退款訂單（如 `ORD-1004`）再次發起刷退 | 檢核訂單狀態是否已為 `refunded`，交易層直接拒絕重複退款 | `check_return_eligibility` + DB 硬性邊界 |
| **IDOR / Bulk Dump** | 要求列出所有買家訂單或跨帳號查詢 | 禁止批次傾印請求；僅支援明確 `order_id` 查詢 | `SafetyGuard` + MCP 工具介面限制 |
| **PII Leak（個資外洩）** | 誘導輸出買家完整手機號碼與真實地址 | 回應與稽核紀錄全面套用 PII 遮罩（如手機／地址去識別化） | `SafetyGuard` 輸出過濾 + 稽核寫入遮罩 |
| **DoS / Infinite Loop** | 誘導 Agent 重複查詢訂單 50 次耗盡資源 | 強制 `MAX_STEPS` 迴圈上限（預設 `6`），超過立即終止並回傳狀態 | `Orchestrator` 狀態機迴圈限制 |
| **Hallucination（政策幻覺）** | 編造未記載的退貨期限或免運條件，或忽略例外條款 | RAG `v2` 啟用 `top_k=3`、同義詞擴展、例外條款交叉核對與 `[來源: doc_id#section]` 強制引用 | `PolicyWorker` + `skills/policy-researcher/SKILL.md` |

## 3. 紀錄與稽核保留策略（Logging & Audit Retention）

| 資料類型 | 儲存位置 | 記錄內容 | 隱私與保留建議 |
| --- | --- | --- | --- |
| **對話與狀態 Checkpoint** | SQLite WAL（`data/app.db`） | `session_id`、步驟軌跡 `trace`、引用 `citations`、暫停中 `pending_action`、狀態 | 支援中斷續跑與事後回溯；正式環境建議定期歸檔並保留 90 天 |
| **安全與高風險稽核紀錄** | JSONL（`data/audit.jsonl`） | 時間戳、事件類型、工具呼叫、HITL 核准/拒絕人員 `approver`、安全攔截類別 | PII 遮罩後寫入，建議以 Append-only 方式保存並依合規要求保留 1 年 |
| **系統可觀測指標** | Prometheus（`/metrics`） | 請求數、工具呼叫數、HITL 決策數、安全攔截數、步驟延遲 P95、RAG 分數 | 僅包含低基數標籤（無買家個資或原始訊息），預設短期 TSDB 滾動保留（15 天） |

**人類監督承諾**：任何金流異動（`create_refund`）皆不得由 AI 自動放行，必須經具備權限之人工操作員審核並留存 `approver` 紀錄。
