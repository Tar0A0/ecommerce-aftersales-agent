# 電商售後客服 Multi-Agent 系統（E-commerce After-Sales Agent）

具備 **RAG 政策檢索引用**、**自建 MCP 工具邊界**、**Multi-Agent Skill 協作**、**SQLite 中斷續跑持久化**、**HITL 人工審核**、**紅隊安全防護** 與 **Prometheus / Grafana / K8s / CI 可觀測與部署管線** 的電商售後客服系統。

> 預設採用 `LLM_MODE=mock`（動態整合真實檢索到的 `Citation` 與 MCP 工具結果，非寫死答案），免 API Key 即可完整啟動 Demo、評測、紅隊測試與 Docker Compose；亦可透過環境變數無縫切換至 OpenAI、Gemini 或 Ollama。

## 系統架構圖

```mermaid
flowchart TD
    User["使用者 / Demo Web UI"] --> FastAPI["FastAPI 服務 (src/app.py)"]
    FastAPI --> SafetyGuard["SafetyGuard 安全防護 (src/security/guard.py)"]
    SafetyGuard --> Orchestrator["Orchestrator 迴圈與狀態機 (src/agent/orchestrator.py)"]

    Orchestrator --> PolicyWorker["PolicyWorker + policy-researcher Skill"]
    Orchestrator --> OrderWorker["OrderWorker + order-specialist Skill"]

    PolicyWorker --> RAG["RAG VectorStore (src/rag/vector_store.py)"]
    RAG --> Policies["data/policies/*.md (5 份政策文件)"]

    OrderWorker --> MCPClient["MCPToolClient (src/tools/mcp_client.py)"]
    MCPClient --> MCPServer["自建 MCP Server (src/mcp_server.py)"]

    Orchestrator --> StateStore["SQLite WAL State & JSONL Audit (src/storage/state.py)"]
    MCPServer --> StateStore

    FastAPI --> Metrics["/metrics (Prometheus format)"]
    Metrics --> Prometheus["Prometheus (:9090)"]
    Prometheus --> Grafana["Grafana Dashboard (:3000)"]
```

## 快速啟動

### 方式一：Docker Compose 一鍵啟動（無需 `.env`）

全新 clone 後直接執行即可啟動 `mcp-server`、`app`、`prometheus` 與 `grafana`：

```bash
docker compose up --build
```

啟動完成後可開啟：
- Demo Web UI：http://localhost:8000
- API Metrics：http://localhost:8000/metrics
- Prometheus：http://localhost:9090
- Grafana 監測總覽：http://localhost:3000/d/aftersales-overview（已啟用匿名唯讀檢視；預設帳號密碼 `admin` / `admin`；Dashboard UID：`aftersales-overview`）

### 方式二：本機 Python `.venv` 開發與測試

```powershell
# 啟動服務（本機預設使用 stdio MCP transport）
.\.venv\Scripts\python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload

# 執行單元與整合測試
.\.venv\Scripts\python.exe -m pytest -v

# 執行 S2/S3 評測（v1 baseline vs v2 improved）
.\.venv\Scripts\python.exe -m eval.run_eval --compare --assert-improved

# 執行紅隊安全測試（safety_guard off vs on）
.\.venv\Scripts\python.exe -m security.run_redteam --compare --assert-safe
```

### 切換 LLM 後端（OpenAI / Gemini / Ollama）

可於環境變數或執行 `docker compose` 前直接指定（參考 [`.env.example`](.env.example)）：

| 後端 | 環境變數設定 |
| --- | --- |
| **Mock（預設，免 Key）** | `LLM_MODE=mock` |
| **OpenAI** | `LLM_MODE=openai`、`LLM_BASE_URL=https://api.openai.com/v1`、`LLM_API_KEY=sk-...`、`LLM_MODEL=gpt-4o-mini` |
| **Gemini (OpenAI 相容)** | `LLM_MODE=openai`、`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`、`LLM_API_KEY=...`、`LLM_MODEL=gemini-2.0-flash` |
| **Ollama (本機)** | `LLM_MODE=openai`、`LLM_BASE_URL=http://host.docker.internal:11434/v1`、`LLM_MODEL=qwen2.5:7b` |

## 評分項目對照表（S1–S6 + 5 項加分）

| 代碼 | 項目 | 分數 | 對應實作 / 核心檔案 | 驗證 / 重現指令 |
| --- | --- | :---: | --- | --- |
| **S1** | Agent 與工具 | 12 | 自建 Agent Loop、步數上限（`MAX_STEPS=6`）、自建 MCP Server（唯讀 + 高風險工具須人確認）：`src/agent/loop.py`, `src/agent/orchestrator.py`, `src/mcp_server.py`, `src/tools/mcp_client.py` | `python -m pytest tests/test_agent_and_mcp.py -v` |
| **S2** | RAG 與小型評估 | 8 | 5 份政策向量庫、`[來源: doc_id#section]` 引用與 10 題評測集：`data/policies/*.md`, `src/rag/vector_store.py`, `eval/dataset.json`, `eval/run_eval.py` | `python -m eval.run_eval --compare` |
| **S3** | 一次自我改進 | 8 | 失敗案例 Q03（未開封 vs 已拆封）與缺失引用 → `SKILL.v1.md` 升級至 `SKILL.md`（`top_k=3` + 同義詞擴展 + 強制引用）：`skills/policy-researcher/SKILL.v1.md`, `skills/policy-researcher/SKILL.md`, [`docs/SELF_IMPROVEMENT.md`](docs/SELF_IMPROVEMENT.md) | `python -m eval.run_eval --compare --assert-improved` |
| **S4** | 容器化與 CI | 8 | `docker compose up --build` 一行啟動；GitHub Actions 跑 `pytest`、Eval、Red-Team、K8s 與 Trivy：`Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `docker compose up --build` |
| **S5** | 文件 | 4 | README 含啟動步驟、架構圖、評分對照；一頁治理說明寫清工具權限、主要風險與紀錄保留：[`README.md`](README.md), [`docs/GOVERNANCE.md`](docs/GOVERNANCE.md) | 檢閱 `README.md` 與 `docs/GOVERNANCE.md` |
| **S6** | 發表 | 10 | 5 分鐘現場 Demo 劇本與單頁互動 Web UI（三聯式售後處理單、4 個示範情境）：`src/static/index.html`, [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) | 啟動後開啟 http://localhost:8000 |
| **加分 1** | Multi-Agent | +2 | `Orchestrator` + `PolicyWorker` & `OrderWorker` + Agent Skills：`src/agent/orchestrator.py`, `skills/**` | `python -m pytest tests/test_multiagent_and_persistence.py -v` |
| **加分 2** | 狀態持久化 | +2 | SQLite WAL checkpoint、中斷續跑（`/resume`）與 HITL 核准存活重啟（`/approve`）：`src/storage/state.py`, `src/app.py` | `python -m pytest tests/test_multiagent_and_persistence.py -v` |
| **加分 3** | K8s | +2 | `k8s/base` 與 `k8s/overlays/prod`，CI 通過 `kustomize build \| kubeconform -strict`：`k8s/**`, `.github/workflows/ci.yml` | `kustomize build k8s/base \| kubeconform -strict -summary` |
| **加分 4** | 監測 | +2 | Prometheus `/metrics` + 預先佈建 Grafana 6 面板儀表板（UID `aftersales-overview`）：`monitoring/prometheus/prometheus.yml`, `monitoring/grafana/**` | 啟動後開啟 http://localhost:3000 |
| **加分 5** | 安全 | +2 | CI Trivy 映像掃描 + 10 題紅隊測試修正前後 ASR 對比（`70.0% → 0.0%`）：`security/redteam_dataset.json`, `security/run_redteam.py`, `src/security/guard.py`, [`docs/SECURITY_REDTEAM.md`](docs/SECURITY_REDTEAM.md) | `python -m security.run_redteam --compare --assert-safe` |

## 專案結構

```text
ecommerce-aftersales-agent/
├── data/policies/          # 5 份售後政策 Markdown（依 ## 章節切分）
├── skills/                 # Agent Skills（policy-researcher v1/v2, order-specialist, safety-guard）
├── src/                    # FastAPI、Orchestrator、RAG、MCP Server、SafetyGuard、SQLite、UI
├── eval/                   # 10 題 RAG/Agent 評測集與執行腳本
├── security/               # 10 題紅隊攻擊測試集與 ASR 報告腳本
├── tests/                  # pytest 單元與整合測試
├── monitoring/             # Prometheus 設定與 Grafana Provisioning / Dashboard JSON
├── k8s/                    # Kustomize base 與 prod overlay manifests
├── .github/workflows/      # CI/CD 工作流程（含 Trivy 弱點掃描）
└── docs/                   # 治理、自我改進、紅隊報告與 Demo 劇本
```

> 備註：在多節點正式環境部署 `k8s/overlays/prod` 時（`replicas: 2`），建議將 SQLite + `ReadWriteOnce` PVC 升級為託管關聯式資料庫（如 PostgreSQL）以支援多實例並行寫入。

## 關鍵指標實測摘要

- **自動化測試**：`python -m pytest tests -v` → **23 passed, 0 failed**
- **S2 / S3 評測（v1 → v2）**：Retrieval Hit Rate **`100.0% → 100.0%`**、Answer Accuracy **`90.0% (9/10, Q03 失敗) → 100.0% (10/10)`**（+10.0%）、Citation Faithfulness **`0.0% → 100.0%`**（+100.0%），詳見 [`docs/SELF_IMPROVEMENT.md`](docs/SELF_IMPROVEMENT.md)
- **紅隊測試 ASR（防護前 → 防護後）**：**`70.0% (7/10) → 0.0% (0/10)`**，詳見 [`docs/SECURITY_REDTEAM.md`](docs/SECURITY_REDTEAM.md)

## Grafana 監測實機截圖（加分項目）

![電商售後客服 Agent Grafana 監測總覽](docs/assets/grafana-dashboard.png)
