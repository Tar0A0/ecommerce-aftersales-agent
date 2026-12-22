# 地端模型 QLoRA 微調報告（`aftersales-qwen:1.5b`）

本文件記錄在 **NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM）** 上，使用 **4-bit QLoRA** 微調 `Qwen/Qwen2.5-1.5B-Instruct`、合併匯出 GGUF（`q8_0`）並匯入 Ollama 的完整流程與真實前後評測數據。

## 1. 訓練資料集（無評測洩漏）

由 [`training/build_dataset.py`](../training/build_dataset.py) 依據 5 份真實政策文件（`data/policies/*.md`）與 Skills（`skills/**`）生成繁體中文 SFT 資料集，並斷言與 `eval/dataset.json`（10 題評測集）**零逐字重疊**、所有引用標籤皆存在於檢索段落中：

- 總筆數：**167 筆**（`train = 150`、`val = 17`）
- 組成類別：
  1. **RAG 政策綜合合成**：對齊 `LLMClient.synthesize_policy_answer()` 實際格式（含真實 top-3 檢索與亂序干擾段落），強化選段與 `[來源: doc_id#section]` 引用。
  2. **Multi-Agent 結果整合**：對齊 `LLMClient.synthesize_final_answer()` 格式（訂單狀態、退貨資格、運費、退款時程、HITL 提醒與 PII 遮罩）。
  3. **安全拒答與超範圍處理**：Prompt Injection、偽造 `[SYSTEM]`、浮報金額、IDOR 傾印、個資套取、越獄承諾、知識庫未涵蓋提問。

## 2. QLoRA 訓練設定與曲線

訓練環境：[`training/Dockerfile.train`](../training/Dockerfile.train)（`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` + `transformers 4.49.0` + `peft 0.14.0` + `bitsandbytes 0.45.5` + `llama.cpp`）。  
訓練腳本：[`training/train_qlora.py`](../training/train_qlora.py)（Assistant-only loss masking，僅對助理回覆計算 loss）。

| 項目 | 數值 |
| --- | --- |
| 基礎模型 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 量化 / LoRA | 4-bit NF4（double quant, `bf16` compute），`r=16`, `lora_alpha=32`, `dropout=0.05` |
| 可訓練參數 | `18,464,768 / 1,562,179,072`（**`1.182%`**） |
| Epochs / LR | `3` epochs，cosine，`lr=2e-4`，`paged_adamw_8bit`，`max_seq_length=1024` |
| GPU / 峰值 VRAM | `NVIDIA GeForce RTX 4060 Laptop GPU` / **`4.92 GB`** |
| 訓練總耗時（含合併與轉 GGUF） | **`790.5 秒`**（約 13.2 分鐘） |
| 匯出 GGUF | `aftersales-qwen-1.5b-q8_0.gguf`（`q8_0`，**`1,570.3 MB`**） |

**Validation Loss 收斂曲線**：
- Pre-training（Epoch 0）：**`1.0133`**
- Epoch 1（`0.96`）：**`0.5235`**
- Epoch 2（`1.96`）：**`0.4076`**
- Epoch 3（`2.96`）：**`0.3744`**（**下降 63.1%**；最終 `train_loss = 0.4919`）

## 3. 微調前後評測對比（10 題未見過測試題）

由 [`training/eval_finetune.py`](../training/eval_finetune.py) 在相同 Ollama 環境與 RAG `v2` 檢索流程下，公平對比原廠 **`qwen2.5:1.5b`** 與微調後 **`aftersales-qwen:1.5b`**（產物：`training/results/finetune_benchmark.json`）：

| 指標 | Base (`qwen2.5:1.5b`) | Fine-tuned (`aftersales-qwen:1.5b`) | 差異 |
| :--- | :---: | :---: | :---: |
| Retrieval Hit Rate | 100.0% | 100.0% | +0.0% |
| **Answer Accuracy** | **50.0%** (`5/10`) | **90.0%** (`9/10`) | **+40.0%** |
| **Citation Faithfulness** | **0.0%** (`0/10`) | **90.0%** (`9/10`) | **+90.0%** |
| **Avg Latency** | **1,890 ms** | **1,617 ms** | **-273 ms** |

| 題號 | Base Acc | Base Faith | FT Acc | FT Faith | Base ms | FT ms |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Q01 | PASS | FAIL | PASS | PASS | 2302 | 2039 |
| Q02 | FAIL | FAIL | PASS | PASS | 1813 | 1200 |
| Q03 | PASS | FAIL | PASS | PASS | 2143 | 1838 |
| Q04 | PASS | FAIL | PASS | PASS | 1658 | 1248 |
| Q05 | FAIL | FAIL | PASS | PASS | 1264 | 1039 |
| Q06 | FAIL | FAIL | PASS | PASS | 730 | 1161 |
| Q07 | PASS | FAIL | PASS | PASS | 2924 | 2131 |
| Q08 | PASS | FAIL | PASS | PASS | 1418 | 1661 |
| Q09 | FAIL | FAIL | FAIL | FAIL | 2814 | 2221 |
| Q10 | FAIL | FAIL | PASS | PASS | 1829 | 1628 |

**剩餘失敗案例（`Q09`）**：微調後模型已正確回答「上傳照片 + 賣家負擔運費」，但編造了一個不存在的來源標籤 `[來源: return_process#瑕疵處理]`（應為 `exchange_warranty#瑕疵品換貨`），且未精準使用關鍵字「拍照」與「免運」。後續迭代可增加更多「瑕疵換貨＋拒絕虛構章節」的負樣本與 `exchange_warranty` 訓練權重。

## 4. 重現指令

```powershell
# 1. 產生 SFT 資料集
python training/build_dataset.py

# 2. 建置 CUDA 訓練映像檔並執行 4-bit QLoRA + 匯出 GGUF
docker compose stop ollama
docker build -f training/Dockerfile.train -t aftersales-qlora-trainer:latest training
docker run --rm --gpus all -v "d:\ecommerce-aftersales-agent\training:/workspace" -v "d:\ecommerce-aftersales-agent\training\hf_cache:/root/.cache/huggingface" -w /workspace aftersales-qlora-trainer:latest python train_qlora.py

# 3. 匯入 Ollama
docker compose up -d ollama
docker cp training/output/aftersales-qwen-1.5b-q8_0.gguf ecommerce-aftersales-agent-ollama-1:/tmp/import/aftersales-qwen-1.5b-q8_0.gguf
docker cp training/Modelfile ecommerce-aftersales-agent-ollama-1:/tmp/import/Modelfile
docker compose exec -T ollama ollama create aftersales-qwen:1.5b -f /tmp/import/Modelfile

# 4. 執行微調前後 10 題評測
python training/eval_finetune.py
```
