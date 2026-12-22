# 自我改進循環報告（S3：v1 vs v2）

本報告記錄 RAG 政策檢索與 `PolicyWorker` Skill 從 Baseline（`v1`）迭代至 Improved（`v2`）的失敗案例分析、關鍵修改與重現方式。

## 1. Baseline（v1）失敗案例分析

在 10 題售後政策評測集（`eval/dataset.json`）中，檢視 `skills/policy-researcher/SKILL.v1.md`（`v1`）的系統性缺陷：

1. **單一文件截斷（`top_k=1`）**：複合問題（如個人衛生用品「未開封 vs 已拆封」、滿額免運部分退貨運費計算）常需跨段落或跨條款檢索，僅取第 1 筆容易漏掉關鍵例外與金額條件。
2. **缺乏同義詞查詢擴展（No Query Expansion）**：口語問法（如「壞掉了」「寄錯」「超商取貨」「湊免運」）與政策文件正式術語之間存在落差，導致檢索命中率偏低。
3. **缺少例外 / 費用 / 保固交叉檢核**：Baseline 僅輸出最接近片段，未主動提醒運費負擔、滿額補扣 80 元、超過 7 天轉原廠保固等例外規則。
4. **缺乏嚴格來源引用格式**：未強制每項陳述附上 `[來源: doc_id#section]`，導致 Citation Faithfulness 低落，不利人工查核與防止幻覺。

## 2. `SKILL.v1.md` vs `SKILL.md` Diff 摘要

| 維度 | Baseline (`SKILL.v1.md` / `v1`) | Improved (`SKILL.md` / `v2`) |
| --- | --- | --- |
| **檢索筆數 (`top_k`)** | `top_k = 1` | `top_k = 3` |
| **查詢擴展** | 關閉（直接使用原始問題檢索） | 開啟（同義詞與口語 → 政策術語擴展） |
| **條款交叉檢核** | 無（僅回傳單一片段摘要） | 強制核對例外、運費歸屬、保固轉介等條件 |
| **引用格式規範** | 無強制格式 | 強制每項主張標註 `[來源: doc_id#section]` |

## 3. 評測前後對比（Before / After）

以下數值由 `.venv\Scripts\python -m eval.run_eval --compare --assert-improved` 實測產生（產物：`eval/results/baseline.json`、`eval/results/improved.json`）：

| 指標 | Baseline (`v1`) | Improved (`v2`) | 變化 | 門檻要求 |
| --- | :---: | :---: | :---: | :---: |
| `retrieval_hit_rate` | **100.0%** | **100.0%** | +0.0% | 維持高命中 |
| `accuracy` | **90.0%** (`9/10`，`Q03` 失敗) | **100.0%** (`10/10`) | **+10.0%** | `v2 > v1` 且 `v2 >= 0.90` |
| `citation_faithfulness` | **0.0%** (`0/10`) | **100.0%** (`10/10`) | **+100.0%** | `v2 > v1` |

**關鍵失敗案例修正（`Q03`）**：
- **問題**：入耳式耳機這類個人衛生用品，未開封與已拆封的退貨規定有什麼差別？
- **v1 失敗原因**：`SKILL.v1.md` 未強制交叉核對例外條件與引用格式，回覆遺漏「未開封可退」與「已拆封不可退」的完整對照，且全數 10 題皆未輸出 `[來源: doc_id#section]` 標籤（Faithfulness `0.0%`）。
- **v2 改善**：升級 `SKILL.md` 為 `top_k=3`、開啟同義詞查詢擴展、強制交叉核對例外／運費／保固條款，並強制每項陳述附上 `[來源: doc_id#section]`，`Q03` 與其餘 9 題皆全數通過（Accuracy `100.0%`、Faithfulness `100.0%`）。

## 4. 重現指令

```powershell
# 本機執行 v1 vs v2 比較並斷言效能提升（若未達標則以非零 exit code 失敗）
.\.venv\Scripts\python.exe -m eval.run_eval --compare --assert-improved
```

執行後將自動產出：
- `eval/results/baseline.json`
- `eval/results/improved.json`
- 終端機 Markdown 比較表（並於 GitHub Actions CI 作為 `eval-and-security-results` Artifact 上傳）。
