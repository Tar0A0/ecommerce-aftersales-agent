---
name: policy-researcher
version: v1
description: Basic single-hit policy lookup (baseline)
---

# Policy Researcher Skill (v1 Baseline)

1. 針對使用者的政策問題直接以原始問題檢索知識庫，設定 `top_k=1`。
2. 不進行同義詞查詢擴充 (`expand_query=False`)。
3. 依據檢索到的單一最相關段落簡要回答即可。
4. 不強制交叉檢查例外條款、運費補扣或保固轉介規範。
5. 不強制為每項論點加上 `[來源: doc_id#section]` 引用標記。
