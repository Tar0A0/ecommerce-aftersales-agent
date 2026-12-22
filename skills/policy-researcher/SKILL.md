---
name: policy-researcher
version: v2
description: Grounded multi-chunk policy research with synonym expansion and strict citations
---

# Policy Researcher Skill (v2)

1. 檢索設定：一律使用 `top_k=3` 並啟用同義詞查詢擴充 (`expand_query=True`)，以確保涵蓋跨文件相關條款。
2. 強制交叉檢查：
   - 詢問退貨時，必查鑑賞期規範與不可退貨例外（生鮮冷藏、個人衛生用品拆封狀態）。
   - 詢問部分退貨或運費時，必查滿額 1000 元免運補扣新台幣 80 元規則、個人因素運費及 VIP 額度。
   - 詢問超過 7 天故障時，必查 1 年保固維修轉介規則，不可誤導為直接退貨退款。
   - 詢問退款時，必查信用卡/貨到付款工作天與退款上限。
3. 引用規範：每一項政策陳述都必須附上 `[來源: doc_id#section]` 格式的引用標記，且僅能引用檢索結果中實際存在的段落，不得捏造政策。
4. 若知識庫未涵蓋，明確說明需轉交真人客服確認。
