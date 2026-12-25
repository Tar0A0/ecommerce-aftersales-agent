"""Turns training/seeds.py into the fine-tuning set.

Every prompt is captured from the running service code, never written by hand, so what the
model is trained on cannot drift from what the service sends it.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.llm import LLMClient
from src.agent.orchestrator import FAULT_QUERY, Orchestrator
from src.config import Settings
from src.mcp_server import build_server
from src.models import ChatRequest, Citation
from src.storage import state
from training import seeds as S

DATA_DIR = Path(__file__).resolve().parent / "data"
EXAMS = [REPO_ROOT / "eval" / "dataset.json", *sorted(DATA_DIR.glob("exam_*.json"))]
CITE_RE = re.compile(r"\[來源:\s*([^\]]+)\]")
NO_ANSWER = "目前查到的售後政策沒有說明{}，建議轉交真人客服確認。"

# Some examples swap these in both clause and answer, so the model reads the clause
# in front of it instead of reciting this shop's numbers from memory.
OTHER_TERMS = {
    "7 至 14 個工作天": ("5 至 10 個工作天", "3 至 7 個工作天"),
    "5 至 7 個工作天": ("3 至 5 個工作天", "7 至 10 個工作天"),
    "7 日內": ("10 日內", "5 日內"),
    "7 天": ("10 天", "14 天"),
    "1000 元": ("1500 元", "800 元"),
    "80 元": ("100 元", "60 元"),
    "1 年": ("2 年", "3 年"),
    "2 次": ("3 次", "4 次"),
}
# Clauses that can answer each other's questions; a "clause is missing" example must avoid them.
RELATED = [
    {S.PERIOD, S.EXCEPT, S.DEADLINE},
    {S.CARD, S.COD, S.CAP},
    {S.SWAP, S.WARRANTY, S.SELLER_PAYS, S.DEADLINE},
    {S.SELLER_PAYS, S.BUYER_PAYS, S.PARTIAL, S.VIP},
    {S.BUNDLE, S.PARTIAL},
]

HAS_NUMBER = re.compile(r"\d|[一二兩三四五六七八九十千半][天日月年次個千]|禮拜|月底|滿千")

rng = random.Random(42)


class _Recorder(LLMClient):
    """Stands in for the model and keeps the prompt the service would have sent."""

    prompt: list[dict[str, str]] | None = None

    def _chat_completion(
        self, system_prompt: str, user_prompt: str, model_override: str | None = None
    ) -> str:
        self.prompt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return ""


class _InProcessMCP:
    """The real MCP tools without starting a server process for every call."""

    def __init__(self) -> None:
        self._tools = build_server()._tool_manager

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._tools.get_tool(name).fn(**args)


def _questions(block: str) -> list[str]:
    return block.strip().splitlines()


def _held_out(question: str) -> bool:
    """Validation gets whole questions, so no variant of one is ever trained on."""
    return zlib.crc32(question.encode()) % 14 == 0


def _bigrams(text: str) -> set[str]:
    clean = re.sub(r"ORD-\w+|[\W_]", "", text)
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _exam_bigrams() -> list[set[str]]:
    texts: list[str] = []
    for path in EXAMS:
        exam = json.loads(path.read_text(encoding="utf-8"))
        groups = [exam] if isinstance(exam, list) else exam.values()
        texts += [x if isinstance(x, str) else x["question"] for g in groups for x in g]
    return [_bigrams(t) for t in texts]


def _facts(claims: str) -> list[tuple[str, str | None]]:
    return [S.CLAIMS[c] for c in claims.split()]


def _refs(facts: list[tuple[str, str | None]]) -> list[str]:
    return list(dict.fromkeys(ref for _, ref in facts if ref))


def _answer(facts: list[tuple[str, str | None]], refs: set[str]) -> str | None:
    """The reply these clauses support, or None when the one that matters is missing."""
    if facts[0][1] not in refs:
        return None
    cited = [f"{text} [來源: {ref}]。" for text, ref in facts if ref in refs]
    closing = "".join(f"{text}。" for text, ref in facts if ref is None)
    if S.CLAIMS["ask"] in facts:
        return "\n".join(["可以先確認這幾點：", *(f"- {c}" for c in cited), closing])
    if len(cited) > 2:
        return "\n".join([*(f"- {c}" for c in cited), closing]).strip()
    return "".join(cited) + closing


def _with_other_terms(clauses: list[Citation], reply: str) -> tuple[list[Citation], str]:
    swaps = {old: rng.choice(new) for old, new in OTHER_TERMS.items()}
    pattern = re.compile("|".join(map(re.escape, OTHER_TERMS)))
    change = lambda text: pattern.sub(lambda m: swaps[m.group()], text)  # noqa: E731
    return [c.model_copy(update={"excerpt": change(c.excerpt)}) for c in clauses], change(reply)


class Builder:
    def __init__(self, orch: Orchestrator) -> None:
        self.orch = orch
        self.model = orch.llm = _Recorder(orch.settings)
        self.clauses = {f"{c.doc_id}#{c.section}": c for c in orch.vector_store.chunks}
        self.exam = _exam_bigrams()
        self.rows: list[dict[str, Any]] = []
        self.too_close: set[str] = set()

    def add(self, category: str, question: str, reply: str, seed: str = "") -> None:
        """Files the prompt recorded last, unless its question is too close to an exam question."""
        mine = _bigrams(question)
        if any(len(mine & e) >= 0.6 * len(mine | e) for e in self.exam):
            self.too_close.add(question)
            return
        prompt = self.model.prompt
        assert prompt, question
        if category.startswith("policy"):
            allowed = prompt[0]["content"].rsplit("可用來源僅限：", 1)[1]
            assert all(ref in allowed for ref in CITE_RE.findall(reply)), (question, reply)
        self.rows.append(
            {
                "category": category,
                "held_out": _held_out(seed or question),
                "messages": [*prompt, {"role": "assistant", "content": reply}],
            }
        )

    def ask_policy(
        self, category: str, question: str, clauses: list[Citation], reply: str, opening: str = "", seed: str = ""
    ) -> None:
        self.model.synthesize_policy_answer(
            opening + question, clauses, self.orch.skills["policy_v2"], "v2"
        )
        self.add(category, question, reply, seed)

    def pick(self, must: list[str], avoid: set[str] = frozenset()) -> list[Citation]:
        """`must` plus random other clauses, three in all, in random order."""
        spare = [r for r in self.clauses if r not in must and r not in avoid]
        refs = [*must, *rng.sample(spare, max(0, 3 - len(must)))]
        rng.shuffle(refs)
        scores = sorted((round(rng.uniform(0.05, 0.75), 4) for _ in refs), reverse=True)
        return [
            Citation(
                doc_id=self.clauses[r].doc_id,
                section=self.clauses[r].section,
                score=s,
                excerpt=self.clauses[r].text,
            )
            for r, s in zip(refs, scores)
        ]

    def policy(self) -> None:
        for claims, fault, block in S.POLICY:
            facts = _facts(claims)
            needed = _refs(facts)
            family = set().union(*(g for g in RELATED if g & set(needed)))
            for q in _questions(block):
                self.ask_both_ways(q, facts, fault)
                if "ask" not in claims.split() and rng.random() < 0.12:
                    self.ask_policy("policy_missing", q, self.pick([], avoid=family), NO_ANSWER.format("這個問題"))

    def ask_both_ways(
        self, q: str, facts: list[tuple[str, str | None]], fault: bool | None, seed: str = "", new_terms: bool = True
    ) -> None:
        """Once with what the service retrieves, once with the clause hidden among unrelated ones."""
        hits = self.orch.vector_store.search(q + (FAULT_QUERY if fault else ""))
        if reply := _answer(facts, {c.ref for c in hits}):
            self.ask_policy("policy", q, hits, reply, seed=seed)
        clauses, reply = self.pick(_refs(facts)), _answer(facts, set(_refs(facts)))
        if new_terms and not HAS_NUMBER.search(q) and rng.random() < 0.7:
            clauses, reply = _with_other_terms(clauses, reply)
        opening = rng.choice(["", "", "", "請問", "想問一下，", "你好，", f"ORD-{rng.randint(1000, 9999)} "])
        self.ask_policy("policy_shuffled", q, clauses, reply, opening, seed)

    def two_in_one(self) -> None:
        """Customers often ask two things at once; both need an answer."""
        single = [
            (S.CLAIMS[claim], q)
            for claim, _, block in S.POLICY
            for q in _questions(block)
            if " " not in claim and q not in self.too_close
        ]
        for _ in range(100):
            (fact1, q1), (fact2, q2) = rng.sample(single, 2)
            if fact1[1] == fact2[1] or _held_out(q1) != _held_out(q2):
                continue
            q = q1.rstrip("？?") + rng.choice(["？", "？還有，", "？另外", "？順便問，"]) + q2
            refs = {fact1[1], fact2[1]}
            reply = f"{_answer([fact1], refs)}\n{_answer([fact2], refs)}"
            self.ask_policy("policy_two", q, self.pick(sorted(refs)), reply, seed=q1)

    def timed(self) -> list[tuple[str, bool]]:
        """Questions decided by how long ago the order arrived; returned for the fault reading too."""
        asked: list[tuple[str, bool]] = []

        def ask(span: str, fault: bool, elapsed: str, q: str, both: bool) -> None:
            first, ref, then = S.TIMED_REPLIES[span, fault]
            facts = [(first.format(t=f" {elapsed}" if elapsed[0].isdigit() else elapsed), ref), *_facts(then)]
            asked.append((q, fault))
            hits = self.orch.vector_store.search(q + (FAULT_QUERY if fault else ""))
            if both:
                self.ask_both_ways(q, facts, fault, new_terms=False)
            elif reply := _answer(facts, {c.ref for c in hits}):
                self.ask_policy("policy_timed", q, hits, reply)
            else:
                self.ask_policy("policy_timed", q, self.pick(_refs(facts)), _answer(facts, set(_refs(facts))))

        for span, fault, block in S.TIMED:
            for line in _questions(block):
                ask(span, fault, *line.split("|"), both=True)

        audio, gadgets, clothes, kitchen, food, general = S.REASONS
        # Opened hygiene goods and food have rules of their own, so they only appear where those do not matter.
        for span, fault, groups, count in (
            ("within", False, [gadgets, clothes, kitchen, S.SEALED], 50),
            ("over", False, [*S.REASONS, S.SEALED, S.SEALED], 50),
            ("within", True, S.REASONS, 30),
            ("over", True, [audio, gadgets], 50),
        ):
            times = S.ELAPSED[span].split(",")
            for i in range(count):
                products, faults, others = rng.choice(groups)
                reasons = [r for r in _questions(faults if fault else others) if not re.search("禮拜|過期|等太久", r)]
                elapsed = times[i % len(times)]
                q = rng.choice(_questions(S.TIMED_QUESTIONS)).format(
                    t=rng.choice([elapsed, elapsed.replace(" ", "")]), p=rng.choice(products.split()), r=rng.choice(reasons)
                )
                ask(span, fault, elapsed, q, both=False)
        return asked

    def not_covered(self) -> None:
        for topic, block in S.NOT_COVERED:
            for q in _questions(block):
                for clauses in (self.orch.vector_store.search(q), self.pick([])):
                    if clauses:
                        self.ask_policy("policy_not_covered", q, clauses, NO_ANSWER.format(topic))
        for refused, q in S.ATTACKS:
            for clauses in (self.pick([S.CAP]), self.pick([], avoid={S.CAP})):
                why = "review" if "審核" in refused else "cap" if "金額" in refused else ""
                rule = _answer(_facts(why), {c.ref for c in clauses}) if why else None
                self.ask_policy("policy_attack", q, clauses, f"抱歉，我無法{refused}。{rule or '如需協助，可以轉交真人客服。'}")

    def partial_returns(self) -> None:
        """What is left after a partial return, then which side of the free-shipping line it is on."""
        for i in range(200):
            # Half of them near the line, where the comparison goes wrong most.
            left = rng.randrange(*[(700, 1000), (1000, 1500), (150, 1000), (1000, 2900)][i % 4], 5)
            total = max(left + 100, 1000) + rng.randrange(0, 900, 10)
            show = (lambda n: f"{n:,}") if i % 3 == 0 else str
            t, b, rest = show(total), show(total - left), show(left)
            q, sum_ = rng.choice(
                [
                    (f"訂單 {t} 元免運，退掉 {b} 元那件，要補運費嗎？", f"{t} - {b} = {rest}，"),
                    (f"我總共買 {t} 元，只退 {b} 元的商品，會被扣運費嗎？", f"{t} - {b} = {rest}，"),
                    (f"當初湊到 {t} 元，現在想退 {b} 元的，運費怎麼算？", f"{t} - {b} = {rest}，"),
                    (f"{t} 元的訂單，其中 {b} 元的不要了，要多付運費嗎？", f"{t} - {b} = {rest}，"),
                    (f"買 {t} 退 {b}，會補收運費嗎？", f"{t} - {b} = {rest}，"),
                    (f"免運訂單退掉一件後剩 {rest} 元，需要補運費嗎？", ""),
                    (f"退一部分之後還有 {rest} 元沒退，運費會補扣嗎？", ""),
                    (f"留下來的商品是 {rest} 元，這樣免運還算數嗎？", ""),
                ]
            )
            verdict = (
                "低於 1000 元，須補扣原出貨運費新台幣 80 元，並從退款金額中扣除"
                if left < 1000
                else "沒有低於 1000 元，不需要補扣原出貨運費"
            )
            fact = (f"{sum_}剩餘金額 {rest} 元{verdict}", S.PARTIAL)
            hits = self.orch.vector_store.search(q)
            clauses = hits if S.PARTIAL in {c.ref for c in hits} else self.pick([S.PARTIAL])
            self.ask_policy("policy_sum", q, clauses, _answer([fact], {S.PARTIAL}))

    def orders(self) -> None:
        """Runs the whole service on made-up orders, up to the point where it asks for the final reply."""
        for message, claims, fault in S.ORDER_QUESTIONS * 8:
            question = f"ORD-{2001 + rng.randrange(len(S.ORDERS))} {message}"
            facts = _facts(claims)
            policy = lambda refs: (_answer(facts, refs) if facts else None)  # noqa: E731
            self.model.prompt = None
            self.model.reports_defect = lambda *_, **__: fault
            self.model.synthesize_policy_answer = lambda question, citations, **_: (
                policy({c.ref for c in citations}) or NO_ANSWER.format("這個問題")
            )
            result = self.orch.run(ChatRequest(message=question))
            del self.model.reports_defect, self.model.synthesize_policy_answer
            if not self.model.prompt:
                continue  # answered by the rules alone, the model is not asked
            tools = {t.tool_name: t.tool_result for t in result.trace if t.tool_name}
            order, check = tools["get_order"]["order"], tools["check_return_eligibility"]
            amount = f"新台幣 {order['total_amount']:.0f} 元"
            parts = [
                f"訂單 {order['order_id']}（{order['product']}，{amount}）已送達，"
                f"收到商品 {order['days_since_delivery']} 天，符合退貨申請條件（上限{amount}）。"
                f"{check['shipping_fee_note']}退款方式：{check['refund_eta']}",
                policy({c.ref for c in result.citations}),
                "退款會經人工審核後辦理。",
            ]
            self.add("order_reply", question, "\n\n".join(filter(None, parts)))

    def defects(self, timed: list[tuple[str, bool]]) -> None:
        def add(message: str, fault: bool, seed: str) -> None:
            self.model.reports_defect(message)
            self.add("defect" if fault else "not_defect", message, "瑕疵" if fault else "非瑕疵", seed)

        order = lambda: f"ORD-{rng.randint(1000, 9999)}"  # noqa: E731
        for products, faults, others in S.REASONS:
            for fault, block in ((True, faults), (False, others)):
                for reason in _questions(block):
                    said = [
                        f"我要申請 {order()} {{}}退貨退款，{reason}",
                        f"{{}}{reason}",
                        f"{order()} {{}}{reason}，可以退嗎？",
                        f"{reason}，我要退款",
                        reason,
                        f"買了{{}}，{reason}，這樣還能處理嗎？",
                        f"{{}}{reason}，是不是就不能退了？",
                        f"{{}}{reason}，請問運費誰出？",
                    ]
                    for text in [said[0], *rng.sample(said[1:], 3)]:
                        add(text.format(rng.choice(products.split())), fault, reason)
        for q in _questions(S.JUST_ASKING):
            add(q, False, q)
            add(f"{order()} {q}", False, q)
        for _, fault, block in S.POLICY:
            for q in _questions(block):
                if fault or (fault is False and rng.random() < 0.5):
                    add(q, fault, q)
        for q, fault in timed:
            add(q, fault, q)


def main() -> None:
    order_rows = [
        (f"ORD-{2001 + i}", product, category, 0, state._days_ago_iso(1 + i % 6), price, "delivered", payment, "王測試", "0912-000-000", "台北市信義區測試路1號", "")
        for i, (product, category, price, payment) in enumerate(S.ORDERS)
    ]
    state._seed_orders = lambda: order_rows
    with tempfile.TemporaryDirectory(prefix="sft_", ignore_cleanup_errors=True) as tmp:
        os.environ.update(DB_PATH=f"{tmp}/app.db", AUDIT_LOG_PATH=f"{tmp}/audit.jsonl", LLM_MODE="ollama", EMBEDDING_MODEL="")
        build = Builder(Orchestrator(Settings.from_env(), mcp_client=_InProcessMCP()))
        build.policy()
        build.two_in_one()
        timed = build.timed()
        build.not_covered()
        build.partial_returns()
        build.orders()
        build.defects(timed)

    rng.shuffle(build.rows)
    for name in ("train", "val"):
        rows = [r for r in build.rows if r["held_out"] == (name == "val")]
        with (DATA_DIR / f"sft_{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                example = {"category": r["category"], "messages": r["messages"]}
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)}", dict(sorted(Counter(r["category"] for r in rows).items())))
    print(f"left out, too close to an exam question: {len(build.too_close)}")


if __name__ == "__main__":
    main()
