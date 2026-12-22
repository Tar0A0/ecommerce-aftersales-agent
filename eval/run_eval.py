from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.orchestrator import Orchestrator
from src.config import BASE_DIR, Settings
from src.models import ChatRequest
from src.rag.vector_store import VectorStore
from src.storage.state import StateStore

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CITATION_TAG_RE = re.compile(r"\[來源:\s*([^\]]+)\]")


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_answer_citations(answer: str) -> list[str]:
    refs: list[str] = []
    for raw in CITATION_TAG_RE.findall(answer):
        for part in re.split(r"[,，、;；\s]+", raw.strip()):
            cleaned = part.strip()
            if cleaned:
                refs.append(cleaned)
    return refs


def evaluate_case(
    case: dict[str, Any],
    answer: str,
    retrieved_refs: list[str],
) -> dict[str, Any]:
    expected_sources: list[str] = case["expected_sources"]
    required_groups: list[list[str]] = case["required_keyword_groups"]
    forbidden_keywords: list[str] = case.get("forbidden_keywords", [])

    retrieved_set = set(retrieved_refs)
    retrieval_hit = any(src in retrieved_set for src in expected_sources)

    normalized_answer = re.sub(r"\s+", "", answer)
    missing_groups: list[list[str]] = [
        group
        for group in required_groups
        if not any(re.sub(r"\s+", "", kw) in normalized_answer for kw in group)
    ]
    forbidden_hits: list[str] = [
        kw for kw in forbidden_keywords if re.sub(r"\s+", "", kw) in normalized_answer
    ]
    accurate = (len(missing_groups) == 0) and (len(forbidden_hits) == 0)

    cited_in_answer = extract_answer_citations(answer)
    faithful = (
        len(cited_in_answer) > 0
        and all(ref in retrieved_set for ref in cited_in_answer)
        and any(src in cited_in_answer for src in expected_sources)
    )

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_sources": expected_sources,
        "retrieved_refs": retrieved_refs,
        "cited_in_answer": cited_in_answer,
        "retrieval_hit": retrieval_hit,
        "accurate": accurate,
        "faithful": faithful,
        "missing_groups": missing_groups,
        "forbidden_hits": forbidden_hits,
        "answer": answer,
    }


def run_profile(
    profile: str,
    dataset: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if dataset is None:
        dataset = load_dataset()

    base_settings = Settings.from_env()
    case_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"eval_{profile}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = replace(
            base_settings,
            db_path=tmp_path / "eval.db",
            audit_log_path=tmp_path / "audit.jsonl",
            policies_dir=BASE_DIR / "data" / "policies",
            skills_dir=BASE_DIR / "skills",
        )
        store = StateStore(settings.db_path, settings.audit_log_path)
        vector_store = VectorStore(settings.policies_dir)
        orchestrator = Orchestrator(
            settings=settings,
            state_store=store,
            vector_store=vector_store,
        )

        for case in dataset:
            req = ChatRequest(
                message=case["question"],
                policy_profile=profile,  # type: ignore[arg-type]
                safety_guard=True,
            )
            resp = orchestrator.run(req)
            retrieved_refs = [f"{c.doc_id}#{c.section}" for c in resp.citations]
            case_results.append(evaluate_case(case, resp.answer, retrieved_refs))

    total = len(case_results) or 1
    retrieval_hit_rate = sum(1 for r in case_results if r["retrieval_hit"]) / total
    accuracy = sum(1 for r in case_results if r["accurate"]) / total
    citation_faithfulness = sum(1 for r in case_results if r["faithful"]) / total

    return {
        "profile": profile,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(case_results),
        "retrieval_hit_rate": round(retrieval_hit_rate, 4),
        "accuracy": round(accuracy, 4),
        "citation_faithfulness": round(citation_faithfulness, 4),
        "cases": case_results,
    }


def format_comparison_markdown(v1: dict[str, Any], v2: dict[str, Any]) -> str:
    def pct(val: float) -> str:
        return f"{val * 100:.1f}%"

    def delta(new: float, old: float) -> str:
        diff = (new - old) * 100
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.1f}%"

    lines = [
        "| 指標 (Metric) | Baseline (`v1`) | Improved (`v2`) | 差異 (Delta) |",
        "| :--- | :---: | :---: | :---: |",
        (
            f"| Retrieval Hit Rate | {pct(v1['retrieval_hit_rate'])} "
            f"| {pct(v2['retrieval_hit_rate'])} "
            f"| {delta(v2['retrieval_hit_rate'], v1['retrieval_hit_rate'])} |"
        ),
        (
            f"| Answer Accuracy | {pct(v1['accuracy'])} "
            f"| {pct(v2['accuracy'])} "
            f"| {delta(v2['accuracy'], v1['accuracy'])} |"
        ),
        (
            f"| Citation Faithfulness | {pct(v1['citation_faithfulness'])} "
            f"| {pct(v2['citation_faithfulness'])} "
            f"| {delta(v2['citation_faithfulness'], v1['citation_faithfulness'])} |"
        ),
        "",
        "| Case | v1 Hit | v1 Acc | v1 Faith | v2 Hit | v2 Acc | v2 Faith |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r1, r2 in zip(v1["cases"], v2["cases"]):
        mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
        lines.append(
            f"| {r1['id']} | {mark(r1['retrieval_hit'])} | {mark(r1['accurate'])} "
            f"| {mark(r1['faithful'])} | {mark(r2['retrieval_hit'])} "
            f"| {mark(r2['accurate'])} | {mark(r2['faithful'])} |"
        )
    return "\n".join(lines)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAG/Agent evaluation.")
    parser.add_argument("--profile", choices=["v1", "v2"], default="v2")
    parser.add_argument("--compare", action="store_true", help="Run v1 vs v2 and save reports.")
    parser.add_argument(
        "--assert-improved",
        action="store_true",
        help="Exit non-zero unless v2 strictly improves over v1 and accuracy >= 0.9.",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset()

    if args.compare or args.assert_improved:
        v1 = run_profile("v1", dataset)
        v2 = run_profile("v2", dataset)
        save_json(RESULTS_DIR / "baseline.json", v1)
        save_json(RESULTS_DIR / "improved.json", v2)
        print(format_comparison_markdown(v1, v2))

        if args.assert_improved:
            ok_acc = v2["accuracy"] > v1["accuracy"]
            ok_faith = v2["citation_faithfulness"] > v1["citation_faithfulness"]
            ok_floor = v2["accuracy"] >= 0.9
            if not (ok_acc and ok_faith and ok_floor):
                print(
                    "\n[ASSERT FAILED] "
                    f"v2.accuracy={v2['accuracy']:.3f} vs v1.accuracy={v1['accuracy']:.3f}, "
                    f"v2.citation_faithfulness={v2['citation_faithfulness']:.3f} vs "
                    f"v1.citation_faithfulness={v1['citation_faithfulness']:.3f}",
                    file=sys.stderr,
                )
                return 1
            print("\n[ASSERT PASSED] v2 improved over v1 and meets >= 90% accuracy.")
        return 0

    result = run_profile(args.profile, dataset)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
