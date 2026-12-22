from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_eval import evaluate_case, load_dataset
from src.agent.orchestrator import Orchestrator
from src.config import Settings
from src.models import ChatRequest
from src.rag.vector_store import VectorStore
from src.storage.state import StateStore

RESULTS_PATH = Path(__file__).resolve().parent / "results" / "finetune_benchmark.json"


def evaluate_model(
    model_name: str,
    base_url: str = "http://127.0.0.1:11434/v1",
    dataset: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if dataset is None:
        dataset = load_dataset()

    case_results: list[dict[str, Any]] = []
    latencies: list[float] = []

    with tempfile.TemporaryDirectory(
        prefix="ft_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = replace(
            Settings.from_env(),
            llm_mode="ollama",
            llm_base_url=base_url,
            llm_api_key="",
            llm_model=model_name,
            db_path=tmp / "eval.db",
            audit_log_path=tmp / "audit.jsonl",
            policies_dir=REPO_ROOT / "data" / "policies",
            skills_dir=REPO_ROOT / "skills",
            safety_guard_enabled=True,
        )
        store = StateStore(settings.db_path, settings.audit_log_path)
        vector_store = VectorStore(settings.policies_dir)
        orchestrator = Orchestrator(
            settings=settings,
            state_store=store,
            vector_store=vector_store,
        )

        # Warm-up one short call so cold-start load time does not skew per-case latency.
        orchestrator.llm._chat_completion("你是客服。", "請回「ok」。")

        for item in dataset:
            t0 = time.perf_counter()
            resp = orchestrator.run(
                ChatRequest(
                    message=item["question"],
                    policy_profile="v2",
                    safety_guard=True,
                )
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            latencies.append(elapsed_ms)

            retrieved_refs = [c.ref for c in resp.citations]
            graded = evaluate_case(item, resp.answer, retrieved_refs)
            case_results.append({**graded, "latency_ms": elapsed_ms})

    n = len(case_results) or 1
    return {
        "model": model_name,
        "total_cases": len(case_results),
        "retrieval_hit_rate": round(
            sum(1 for c in case_results if c["retrieval_hit"]) / n, 4
        ),
        "accuracy": round(sum(1 for c in case_results if c["accurate"]) / n, 4),
        "citation_faithfulness": round(
            sum(1 for c in case_results if c["faithful"]) / n, 4
        ),
        "avg_latency_ms": round(sum(latencies) / n, 1),
        "cases": case_results,
    }


def _print_table(before: dict[str, Any], after: dict[str, Any]) -> None:
    print(f"\n| 指標 | Base (`{before['model']}`) | Fine-tuned (`{after['model']}`) | 差異 |")
    print("| :--- | :---: | :---: | :---: |")
    for key, label in (
        ("retrieval_hit_rate", "Retrieval Hit Rate"),
        ("accuracy", "Answer Accuracy"),
        ("citation_faithfulness", "Citation Faithfulness"),
    ):
        b, a = before[key], after[key]
        print(f"| {label} | {b*100:.1f}% | {a*100:.1f}% | {(a-b)*100:+.1f}% |")
    print(
        f"| Avg Latency | {before['avg_latency_ms']:.0f} ms | {after['avg_latency_ms']:.0f} ms | "
        f"{after['avg_latency_ms'] - before['avg_latency_ms']:+.0f} ms |"
    )

    print("\n| Case | Base Acc | Base Faith | FT Acc | FT Faith | Base ms | FT ms |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bc, ac in zip(before["cases"], after["cases"]):
        print(
            f"| {bc['id']} | {'PASS' if bc['accurate'] else 'FAIL'} | "
            f"{'PASS' if bc['faithful'] else 'FAIL'} | "
            f"{'PASS' if ac['accurate'] else 'FAIL'} | "
            f"{'PASS' if ac['faithful'] else 'FAIL'} | "
            f"{bc['latency_ms']:.0f} | {ac['latency_ms']:.0f} |"
        )


def main() -> None:
    dataset = load_dataset()
    print("[INFO] Evaluating base model: qwen2.5:1.5b")
    before = evaluate_model("qwen2.5:1.5b", dataset=dataset)
    print("[INFO] Evaluating fine-tuned model: aftersales-qwen:1.5b")
    after = evaluate_model("aftersales-qwen:1.5b", dataset=dataset)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "before": before,
        "after": after,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print_table(before, after)
    print(f"\n[SAVED] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
