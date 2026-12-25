"""Compares two Ollama models on the official questions and on three exams kept out of training."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_eval import DATASET_PATH, evaluate_case
from src.agent.orchestrator import Orchestrator
from src.config import Settings
from src.models import ChatRequest

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EXAMS = {
    "official": DATASET_PATH,
    "colloquial": DATA_DIR / "exam_colloquial.json",
    "numbers": DATA_DIR / "check_numbers.json",
    "blind": DATA_DIR / "exam_blind.json",
}


def _run_exam(orch: Orchestrator, exam: Any) -> dict[str, Any]:
    questions = exam if isinstance(exam, list) else exam["policy"]
    cases: list[dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        resp = orch.run(ChatRequest(message=item["question"], policy_profile="v2", safety_guard=True))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        graded = evaluate_case(item, resp.answer, [c.ref for c in resp.citations])
        cases.append({**graded, "latency_ms": latency_ms})

    # A question only counts where it has something to check against.
    worded = [c for c, q in zip(cases, questions) if q["required_keyword_groups"]]
    sourced = [c for c in cases if c["expected_sources"]]
    scores = {
        "找到正確條款": [c["retrieval_hit"] for c in sourced],
        "答案正確": [c["accurate"] for c in worded],
        "引用正確": [c["faithful"] for c in sourced],
    }
    readings: dict[str, bool | None] = {}
    if isinstance(exam, dict):
        readings = {m: orch.llm.reports_defect(m) for m in exam["defect"] + exam["not_defect"]}
        scores["認出商品有問題"] = [readings[m] is True for m in exam["defect"]]
        scores["不誤判正常商品"] = [readings[m] is False for m in exam["not_defect"]]
    return {
        "scores": {k: [sum(v), len(v)] for k, v in scores.items() if v},
        "avg_latency_ms": round(sum(c["latency_ms"] for c in cases) / len(cases), 1),
        "cases": cases,
        "defect_readings": readings,
    }


def evaluate_model(model_name: str, base_url: str, exams: list[str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ft_eval_", ignore_cleanup_errors=True) as tmp:
        settings = replace(
            Settings.from_env(),
            llm_mode="ollama",
            llm_base_url=base_url,
            llm_api_key="",
            llm_model=model_name,
            db_path=Path(tmp) / "eval.db",
            audit_log_path=Path(tmp) / "audit.jsonl",
        )
        orch = Orchestrator(settings)
        # Load the model first, so its start-up time is not counted; fail here if it is unreachable.
        orch.llm._chat_completion("你是客服。", "請回「ok」。")
        return {
            name: _run_exam(orch, json.loads(EXAMS[name].read_text(encoding="utf-8")))
            for name in exams
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", nargs="?", default="qwen2.5:1.5b")
    parser.add_argument("after", nargs="?", default="aftersales-qwen:1.5b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--exams", nargs="+", choices=EXAMS, default=list(EXAMS))
    args = parser.parse_args()

    models = [args.before, args.after]
    report = {m: evaluate_model(m, args.base_url, args.exams) for m in models}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / ("_vs_".join(m.replace(":", "-") for m in models) + ".json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"| 題組 | 指標 | `{models[0]}` | `{models[1]}` |\n| :--- | :--- | :---: | :---: |")
    for exam in args.exams:
        before, after = (report[m][exam] for m in models)
        for key, (right, total) in before["scores"].items():
            print(f"| {exam} | {key} | {right}/{total} | {after['scores'][key][0]}/{total} |")
        print(f"| {exam} | 平均回應時間 | {before['avg_latency_ms']:.0f} ms | {after['avg_latency_ms']:.0f} ms |")
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
