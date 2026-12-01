import json
import sys
from datetime import datetime
from pathlib import Path

from backend.app.retrieval.search import search_chunks

KS = (3, 5, 10)


def is_relevant(chunk: dict, question: dict) -> bool:
    return (
        question["expected_source"].lower() in chunk["document"].lower()
        and chunk["page"] in question["expected_pages"]
    )


def evaluate(path: str = "evaluation/questions.json", label: str = "baseline") -> None:
    all_questions = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [q for q in all_questions if q.get("expected_source")]
    skipped = len(all_questions) - len(questions)

    for q in questions:
        if not q["expected_pages"]:
            raise SystemExit(f"Fill expected_pages for: {q['question']}")

    recall_hits = {k: 0 for k in KS}
    reciprocal_ranks = []
    details = []

    for q in questions:
        results = search_chunks(q["question"], top_k=max(KS))
        rank = next((i for i, c in enumerate(results, start=1) if is_relevant(c, q)), None)

        for k in KS:
            if rank is not None and rank <= k:
                recall_hits[k] += 1
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        details.append({"question": q["question"], "rank": rank})
        print(f"rank {rank if rank else '-':>2}  {q['question']}")

    n = len(questions)
    summary = {f"recall@{k}": round(recall_hits[k] / n, 3) for k in KS}
    summary["mrr"] = round(sum(reciprocal_ranks) / n, 3)

    print(f"\n{n} questions evaluated ({skipped} out-of-scope skipped)")
    for key, value in summary.items():
        print(f"{key}: {value}")

    out_dir = Path("evaluation/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{label}.json"
    out_file.write_text(
        json.dumps(
            {"label": label, "date": datetime.now().isoformat(timespec="seconds"), "summary": summary, "details": details},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    evaluate(label=sys.argv[1] if len(sys.argv) > 1 else "baseline")