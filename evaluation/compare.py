import json
import time
from datetime import datetime
from pathlib import Path

from backend.app.retrieval.search import search_chunks
from evaluation.evaluate import is_relevant

KS = (3, 5, 10)

CONFIGS = [
    {"name": "vector only", "mode": "vector"},
    {"name": "hybrid w=1.0", "mode": "hybrid", "keyword_weight": 1.0, "rank_norm": 0},
    {"name": "rerank pool=20", "mode": "rerank", "pool": 20},
    {"name": "rerank pool=30", "mode": "rerank", "pool": 30},
    {"name": "hybrid+rerank pool=20", "mode": "hybrid_rerank", "pool": 20},
    {"name": "hybrid+rerank pool=30", "mode": "hybrid_rerank", "pool": 30},
]


def run(config: dict, questions: list[dict]) -> dict:
    params = {k: v for k, v in config.items() if k != "name"}
    hits = {k: 0 for k in KS}
    reciprocal = []
    started = time.perf_counter()
    for q in questions:
        results = search_chunks(q["question"], top_k=max(KS), **params)
        rank = next((i for i, c in enumerate(results, start=1) if is_relevant(c, q)), None)
        for k in KS:
            if rank is not None and rank <= k:
                hits[k] += 1
        reciprocal.append(1 / rank if rank else 0.0)
    n = len(questions)
    summary = {f"recall@{k}": round(hits[k] / n, 3) for k in KS}
    summary["mrr"] = round(sum(reciprocal) / n, 3)
    summary["sec_per_query"] = round((time.perf_counter() - started) / n, 2)
    return summary


def main(path: str = "evaluation/questions.json") -> None:
    questions = [q for q in json.loads(Path(path).read_text(encoding="utf-8")) if q.get("expected_source")]

    # Load the embedding model and the reranker before timing anything.
    search_chunks("warm-up", top_k=1, mode="rerank")

    rows = []
    print(f"{'configuration':<24} {'R@3':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6} {'s/query':>8}")
    for config in CONFIGS:
        s = run(config, questions)
        rows.append({"config": config, "summary": s})
        print(
            f"{config['name']:<24} {s['recall@3']:>6} {s['recall@5']:>6} "
            f"{s['recall@10']:>6} {s['mrr']:>6} {s['sec_per_query']:>8}"
        )

    out_file = Path("evaluation/results/comparison.json")
    out_file.write_text(
        json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()