"""Measure retrieval quality: for each question, is the right file in the top-k results?

    python evaluate.py               # uses eval_questions.json and docs/
    python evaluate.py --k 1 3 5

Reports hit@k (share of questions whose answer file appears in the top k) and
MRR (mean reciprocal rank: 1.0 means the right file is always ranked first).
"""
import argparse
import json

from rag_agent import BM25Index, load_documents


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="docs")
    p.add_argument("--questions", default="eval_questions.json")
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    args = p.parse_args()

    index = BM25Index(load_documents(args.docs))
    cases = json.loads(open(args.questions, encoding="utf-8").read())
    max_k = max(args.k)
    hits = {k: 0 for k in args.k}
    rr_total = 0.0

    for case in cases:
        ranked = [c.source for c, _ in index.search(case["question"], max_k)]
        rank = ranked.index(case["source"]) + 1 if case["source"] in ranked else None
        rr_total += 1 / rank if rank else 0
        for k in args.k:
            hits[k] += bool(rank and rank <= k)
        print(f"{'✓' if rank == 1 else ('~' if rank else '✗')} rank={rank}  {case['question']}")

    n = len(cases)
    print("\n" + "  ".join(f"hit@{k}={hits[k] / n:.2f}" for k in args.k) + f"  MRR={rr_total / n:.2f}  (n={n})")


if __name__ == "__main__":
    main()
