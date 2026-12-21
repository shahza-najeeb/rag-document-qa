"""Retrieval evaluation basics: did we fetch the right chunks?

Given labelled questions (question -> relevant document titles), measure:
- Recall@k: fraction of relevant docs found in the top k
- Precision@k: fraction of top k that are relevant
- MRR: mean reciprocal rank of the first relevant result
"""


def evaluate(retrieved_titles: list[list[str]], relevant_titles: list[set[str]], k: int = 4) -> dict:
    if not retrieved_titles:
        return {"questions": 0, "recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0}
    recalls, precisions, reciprocal_ranks = [], [], []
    for retrieved, relevant in zip(retrieved_titles, relevant_titles):
        top = retrieved[:k]
        found = [t for t in top if t in relevant]
        recalls.append(len(set(found)) / len(relevant) if relevant else 0.0)
        precisions.append(len(found) / len(top) if top else 0.0)
        rank = next((i + 1 for i, t in enumerate(top) if t in relevant), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    n = len(retrieved_titles)
    return {
        "questions": n,
        "recall_at_k": round(sum(recalls) / n, 4),
        "precision_at_k": round(sum(precisions) / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
    }
