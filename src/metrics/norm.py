def norm(scores: list[float]):
    low, high = min(scores), max(scores)
    return [round((s - low) / (high - low) * 5) for s in scores]
