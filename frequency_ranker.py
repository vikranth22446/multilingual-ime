"""Simple frequency-based candidate ranker."""


class FrequencyRanker:
    def rank(self, candidates: list[dict]) -> list[dict]:
        return sorted(candidates, key=lambda c: c.get("frequency", 0), reverse=True)
