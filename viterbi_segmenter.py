"""
Viterbi-based pinyin segmenter for Chinese IME.

Instead of greedy longest-match, this builds a DAG of all valid syllable
segmentations and uses dynamic programming (Viterbi) to find the
highest-probability path through a character lattice.

Architecture follows Google Pinyin patent (US7478033B2) and libpinyin:
  1. Build syllable DAG from input pinyin
  2. Build reverse DAG for efficient DP traversal
  3. Beam search over (syllable × character) lattice
  4. Score paths using emission (char freq) + transition (bigram LM)

Old approach: enumerate all paths via DFS, score each independently.
  - O(exponential) paths in worst case, capped at 30
  - Redundant work: paths sharing a prefix recompute the same scores

DP approach: walk positions left-to-right, keep top-k states per position.
  - O(n × max_syl_len × beam_width × chars_per_syl) — linear in input length
  - No redundant computation: each position scored once
  - Bigram transitions integrated directly into the search
"""

import math


class ViterbiSegmenter:
    def __init__(self, pinyin_to_hanzi: dict, syllables: list[str],
                 phrases: dict, ngram_model=None):
        self.pinyin_to_hanzi = pinyin_to_hanzi
        self.syllables_set = set(syllables)
        self.phrases = phrases
        self.ngram_model = ngram_model

        self.max_syl_len = max(len(s) for s in self.syllables_set) if self.syllables_set else 0

    def build_syllable_dag(self, pinyin: str) -> dict[int, list[int]]:
        """Build a DAG of all valid syllable segmentations.

        Returns dict mapping position i -> [list of end positions j]
        where pinyin[i:j] is a valid syllable.
        """
        text = pinyin.lower()
        n = len(text)
        dag = {i: [] for i in range(n + 1)}

        for i in range(n):
            for j in range(i + 1, min(i + self.max_syl_len + 1, n + 1)):
                if text[i:j] in self.syllables_set:
                    dag[i].append(j)

        return dag

    def enumerate_segmentations(self, pinyin: str, limit: int = 20) -> list[list[str]]:
        """Return all valid syllable segmentations of the pinyin string."""
        dag = self.build_syllable_dag(pinyin)
        text = pinyin.lower()
        n = len(text)

        results = []

        def dfs(pos: int, path: list[str]):
            if len(results) >= limit:
                return
            if pos == n:
                results.append(path[:])
                return
            for end in dag[pos]:
                path.append(text[pos:end])
                dfs(end, path)
                path.pop()

        dfs(0, [])
        return results

    def viterbi_segment(self, pinyin: str, top_k: int = 5) -> list[dict]:
        """Find the best character sequences via beam search DP over the DAG.

        Instead of enumerating all paths and scoring each independently,
        walks positions left-to-right and keeps top-k states at each position.
        Bigram transitions are scored during the search, not after.

        Returns list of candidates: [{text, frequency, syllables}, ...]
        """
        text = pinyin.lower()
        n = len(text)
        if n == 0:
            return []

        dag = self.build_syllable_dag(text)

        candidates = []

        # Exact phrase match — O(1) lookup, highest priority
        if text in self.phrases:
            p = self.phrases[text]
            candidates.append({
                "text": p["hanzi"],
                "frequency": p["frequency"] * 10,
                "syllables": None,
            })

        # Build reverse DAG: for each position j, which positions i have edges to j?
        reverse = [[] for _ in range(n + 1)]
        for i in range(n):
            for j in dag[i]:
                reverse[j].append(i)

        # DP beam search over the character lattice
        #
        # State at each position: (score, hanzi_string, syllable_list)
        #   score = sum of log(char_freq + 1) + bigram_transitions - seg_penalties
        #
        # At each position j, for each reverse edge i→j:
        #   syllable = text[i:j]
        #   For each candidate character for that syllable:
        #     new_score = prev_score + emission + transition - penalty
        #
        # Beam width limits states kept per position.

        BEAM = top_k * 3
        CHARS_PER_SYL = 3
        LOG2 = math.log(2)
        has_bigrams = self.ngram_model and self.ngram_model.has_bigrams

        # beam[j] = [(score, chars, syllables), ...]
        beam = [[] for _ in range(n + 1)]
        # Start with LOG2 offset so first syllable has no penalty
        # (penalty is -LOG2 per syllable, offset cancels the first one)
        beam[0] = [(LOG2, "", [])]

        for j in range(1, n + 1):
            entries = []
            for i in reverse[j]:
                syl = text[i:j]
                if syl not in self.pinyin_to_hanzi:
                    continue

                top_chars = sorted(
                    self.pinyin_to_hanzi[syl],
                    key=lambda c: c["frequency"], reverse=True
                )[:CHARS_PER_SYL]

                for prev_score, prev_chars, prev_syls in beam[i]:
                    for cc in top_chars:
                        char = cc["hanzi"]
                        emission = math.log(cc["frequency"] + 1)

                        transition = 0.0
                        if has_bigrams and prev_chars:
                            transition = math.log(
                                self.ngram_model.bigram_score(char, prev_chars[-1]) + 1e-20
                            )

                        score = prev_score + emission + transition - LOG2
                        entries.append((score, prev_chars + char, prev_syls + [syl]))

            entries.sort(reverse=True)
            beam[j] = entries[:BEAM]

        if not beam[n]:
            return candidates  # no complete path, return phrase matches only

        # Convert beam results to candidates
        for score, chars, syls in beam[n]:
            # Check if this syllable sequence matches a known phrase
            joined = "".join(syls)
            if joined in self.phrases:
                p = self.phrases[joined]
                if not any(c["text"] == p["hanzi"] for c in candidates):
                    boost = 10 if joined == text else 5
                    candidates.append({
                        "text": p["hanzi"],
                        "frequency": p["frequency"] * boost,
                        "syllables": syls,
                    })

            # Convert log-score to frequency-like value for ranking
            # Average per-syllable score keeps values in a stable range
            n_syls = len(syls)
            avg_score = score / n_syls if n_syls else 0
            freq = int(math.exp(avg_score))

            candidates.append({
                "text": chars,
                "frequency": freq,
                "syllables": syls,
            })

        # Deduplicate and sort
        seen = set()
        unique = []
        for c in candidates:
            if c["text"] not in seen:
                seen.add(c["text"])
                unique.append(c)

        unique.sort(key=lambda c: c.get("frequency", 0), reverse=True)
        return unique[:top_k * 2]

    def _path_exists(self, dag: dict[int, list[int]], target: int) -> bool:
        """Check if any path exists from 0 to target in the DAG."""
        reachable = {0}
        stack = [0]
        while stack:
            pos = stack.pop()
            for end in dag.get(pos, []):
                if end == target:
                    return True
                if end not in reachable:
                    reachable.add(end)
                    stack.append(end)
        return False
