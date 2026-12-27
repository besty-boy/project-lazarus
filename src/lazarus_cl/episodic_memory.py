"""Tier 2a: Hippocampal Episodic Memory Buffer with Surprise-Weighted Replay.

Stores high-surprise experiences captured during the Wake phase, supports hybrid
content-addressable retrieval (semantic cosine similarity + recency + surprise),
and provides task-balanced replay batches for offline Sleep consolidation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _hashed_bow_embedding(text: str, dim: int = 128) -> np.ndarray:
    """Fast, dependency-free deterministic bag-of-n-grams embedding (normalized)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [tok.strip(".,!?;:()[]{}\"'").lower() for tok in text.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return vec
    # Unigrams + bigrams for better semantic specificity
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass
class Episode:
    """A single episodic memory record captured during Wake."""

    episode_id: str
    prompt: str
    response: str
    raw_fact: str
    task_id: str = "general"
    surprise: float = 0.0
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    consolidated: bool = False
    embedding: List[float] = field(default_factory=list)

    @property
    def training_text(self) -> str:
        """Canonical QA training string for Sleep consolidation."""
        return f"Q: {self.prompt.strip()} A: {self.response.strip()}"


class EpisodicMemoryBuffer:
    """Content-addressable episodic buffer with surprise prioritization and persistence."""

    def __init__(self, capacity: int = 1000, embed_dim: int = 128) -> None:
        self.capacity = capacity
        self.embed_dim = embed_dim
        self.episodes: List[Episode] = []
        self._counter = 0

    def __len__(self) -> int:
        return len(self.episodes)

    def add(
        self,
        prompt: str,
        response: str,
        raw_fact: str = "",
        task_id: str = "general",
        surprise: float = 1.0,
        embedding: Optional[Sequence[float]] = None,
    ) -> Episode:
        """Store a new episode; evict lowest-priority consolidated episode if full."""
        self._counter += 1
        ep_id = f"ep_{self._counter:06d}"
        text_for_embed = f"{prompt} {response} {raw_fact}".strip()
        if embedding is None:
            vec = _hashed_bow_embedding(text_for_embed, dim=self.embed_dim).tolist()
        else:
            vec = [float(x) for x in embedding]

        ep = Episode(
            episode_id=ep_id,
            prompt=prompt.strip(),
            response=response.strip(),
            raw_fact=(raw_fact or f"{prompt} -> {response}").strip(),
            task_id=task_id,
            surprise=float(surprise),
            embedding=vec,
        )
        self.episodes.append(ep)
        self._evict_if_needed()
        return ep

    def _evict_if_needed(self) -> None:
        """Evict the least valuable episode when exceeding capacity."""
        while len(self.episodes) > self.capacity:
            # Prefer evicting already-consolidated, low-surprise, rarely-accessed episodes
            def priority(ep: Episode) -> Tuple[int, float]:
                unconsolidated_bonus = 1 if not ep.consolidated else 0
                score = ep.surprise + 0.25 * math.log1p(ep.access_count)
                return (unconsolidated_bonus, score)

            victim_idx = min(range(len(self.episodes)), key=lambda i: priority(self.episodes[i]))
            self.episodes.pop(victim_idx)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Episode, float]]:
        """Retrieve top-k episodes via hybrid cosine similarity + surprise boost."""
        if not self.episodes or top_k <= 0:
            return []
        q_vec = _hashed_bow_embedding(query, dim=self.embed_dim)
        scored: List[Tuple[Episode, float]] = []
        now = time.time()
        for ep in self.episodes:
            e_vec = np.asarray(ep.embedding, dtype=np.float32)
            sim = float(np.dot(q_vec, e_vec))
            age_hours = max(0.0, (now - ep.timestamp) / 3600.0)
            recency = 1.0 / (1.0 + 0.05 * age_hours)
            score = 0.75 * sim + 0.15 * min(ep.surprise / 5.0, 1.0) + 0.10 * recency
            scored.append((ep, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        top = scored[:top_k]
        for ep, _ in top:
            ep.access_count += 1
        return top

    def unconsolidated(self) -> List[Episode]:
        """Return episodes not yet consolidated into slow weights."""
        return [ep for ep in self.episodes if not ep.consolidated]

    def mark_consolidated(self, episode_ids: Sequence[str]) -> None:
        """Mark specific episodes as consolidated after successful Sleep."""
        id_set = set(episode_ids)
        for ep in self.episodes:
            if ep.episode_id in id_set:
                ep.consolidated = True

    def sample_balanced_replay(
        self,
        n_samples: int,
        exclude_task_id: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> List[Episode]:
        """Sample replay episodes balanced across past tasks to prevent forgetting."""
        rng = rng or random.Random(42)
        by_task: Dict[str, List[Episode]] = defaultdict(list)
        for ep in self.episodes:
            if exclude_task_id is not None and ep.task_id == exclude_task_id:
                continue
            by_task[ep.task_id].append(ep)

        if not by_task or n_samples <= 0:
            return []

        tasks = sorted(by_task.keys())
        per_task = max(1, n_samples // len(tasks))
        selected: List[Episode] = []
        for t in tasks:
            pool = by_task[t]
            # Weight by surprise so harder/more informative past episodes are replayed more
            weights = [max(0.1, ep.surprise) for ep in pool]
            k = min(per_task, len(pool))
            chosen = rng.choices(pool, weights=weights, k=k)
            selected.extend(chosen)

        rng.shuffle(selected)
        return selected[:n_samples]

    def save(self, path: Path) -> None:
        """Persist episodic buffer to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "capacity": self.capacity,
            "embed_dim": self.embed_dim,
            "counter": self._counter,
            "episodes": [asdict(ep) for ep in self.episodes],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EpisodicMemoryBuffer":
        """Load episodic buffer from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        buf = cls(capacity=data["capacity"], embed_dim=data["embed_dim"])
        buf._counter = data.get("counter", 0)
        buf.episodes = [Episode(**item) for item in data.get("episodes", [])]
        return buf
