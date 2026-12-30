"""A fake model with a known gap. For tests and pipeline checks, never for results.

Accuracy follows the XLGoBench curve with a chosen midpoint per language, so the analysis
can be checked against the truth. The report generator refuses runs that contain it.
"""

from __future__ import annotations

import hashlib
import json
import random

from ..stats import gamma_curve
from ..tasks import get_task
from .base import Generation, ModelClient, provider


@provider("simulated")
class SimulatedClient(ModelClient):
    def __init__(self, name: str, model: str, r: dict[str, float], q: float = 4.0, seed: int = 0):
        super().__init__(name, model)
        self.r, self.q, self.seed = r, q, seed

    def generate(self, prompt: str, item: dict | None = None, lang: str = "en") -> Generation:
        assert item is not None
        key = f"{self.seed}|{self.name}|{lang}|{item['item_id']}".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
        correct = rng.random() < gamma_curve(item["complexity"], self.r[lang], self.q)
        answer = item["answer"]
        if not correct:
            answer = [*answer, *answer[:1]] if isinstance(answer, list) else "X0000"
        return Generation(text=json.dumps({get_task(item["task"]).answer_key: answer}))
