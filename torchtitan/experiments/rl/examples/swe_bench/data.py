# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE-bench dataset: one bug-fix task instance per sample.

Mirrors the Search-R1 dataset shape (endless, seeded stream of frozen samples). Each
sample carries the raw SWE-bench instance row: ``env.py`` shows the agent only the
``problem_statement``, and feeds the whole row to ``swebench.make_test_spec`` to build
the canonical eval script + grading -- so the held-out tests never enter the prompt.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

from datasets import load_dataset

from torchtitan.config import Configurable


@dataclass(frozen=True, kw_only=True, slots=True)
class SWEBenchSample:
    """One SWE-bench task instance, wrapping the raw HF row.

    The row holds the grading-only fields (``test_patch``, ``FAIL_TO_PASS``,
    ``PASS_TO_PASS``, ``version``, ``environment_setup_commit``) consumed by
    ``swebench.harness.test_spec.make_test_spec``; they are never rendered.
    """

    instance: dict
    """Raw SWE-bench instance row (passed verbatim to ``make_test_spec``)."""

    @property
    def instance_id(self) -> str:
        return str(self.instance["instance_id"])

    @property
    def repo(self) -> str:
        return str(self.instance["repo"])

    @property
    def base_commit(self) -> str:
        return str(self.instance["base_commit"])

    @property
    def problem_statement(self) -> str:
        return str(self.instance["problem_statement"])


class SWEBenchDataset(Configurable):
    """Endless, seeded stream of SWE-bench task instances from the HF Hub.

    Same iterator contract as ``SearchR1Dataset``: shuffled with ``seed`` and
    reshuffled on each wrap (unless ``shuffle=False`` for deterministic validation).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        repo_id: str = "princeton-nlp/SWE-bench_Verified"
        """HF dataset repo of task instances."""

        split: str = "test"
        """Which split to stream."""

        instance_ids: list[str] | None = None
        """If set, keep only these instances (e.g. a curated pool from the gold
        pre-flight that drops rotted instances whose eval cannot pass). None keeps all."""

        seed: int = 42
        """Seed for the row-order shuffle."""

        shuffle: bool = True
        """Shuffle row order; set False for validation."""

    def __init__(self, config: Config) -> None:
        dataset = load_dataset(config.repo_id, split=config.split)
        self._rows: list[dict] = [dict(r) for r in dataset]
        if config.instance_ids is not None:
            wanted = set(config.instance_ids)
            self._rows = [r for r in self._rows if r["instance_id"] in wanted]
            missing = wanted - {r["instance_id"] for r in self._rows}
            if missing:
                raise ValueError(
                    f"instance_ids not found in {config.repo_id}:{config.split}: "
                    f"{sorted(missing)}"
                )
        if not self._rows:
            raise ValueError(f"no rows found in {config.repo_id}:{config.split}")

        self._rng = random.Random(config.seed)
        self._shuffle = config.shuffle
        self._order = list(range(len(self._rows)))
        if self._shuffle:
            self._rng.shuffle(self._order)
        self._pos = 0

    def __iter__(self) -> Iterator[SWEBenchSample]:
        return self

    def __next__(self) -> SWEBenchSample:
        if self._pos >= len(self._order):
            if self._shuffle:
                self._rng.shuffle(self._order)
            self._pos = 0
        idx = self._order[self._pos]
        self._pos += 1
        return SWEBenchSample(instance=self._rows[idx])
