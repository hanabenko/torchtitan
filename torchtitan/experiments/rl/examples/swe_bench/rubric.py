# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE-bench reward: read back the test result the env measured in the sandbox.

The actual work (applying the held-out tests, running them) happens inside
``SWEBenchEnv`` while its sandbox is still alive, because the rollouter closes envs
before scoring. So this reward fn does no execution -- it just reads the score the env
stashed in ``env_rewards`` on the terminating turn.

Default = sparse 0/1 on full resolution (all FAIL_TO_PASS + PASS_TO_PASS green), the
SWE-bench "resolved" metric. Set ``partial_credit > 0`` to instead reward the fraction
of target tests passing, which gives a denser gradient early in training.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchtitan.experiments.rl.examples.swe_bench.data import SWEBenchSample
from torchtitan.experiments.rl.examples.swe_bench.grading import (
    REWARD_FAIL_TO_PASS_FRAC,
    REWARD_RESOLVED,
)
from torchtitan.experiments.rl.rollout import Rollout
from torchtitan.experiments.rl.rubrics import RewardFn


class RewardTestsPass(RewardFn):
    """Reward from the env-measured test outcome on the rollout's final turn."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        partial_credit: float = 0.0
        """0 (default) = sparse 0/1 on full resolution. > 0 scales the dense
        fraction-of-FAIL_TO_PASS signal by this value (e.g. 1.0 for pure fraction)."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._partial_credit = config.partial_credit

    async def __call__(self, rollout: Rollout, env_input: SWEBenchSample) -> float:
        # A rollout that ended without the env grading (e.g. last turn was still a tool
        # call) has no reward keys; the Rubric's truncation_reward handles that case, so
        # here an empty dict simply scores 0.
        env_rewards = rollout.turns[-1].env_rewards if rollout.turns else {}
        if self._partial_credit > 0:
            return self._partial_credit * env_rewards.get(REWARD_FAIL_TO_PASS_FRAC, 0.0)
        return env_rewards.get(REWARD_RESOLVED, 0.0)


__all__ = ["RewardTestsPass"]
