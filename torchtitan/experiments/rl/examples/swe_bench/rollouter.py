# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field

from torchtitan.experiments.rl.environment import TokenEnv
from torchtitan.experiments.rl.examples.swe_bench.data import SWEBenchDataset
from torchtitan.experiments.rl.examples.swe_bench.env import SWEBenchEnv
from torchtitan.experiments.rl.examples.swe_bench.rubric import RewardTestsPass
from torchtitan.experiments.rl.rollout.rollouter import Rollouter
from torchtitan.experiments.rl.rubrics import Rubric


class SWEBenchRollouter(Rollouter):
    """SWE-bench rollouter: task dataset, the Daytona-backed bash env, and the
    test-pass rubric wired together. All behavior is inherited from ``Rollouter``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Rollouter.Config):
        train_dataset: SWEBenchDataset.Config = field(
            default_factory=lambda: SWEBenchDataset.Config(split="test", seed=42)
        )
        validation_dataset: SWEBenchDataset.Config = field(
            # Deterministic order so every validation pass draws the same instances.
            default_factory=lambda: SWEBenchDataset.Config(split="test", seed=99, shuffle=False)
        )
        rubric: Rubric.Config = field(
            default_factory=lambda: Rubric.Config(
                reward_fns=[RewardTestsPass.Config(weight=1.0)],
                # No final grade -> no learning signal. Budget-exhausted and crashed
                # rollouts score 0 instead of running the (now-closed) reward fn.
                truncation_reward=0.0,
                error_reward=0.0,
            )
        )
        message_env: SWEBenchEnv.Config = field(default_factory=SWEBenchEnv.Config)
        token_env: TokenEnv.Config = field(
            # Coding rollouts are long: many bash turns and large file/test outputs.
            # step_timeout_s must exceed SWEBenchEnv.test_timeout_s (default 1200) so the
            # grading run on the final turn is not killed by the per-step timeout.
            default_factory=lambda: TokenEnv.Config(
                max_rollout_tokens=32768, max_num_turns=30, step_timeout_s=1800.0
            )
        )
