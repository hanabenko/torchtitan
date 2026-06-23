# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config entry points for the SWE-bench example.

Reuses the Search-R1 GRPO recipe wholesale and swaps in the SWE-bench rollouter; the
core defaults are unchanged. ``ConfigManager`` discovers these from the example module::

    --module swe_bench --config rl_grpo_qwen3_1_7b_swe_bench_smoke   # GPU go/no-go
    --module swe_bench --config rl_grpo_qwen3_8b_swe_bench           # full run

Prerequisites: ``DAYTONA_API_KEY`` in the environment and the ``swebench`` package
installed (used to build the canonical eval script + parse test logs). Sandboxes are
started from the public SWE-bench per-instance images; Daytona caches the pull. See
README.md.
"""

from __future__ import annotations

import dataclasses
import json
import os

from torchtitan.experiments.rl.examples.search_r1.config_registry import (
    rl_grpo_qwen3_1_7b_search_r1,
    rl_grpo_qwen3_8b_search_r1,
)
from torchtitan.experiments.rl.examples.swe_bench.rollouter import SWEBenchRollouter
from torchtitan.experiments.rl.examples.swe_bench.rubric import RewardTestsPass
from torchtitan.experiments.rl.rubrics import Rubric
from torchtitan.experiments.rl.trainer import RLTrainer

_LEARNABLE_POOL_PATH = os.path.join(
    os.path.dirname(__file__), "learnable_instances_4b.json"
)


def _learnable_pool() -> list[str]:
    """Instances the base model solves sometimes-but-not-always (nonzero GRPO advantage),
    from the base-model pass@k pre-flight. The actual training set for the real run."""
    with open(_LEARNABLE_POOL_PATH) as f:
        return json.load(f)

# Curated pool of SWE-bench Verified instances whose eval is healthy (gold -> resolved,
# empty -> not), produced by the gold pre-flight. Rotted instances (e.g. sphinx, most
# astropy -- their `pip install -e` fails against modern build tooling) are excluded, so
# training never sees an instance that cannot yield reward. Regenerate by re-running the
# pre-flight. NOTE: scikit-learn / matplotlib instances are healthy but grade slowly
# (Cython rebuild, ~10-20 min); in sync RL that inflates the trainer-idle bubble, so
# consider subsetting to the fast repos (django/sympy/pytest/pylint/xarray) for early runs.
_CLEAN_POOL_PATH = os.path.join(os.path.dirname(__file__), "clean_instances.json")


def _clean_pool() -> list[str]:
    with open(_CLEAN_POOL_PATH) as f:
        return json.load(f)


def _pin_clean_pool(config: RLTrainer.Config) -> None:
    """Pin train/validation to the curated pool with a deterministic held-out split
    (every 12th instance -> validation, the rest -> training; no overlap)."""
    clean = _clean_pool()
    val = clean[::12]
    val_set = set(val)
    train = [iid for iid in clean if iid not in val_set]
    config.rollouter.train_dataset.instance_ids = train
    config.rollouter.validation_dataset.instance_ids = val
    config.num_validation_samples = len(val)


# Coding rollouts are long (a SWE-bench issue + tool schema alone can exceed 4k tokens,
# and multi-turn bash/test output adds much more). The Search-R1 recipe is tuned for
# short factoid QA (seq_len 4096), which both rejects long prompts at the vLLM engine
# (max_model_len = model.max_seq_len) and drops over-length sequences in the batcher.
# Raise both to match the rollout token budget (token_env.max_rollout_tokens=32768).
_CODING_SEQ_LEN = 32768


def _tune_for_coding(config: RLTrainer.Config, seq_len: int = _CODING_SEQ_LEN) -> None:
    # Three lengths must agree, or things break in different ways:
    #  - model.max_seq_len (read-only property derived from each attention layer's RoPE
    #    context) -> vLLM's max_model_len; too small rejects long prompts at generation.
    #  - batcher.batch.seq_len -> training sequence length; too small drops over-length
    #    rollouts, too LARGE OOMs the backward pass (activation memory ~ seq_len).
    #  - token_env.max_rollout_tokens -> rollout cap; keep <= batch.seq_len so rollouts
    #    are not dropped from training.
    for layer_cfg in config.model_spec.model.layers:
        attention = getattr(layer_cfg, "attention", None)
        rope = getattr(attention, "rope", None) if attention is not None else None
        if rope is not None:
            rope.max_seq_len = seq_len
    config.batcher.batch.seq_len = seq_len
    config.rollouter.token_env.max_rollout_tokens = seq_len

# Confirmed-healthy fast instances (gold -> resolved, empty -> not resolved; eval < 20s)
# from the gold pre-flight. Used by the smoke config so the go/no-go run trains on a
# trustworthy reward signal and small, quick-to-pull images. The full clean pool from
# pre-flighting all 500 instances is larger; see grading_smoke.py / the pre-flight.
SMOKE_INSTANCE_IDS = [
    "django__django-10554",
    "django__django-10880",
    "pallets__flask-5014",
    "psf__requests-1142",
    "pydata__xarray-3095",
    "pydata__xarray-3151",
    "pylint-dev__pylint-4551",
    "pylint-dev__pylint-4661",
    "sympy__sympy-11618",
    "sympy__sympy-12096",
    "sympy__sympy-12419",
]


def rl_grpo_qwen3_8b_swe_bench() -> RLTrainer.Config:
    """GRPO SWE-bench for Qwen3-8B.

    Identical parallelism/optimizer/loss recipe to the Search-R1 8B config; only the
    rollouter (dataset + Daytona bash env + test-pass rubric) differs. Coding rollouts
    are long, so the token/turn budget lives in ``SWEBenchRollouter.Config.token_env``.
    """
    config = rl_grpo_qwen3_8b_search_r1()
    config.rollouter = SWEBenchRollouter.Config()
    # Coding rollouts run far more generated tokens per turn than factoid QA.
    config.generator.sampling.max_tokens = 1024
    _tune_for_coding(config)
    _pin_clean_pool(config)
    return config


def rl_grpo_qwen3_1_7b_swe_bench() -> RLTrainer.Config:
    """GRPO SWE-bench for Qwen3-1.7B (cheaper than the 8B recipe)."""
    config = rl_grpo_qwen3_1_7b_search_r1()
    config.rollouter = SWEBenchRollouter.Config()
    config.generator.sampling.max_tokens = 1024
    _tune_for_coding(config)
    _pin_clean_pool(config)
    return config


def rl_grpo_qwen3_1_7b_swe_bench_smoke() -> RLTrainer.Config:
    """Tiny go/no-go run: confirms the agent loop end-to-end (bash tool calls parse,
    multi-turn rollout completes, reward flows, weight sync survives) before a real run.

    Minimal 2-GPU layout: 1 trainer (TP=1) + 1 generator (TP=1). The trainer and
    generator always get disjoint GPUs (no co-location), so 2 is the floor; the inherited
    Search-R1 recipe uses a 5-GPU split (generator TP=4), overridden here.

    Pinned to a handful of confirmed-healthy fast instances and a few short steps. The
    batch / seq_len defaults are inherited from the Search-R1 recipe and likely need
    raising for long coding rollouts; tune those once this smoke is green.
    """
    config = rl_grpo_qwen3_1_7b_swe_bench()
    config.rollouter.train_dataset.instance_ids = SMOKE_INSTANCE_IDS
    config.rollouter.validation_dataset.instance_ids = SMOKE_INSTANCE_IDS
    config.num_steps = 2
    config.num_groups_per_rollout_batch = 2
    config.group_size = 4
    # Keep the go/no-go fast: tiny pre-validation, no mid-training validation, and a
    # small rollout token target (num_tokens_target = global_batch_size * seq_len, and
    # seq_len is 32768 for coding) so each step collects only a handful of rollouts.
    config.num_validation_samples = 2
    config.validation_freq = 100
    config.batcher.batch.global_batch_size = 2
    config.batcher.batch.local_batch_size = 1
    # Single A100, fp32 1.7B trainer: a 32k-token backward OOMs (~80GB). Cap context to
    # a memory-safe length for the go/no-go (prompts ~5k fit; some long rollouts truncate,
    # which is fine for a pipeline test).
    _tune_for_coding(config, seq_len=8192)
    # 1 generator on its own GPU, TP=1 (Search-R1 1.7B uses TP=4 -> 4 GPUs).
    config.num_generators = 1
    config.generator = dataclasses.replace(
        config.generator,
        parallelism=dataclasses.replace(
            config.generator.parallelism, tensor_parallel_degree=1
        ),
    )
    return config


def rl_grpo_qwen3_8b_swe_bench_run() -> RLTrainer.Config:
    """The real SWE-bench RL run: Qwen3-8B, DENSE reward, trained on the learnable pool.

    Inherits the proven 8B 6-GPU layout (trainer TP=4 + 1 generator TP=2) from the 8B
    recipe. Two changes vs the base 8B config:
      - Dense reward: fraction of FAIL_TO_PASS passing (partial progress -> gradient),
        instead of sparse 0/1 resolution -- essential when full solves are rare.
      - Trains on the curated learnable pool (instances the base model solves
        sometimes-but-not-always), so every group has nonzero reward variance.
    """
    config = rl_grpo_qwen3_8b_swe_bench()
    config.rollouter.rubric = Rubric.Config(
        reward_fns=[RewardTestsPass.Config(weight=1.0, partial_credit=1.0)],
        truncation_reward=0.0,
        error_reward=0.0,
    )
    learnable = _learnable_pool()
    config.rollouter.train_dataset.instance_ids = learnable
    config.rollouter.validation_dataset.instance_ids = learnable
    config.num_validation_samples = len(learnable)
    config.num_steps = 100
    config.validation_freq = 20
    # Right-size the per-step rollout batch for an 8-instance pool. The search recipe's
    # num_groups=32 / global_batch_size=48 (-> ~256 rollouts and a ~1.6M-token target per
    # step) is huge for 8 instances and makes each step take very long. Shrink to ~64
    # rollouts/step so steps tick by and we can watch it learn.
    config.num_groups_per_rollout_batch = 8
    config.batcher.batch.global_batch_size = 16
    # seq_len 32768 OOMs the fp32 8B backward on an 80GB H100 (TP=4): per-rank model
    # states (~32GB) plus per-row activation memory (~ seq_len) exceed capacity. Halve
    # to 16384 -- activation peak drops from ~55GB to ~28GB, leaving ~18GB margin -- and
    # still gives the agent a 16k-token trajectory budget (rollouts here use far less).
    _tune_for_coding(config, seq_len=16384)
    # Generator runs on its own GPUs (TP=2), so this is independent of the trainer OOM
    # above. 0.75 of the 80GB H100 leaves ~20GB for the weight-sync memory spike.
    config.generator.gpu_memory_limit = 0.75
    return config
