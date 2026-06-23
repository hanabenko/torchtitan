# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Base-model pass@k pre-flight: find instances that are LEARNABLE for RL.

The gold pre-flight (grading_smoke / the pre-flight script) proved instances are solvable
*by the gold patch*. This finds instances solvable *by the policy* -- run the base model k
times per instance and keep the ones it solves sometimes-but-not-always. Those are the
only instances that yield nonzero GRPO advantage (all-fail or all-pass groups give zero
gradient), so they are the actual useful training set.

Reuses the real machinery: ``SWEBenchRollouter.run_group_rollouts`` (which builds k sibling
``SWEBenchEnv``s, drives the multi-turn agent loop, runs each rollout in a Daytona sandbox,
and grades), backed here by a vanilla vLLM engine over the HF checkpoint (no Monarch/
trainer needed -- the base weights are what we are profiling).

Run on the GPU box (needs the RL stack + DAYTONA_API_KEY)::

    python -u -m torchtitan.experiments.rl.examples.swe_bench.passk_preflight \\
        --model-path torchtitan/experiments/rl/example_checkpoint/Qwen3-1.7B \\
        --k 8 --max-instances 30 --out learnable_instances.json

Writes the learnable instance-id list to --out and a per-instance JSONL alongside it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os

from vllm import AsyncEngineArgs, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.v1.engine.async_llm import AsyncLLM

from torchtitan.experiments.rl.actors.generator import SamplingConfig
from torchtitan.experiments.rl.examples.swe_bench.data import SWEBenchSample
from torchtitan.experiments.rl.examples.swe_bench.rollouter import SWEBenchRollouter
from torchtitan.experiments.rl.renderer import RendererConfig
from torchtitan.experiments.rl.types import Completion


def _make_generate_fn(engine: AsyncLLM):
    """Build the rollouter's generate_fn over vLLM's async engine. No lock: concurrent
    sibling rollouts issue requests in parallel and vLLM continuous-batches them."""

    async def generate_fn(
        prompt_token_ids, *, request_id, routing_session_id=None, sampling_config=None
    ) -> Completion:
        sampling = sampling_config or SamplingConfig(temperature=1.0, top_p=1.0)
        sp = SamplingParams(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            max_tokens=sampling.max_tokens,
            seed=sampling.seed,
            logprobs=0,  # logprob of the sampled token only
        )
        final = None
        async for out in engine.generate(
            TokensPrompt(prompt_token_ids=prompt_token_ids),
            sp,
            request_id=request_id,
        ):
            final = out  # stream to completion; last chunk has finished=True
        out = final.outputs[0]
        token_ids = list(out.token_ids)
        if out.logprobs:
            logprobs = [lp[tid].logprob for tid, lp in zip(token_ids, out.logprobs)]
        else:
            logprobs = [0.0] * len(token_ids)
        return Completion(
            policy_version=0,
            request_id=request_id,
            token_ids=token_ids,
            token_logprobs=logprobs,
            finish_reason=out.finish_reason,
        )

    return generate_fn


def _candidate_rows(repo_id: str, split: str, ids: list[str]) -> list[dict]:
    from datasets import load_dataset

    wanted = set(ids)
    ds = load_dataset(repo_id, split=split)
    return [dict(r) for r in ds if r["instance_id"] in wanted]


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="torchtitan/experiments/rl/example_checkpoint/Qwen3-1.7B",
    )
    parser.add_argument("--repo-id", default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--instances",
        default=os.path.join(os.path.dirname(__file__), "clean_instances.json"),
        help="JSON list of candidate instance ids (default: the curated clean pool).",
    )
    parser.add_argument("--k", type=int, default=8, help="rollouts per instance")
    parser.add_argument("--max-instances", type=int, default=30)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="skip the first N candidate ids (to scan a fresh slice of the pool).",
    )
    parser.add_argument(
        "--instance-concurrency",
        type=int,
        default=8,
        help="instances run in parallel; instance_concurrency * k rollouts are in flight "
        "at once, keeping vLLM's batch full (and that many Daytona sandboxes).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    # Generous budgets: SWE-bench rollouts need room to inspect files, reason, and write
    # patches over multiple turns. Generation-only here (no training backward), so a long
    # context is cheap on an 80GB GPU.
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--renderer-name",
        default="qwen3",
        help="renderers chat template (e.g. qwen3, or auto to resolve from tokenizer).",
    )
    parser.add_argument(
        "--tokenizer-id",
        default=None,
        help="Tokenizer id/path the renderer uses to resolve its chat template "
        "(defaults to --model-path). For models the renderers lib keys by HF repo id "
        "(e.g. multimodal Qwen3.5), pass the repo id here so `auto` matches.",
    )
    parser.add_argument(
        "--out", default=os.path.join(os.path.dirname(__file__), "learnable_instances.json")
    )
    args = parser.parse_args()

    with open(args.instances) as f:
        candidate_ids = json.load(f)[args.offset : args.offset + args.max_instances]
    rows = _candidate_rows(args.repo_id, args.split, candidate_ids)
    print(f"pass@{args.k} over {len(rows)} instances (temp={args.temperature})", flush=True)

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model_path,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=0.9,
            # Required: importing the torchtitan RL stack monkeypatches torch in a way
            # that breaks vLLM's cudagraph capture (TypeError in _patched_node_ref ->
            # EngineCore dies at init). Eager is slower per-token, but the speedup here
            # comes from instance concurrency keeping the batch full, not from cudagraphs.
            enforce_eager=True,
        )
    )
    generate_fn = _make_generate_fn(engine)
    renderer = RendererConfig(name=args.renderer_name, enable_thinking=False).build(
        tokenizer_path=args.tokenizer_id or args.model_path
    )
    rollouter_cfg = SWEBenchRollouter.Config()
    # Keep the rollout token budget within vLLM's context so long rollouts are truncated
    # cleanly rather than erroring at generation.
    rollouter_cfg.token_env.max_rollout_tokens = args.max_model_len
    rollouter = rollouter_cfg.build()
    sampling = SamplingConfig(
        temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens
    )

    jsonl_path = args.out.replace(".json", "_detail.jsonl")
    sem = asyncio.Semaphore(args.instance_concurrency)
    done = 0

    async def run_one(row: dict) -> dict:
        nonlocal done
        sample = SWEBenchSample(instance=row)
        try:
            async with sem:
                group = await rollouter.run_group_rollouts(
                    generate_fn=generate_fn,
                    sample=sample,
                    group_id=f"passk/{sample.instance_id}",
                    group_size=args.k,
                    sampling=sampling,
                    renderer=renderer,
                )
            solves = sum(1 for r in group.rollouts if (r.reward or 0.0) >= 1.0)
            rec = {"instance_id": sample.instance_id, "solves": solves, "k": args.k}
        except Exception as e:
            rec = {"instance_id": sample.instance_id, "solves": 0, "k": args.k,
                   "error": f"{type(e).__name__}: {e}".splitlines()[0][:160]}
        # Learnable = solved at least once but not every time (nonzero reward variance).
        rec["learnable"] = 0 < rec["solves"] < args.k
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done += 1
        print(
            f"  [{done}/{len(rows)}] {sample.instance_id:45s} "
            f"solves={rec['solves']}/{args.k} {'LEARNABLE' if rec['learnable'] else ''}"
            f"{' ' + rec['error'] if rec.get('error') else ''}",
            flush=True,
        )
        return rec

    # Instances run concurrently (bounded by the semaphore) so instance_concurrency * k
    # rollouts are generating at once -- keeps vLLM's batch saturated.
    results = await asyncio.gather(*(run_one(row) for row in rows))
    learnable = [r["instance_id"] for r in results if r["learnable"]]

    with open(args.out, "w") as f:
        json.dump(sorted(learnable), f, indent=2)
        f.write("\n")
    solved_any = sum(1 for r in results if r["solves"] > 0)
    print(
        f"\nsolved-at-least-once: {solved_any}/{len(results)} | "
        f"learnable (0<solves<k): {len(learnable)}/{len(results)} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(asyncio.run(main()))
