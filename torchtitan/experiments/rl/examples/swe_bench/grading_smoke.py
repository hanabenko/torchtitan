# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone smoke test for the SWE-bench grading path (no RL loop, no GPUs).

Validates the Daytona + swebench plumbing on a single instance, isolated from the
trainer, in two fresh sandboxes:

  * gold:  apply the instance's gold ``patch`` -> expect ``resolved == 1.0``
  * empty: change nothing (buggy repo)         -> expect ``resolved == 0.0``

If both hold, a flat reward curve in a later training run is the policy, not the harness.

This script intentionally depends only on ``daytona`` + ``swebench`` + ``datasets`` and
the shared ``grading`` helper -- NOT on ``env.py`` -- so it runs on a minimal box without
the RL stack (renderers / monarch / vllm) installed. The sandbox orchestration below
mirrors ``SWEBenchEnv`` (init + grade); the authoritative parsing lives in ``grading``.

Run (unbuffered, so progress streams while sandboxes spin up / tests run)::

    DAYTONA_API_KEY=... python -u -m \\
        torchtitan.experiments.rl.examples.swe_bench.grading_smoke \\
        [--instance-id django__django-11099]

Exits non-zero if either expectation fails.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from datasets import load_dataset
from daytona import AsyncDaytona, CreateSandboxFromImageParams, Image, Resources

from torchtitan.experiments.rl.examples.swe_bench.grading import compute_grade, GradeResult

try:
    from swebench.harness.test_spec.test_spec import make_test_spec
except ImportError:  # pragma: no cover - older swebench layout
    from swebench.harness.test_spec import make_test_spec

# SWE-bench image defaults (kept in sync with SWEBenchEnv.Config).
IMAGE_NAMESPACE = "swebench"
TESTBED = "/testbed"
TEST_TIMEOUT_S = 1200


def _load_instance(repo_id: str, split: str, instance_id: str | None) -> dict:
    """Fetch one raw instance row by id, or the first row if no id is given."""
    dataset = load_dataset(repo_id, split=split)
    if instance_id is None:
        return dict(dataset[0])
    for row in dataset:
        if str(row["instance_id"]) == instance_id:
            return dict(row)
    raise SystemExit(f"instance_id {instance_id!r} not found in {repo_id}:{split}")


async def _sh(sandbox, command: str, *, timeout: int = 300) -> str:
    """Run a shell command in the repo dir; return combined output + exit-code line."""
    result = await sandbox.process.exec(f"cd {TESTBED} && {command} 2>&1", timeout=timeout)
    return f"{result.result or ''}\n[exit code: {result.exit_code}]"


async def _grade_instance(daytona, instance: dict, *, apply_gold: bool) -> GradeResult:
    """Stand up a fresh sandbox from the instance image, optionally apply the gold
    patch, run SWE-bench's eval script, grade, and tear the sandbox down."""
    # Passing the namespace makes instance_image_key the fully-qualified remote name
    # with SWE-bench's published-image sanitization (__ -> _1776_).
    test_spec = make_test_spec(instance, namespace=IMAGE_NAMESPACE)
    print(f"  image: {test_spec.instance_image_key}", flush=True)

    sandbox = await daytona.create(
        CreateSandboxFromImageParams(
            image=Image.base(test_spec.instance_image_key),
            resources=Resources(cpu=2, memory=4, disk=10),
        )
    )
    try:
        await sandbox.process.exec(f"git config --global --add safe.directory {TESTBED}")
        await _sh(sandbox, f"git reset --hard {instance['base_commit']} && git clean -fdx")

        if apply_gold:
            await sandbox.fs.upload_file(instance["patch"].encode(), "/tmp/gold.patch")
            out = await _sh(
                sandbox,
                "git apply -v /tmp/gold.patch "
                "|| patch --batch --fuzz=5 -p1 -i /tmp/gold.patch",
            )
            print(f"  [gold patch apply]\n{out}", flush=True)

        await sandbox.fs.upload_file(test_spec.eval_script.encode(), "/eval.sh")
        result = await sandbox.process.exec("bash /eval.sh 2>&1", timeout=TEST_TIMEOUT_S)
        return compute_grade(test_spec, result.result or "")
    finally:
        await sandbox.delete()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--instance-id",
        default=None,
        help="SWE-bench instance to grade; defaults to the first row of the split.",
    )
    args = parser.parse_args()

    instance = _load_instance(args.repo_id, args.split, args.instance_id)
    print(f"smoke-testing grading on instance: {instance['instance_id']}", flush=True)

    async with AsyncDaytona() as daytona:
        # Gold first: if the known-good fix does not resolve, the harness is broken
        # regardless of what the empty case does.
        print("\n[1/2] gold patch (expect resolved=1.0) ...", flush=True)
        gold = await _grade_instance(daytona, instance, apply_gold=True)
        print(
            f"  -> resolved={gold.resolved} "
            f"fail_to_pass={gold.num_fail_to_pass_passed}/{gold.num_fail_to_pass_total} "
            f"pass_to_pass_failures={gold.num_pass_to_pass_failures}",
            flush=True,
        )

        print("\n[2/2] no changes (expect resolved=0.0) ...", flush=True)
        empty = await _grade_instance(daytona, instance, apply_gold=False)
        print(
            f"  -> resolved={empty.resolved} "
            f"fail_to_pass={empty.num_fail_to_pass_passed}/{empty.num_fail_to_pass_total}",
            flush=True,
        )

    ok = gold.resolved and not empty.resolved
    print(
        f"\nRESULT: {'PASS' if ok else 'FAIL'} "
        f"(gold.resolved={gold.resolved}, empty.resolved={empty.resolved})",
        flush=True,
    )
    if not ok:
        # Spell out the likely cause so the failure is actionable, not just a mismatch.
        if not gold.resolved:
            print(
                "  gold did not resolve: check the image name resolves, the parser "
                "signature, and that the eval markers were found (see README).",
                flush=True,
            )
        if empty.resolved:
            print(
                "  empty resolved: FAIL_TO_PASS passed without a fix -- wrong test ids "
                "or a stale/mismatched image.",
                flush=True,
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
