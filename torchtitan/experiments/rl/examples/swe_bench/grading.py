# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Turn a SWE-bench eval-script log into a reward, using SWE-bench's own parsers.

Deliberately depends only on ``swebench`` -- no torchtitan / renderers / Daytona
imports -- so both the training env (``env.py``) and the standalone plumbing check
(``grading_smoke.py``, which runs without the RL stack installed) share one
authoritative grading implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from swebench.harness.grading import get_eval_tests_report
from swebench.harness.log_parsers import MAP_REPO_TO_PARSER

# Markers the SWE-bench eval script prints around the test output; the repo parser runs
# on the slice between them. Imported from swebench when available, with literal
# fallbacks (the strings have been stable across releases).
try:
    from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
except ImportError:  # pragma: no cover - depends on swebench version
    START_TEST_OUTPUT = ">>>>> Start Test Output"
    END_TEST_OUTPUT = ">>>>> End Test Output"


# Keys written into the env's `env_rewards` on the terminating turn; the rubric reads them.
REWARD_RESOLVED = "resolved"  # 1.0 iff all FAIL_TO_PASS and PASS_TO_PASS tests pass
REWARD_FAIL_TO_PASS_FRAC = "fail_to_pass_frac"  # fraction of target tests now passing


@dataclass(frozen=True, kw_only=True, slots=True)
class GradeResult:
    """Parsed outcome of one eval run, plus the counts worth logging."""

    resolved: bool
    """True iff every FAIL_TO_PASS now passes and no PASS_TO_PASS regressed."""

    fail_to_pass_frac: float
    """Fraction of FAIL_TO_PASS tests now passing (dense signal)."""

    num_fail_to_pass_passed: int
    num_fail_to_pass_total: int
    num_pass_to_pass_failures: int

    def to_env_rewards(self) -> dict[str, float]:
        return {
            REWARD_RESOLVED: 1.0 if self.resolved else 0.0,
            REWARD_FAIL_TO_PASS_FRAC: self.fail_to_pass_frac,
        }


def _slice_test_output(log: str) -> str:
    """Return the portion of the eval log between the SWE-bench test-output markers,
    which is what the repo log parser expects. Falls back to the full log if a marker
    is missing (e.g. the eval crashed before printing it)."""
    start = log.find(START_TEST_OUTPUT)
    end = log.find(END_TEST_OUTPUT)
    if start == -1 or end == -1 or end < start:
        return log
    return log[start + len(START_TEST_OUTPUT) : end]


def compute_grade(test_spec, eval_log: str) -> GradeResult:
    """Parse a SWE-bench eval log into a `GradeResult` for the given test spec.

    Args:
        test_spec: the instance's ``swebench`` ``TestSpec`` (carries repo + gold test ids).
        eval_log: combined stdout/stderr of running ``test_spec.eval_script``.
    """
    # The parser signature gained a `test_spec` arg in newer swebench; try that first,
    # then fall back to the single-arg form.
    parser = MAP_REPO_TO_PARSER[test_spec.repo]
    test_output = _slice_test_output(eval_log)
    try:
        status_map = parser(test_output, test_spec)
    except TypeError:
        status_map = parser(test_output)

    report = get_eval_tests_report(
        status_map,
        {
            "FAIL_TO_PASS": test_spec.FAIL_TO_PASS,
            "PASS_TO_PASS": test_spec.PASS_TO_PASS,
        },
    )
    f2p = report["FAIL_TO_PASS"]
    p2p = report["PASS_TO_PASS"]
    num_f2p = len(f2p["success"]) + len(f2p["failure"])
    return GradeResult(
        resolved=(
            len(f2p["failure"]) == 0
            and len(f2p["success"]) > 0
            and len(p2p["failure"]) == 0
        ),
        fail_to_pass_frac=(len(f2p["success"]) / num_f2p if num_f2p else 0.0),
        num_fail_to_pass_passed=len(f2p["success"]),
        num_fail_to_pass_total=num_f2p,
        num_pass_to_pass_failures=len(p2p["failure"]),
    )
