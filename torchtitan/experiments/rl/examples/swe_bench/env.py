# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE-bench env backed by a Daytona code-execution sandbox.

The SWE/terminal-bench analogue of the Search-R1 env. The structural difference is
statefulness: Search-R1 answers each tool call with a stateless HTTP lookup, whereas a
coding agent needs a *persistent* filesystem across turns -- edit a file on turn 1, run
it on turn 3, run the tests on turn 5. Each rollout therefore owns one Daytona sandbox
for its whole lifetime, started from the SWE-bench per-instance image (the repo checked
out at the buggy commit with all deps installed; Daytona caches the image after the
first pull, so subsequent sandboxes start fast).

Lifecycle, mapped onto the framework's env lifecycle:
    init()   -> create the sandbox from the instance image; reset the repo to the buggy
                commit. Returns the issue + the `bash` tool.
    step()   -> run the agent's `bash` command in the sandbox and return its output.
                When the agent stops calling tools, GRADE the final repo state (sandbox
                still alive) and return the score via `env_rewards`.
    close()  -> delete the sandbox.

Why grade inside `step()` rather than in the rubric: the rollouter closes every env
*before* `score_group` runs (rollout/rollouter.py), so the sandbox is gone by scoring
time. The reward -- "do the held-out tests pass?" -- can only be measured while the
sandbox is alive, so the env computes it on termination and hands it to the rubric via
`env_rewards`.

Grading reuses SWE-bench's own machinery (`make_test_spec` for the canonical per-repo
eval script, and the repo's log parser) so the reward matches the published "resolved"
metric. SWE-bench's eval script resets only the test files to base and applies the
held-out test patch, leaving the agent's source edits in place -- so it grades the live
working tree and the agent cannot edit the tests it is scored on.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass

from daytona import AsyncDaytona, CreateSandboxFromImageParams, Image, Resources

from renderers import Message, ToolSpec
from renderers.base import ParsedToolCall

try:
    # swebench >= 2.x
    from swebench.harness.test_spec.test_spec import make_test_spec
except ImportError:  # pragma: no cover - older swebench layout
    from swebench.harness.test_spec import make_test_spec

from torchtitan.experiments.rl.environment import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.experiments.rl.examples.swe_bench.data import SWEBenchSample
from torchtitan.experiments.rl.examples.swe_bench.grading import compute_grade

logger = logging.getLogger(__name__)


# A single `bash` tool. A coding agent can do everything through the shell (read with
# `cat`, edit with `python`/`sed`, run tests, inspect git), so one tool keeps the action
# space minimal -- the same "one tool" spirit as Search-R1's `search`.
BASH_TOOL: ToolSpec = {
    "name": "bash",
    "description": (
        "Run a bash command in the repository checkout and get back its combined "
        "stdout/stderr and exit code. State persists across calls within this task "
        "(the working directory is a live sandbox). Use it to read files, make edits, "
        "and run tests. Stop calling tools when you believe the issue is fixed."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to run, e.g. \"sed -n '1,40p' foo/bar.py\".",
            },
        },
        "required": ["command"],
    },
}

INSTRUCTION = (
    "You are fixing a bug in a software repository. The repo is checked out in the "
    "current working directory. Use the `bash` tool to explore the code, make the "
    "necessary edits, and verify your fix. Do NOT edit test files. When you are "
    "confident the issue is resolved, reply without calling any tool.\n\n"
    "Issue:\n"
)

# Cap tool output so a chatty command (e.g. a full test log) cannot blow the token
# budget; the agent can always narrow its command to see more.
_MAX_TOOL_OUTPUT_CHARS = 4000


# One Daytona client shared by every env in the process (sandboxes are per-rollout, the
# client is not). Created lazily so importing this module has no network side effects.
_CLIENT: AsyncDaytona | None = None


def _client() -> AsyncDaytona:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = AsyncDaytona()  # reads DAYTONA_API_KEY from the environment
    return _CLIENT


def _command_from_tool_call(tool_call: ParsedToolCall) -> str:
    """Pull the ``command`` argument out of a renderer-parsed ``bash`` tool call."""
    arguments = tool_call.arguments
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return ""
    if isinstance(arguments, dict):
        command = arguments.get("command", "")
        return command if isinstance(command, str) else ""
    return ""


def _truncate(text: str) -> str:
    if len(text) <= _MAX_TOOL_OUTPUT_CHARS:
        return text
    half = _MAX_TOOL_OUTPUT_CHARS // 2
    return f"{text[:half]}\n... [output truncated] ...\n{text[-half:]}"


class SWEBenchEnv(MessageEnv):
    """Multi-turn bug-fixing env with a single `bash` tool, backed by a Daytona sandbox.

    Each assistant turn either calls `bash` -- which the env answers with a `role="tool"`
    message containing the command's output -- or stops calling tools, which ends the
    rollout. On termination the env runs SWE-bench's eval script against the final repo
    state and reports the score via `env_rewards`. The per-rollout turn/token budget is
    enforced by `TokenEnv`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        image_namespace: str = "swebench"
        """Registry namespace for the per-instance images, passed to
        ``make_test_spec``. With a namespace set, ``test_spec.instance_image_key``
        returns the fully-qualified remote name with SWE-bench's published-image
        sanitization (``__`` -> ``_1776_``), e.g.
        ``swebench/sweb.eval.x86_64.psf_1776_requests-1142:latest``."""

        testbed_dir: str = "/testbed"
        """Where the repo lives inside the SWE-bench image."""

        conda_path: str = "/opt/miniconda3"
        """Miniconda prefix in the SWE-bench image; the `testbed` env runs the repo."""

        conda_env: str = "testbed"
        """Conda env name the repo's deps are installed into."""

        command_timeout_s: int = 120
        """Per-command wall-clock cap for an agent `bash` call."""

        test_timeout_s: int = 1200
        """Wall-clock cap for the grading eval run. Grading happens inside the final
        `MessageEnv.step`, which `TokenEnv` bounds by `step_timeout_s`; keep this
        comfortably below that (see `SWEBenchRollouter`) so the grade is not killed
        mid-run and the reward lost."""

        cpu: int = 2
        memory: int = 4  # GiB
        disk: int = 10  # GiB
        """Sandbox resources; SWE-bench images need a couple of cores and headroom."""

        create_timeout_s: int = 90
        """Per-attempt cap on sandbox creation. Daytona occasionally wedges a sandbox in
        CREATING; without a bound one stuck create hangs the whole rollout group forever.
        A create that does not return in time is abandoned and retried."""

        create_attempts: int = 3
        """How many times to retry a timed-out/failed sandbox creation before giving up
        (the rollout then errors and scores 0, rather than hanging the run)."""

    def __init__(self, config: Config, *, env_input: SWEBenchSample) -> None:
        self._config = config
        self._sample = env_input
        # Canonical per-repo eval script + test ids + image key, built from the raw row.
        # Passing the namespace makes instance_image_key the fully-qualified remote name.
        self._test_spec = make_test_spec(
            env_input.instance, namespace=config.image_namespace
        )
        self._sandbox = None  # created in init()

    async def _create_sandbox(self):
        """Create the instance sandbox, bounding each attempt so a Daytona create that
        wedges in CREATING is abandoned and retried instead of hanging the rollout."""
        params = CreateSandboxFromImageParams(
            image=Image.base(self._test_spec.instance_image_key),
            resources=Resources(
                cpu=self._config.cpu,
                memory=self._config.memory,
                disk=self._config.disk,
            ),
        )
        last_exc: Exception | None = None
        for attempt in range(1, self._config.create_attempts + 1):
            try:
                return await asyncio.wait_for(
                    _client().create(params), timeout=self._config.create_timeout_s
                )
            except Exception as exc:  # TimeoutError or any Daytona error
                last_exc = exc
                logger.warning(
                    "sandbox create for %s attempt %d/%d failed: %s",
                    self._sample.instance_id,
                    attempt,
                    self._config.create_attempts,
                    exc,
                )
        raise RuntimeError(
            f"sandbox create for {self._sample.instance_id} failed after "
            f"{self._config.create_attempts} attempts: {last_exc}"
        )

    async def init(self) -> MessageEnvInitOutput:
        self._sandbox = await self._create_sandbox()
        # Make the repo safe to operate on and pin it to the buggy commit, so every
        # sibling rollout starts from an identical clean state.
        await self._sandbox.process.exec(
            f"git config --global --add safe.directory {self._config.testbed_dir}"
        )
        await self._exec(
            f"git reset --hard {self._sample.base_commit} && git clean -fdx",
            timeout=self._config.command_timeout_s,
        )
        return MessageEnvInitOutput(
            init_prompt_messages=[
                {"role": "user", "content": INSTRUCTION + self._sample.problem_statement},
            ],
            tools=[BASH_TOOL],
        )

    async def step(self, completion_message: Message) -> MessageEnvStepOutput:
        tool_calls: list[ParsedToolCall] = completion_message.get("tool_calls") or []
        if not tool_calls:
            # Agent is done -> grade the final repo state while the sandbox is alive.
            env_rewards = await self._grade()
            return MessageEnvStepOutput(done=True, env_rewards=env_rewards)

        # Execute each requested command in order (a coding agent's commands are
        # sequential and stateful, so unlike Search-R1 we do NOT run them concurrently).
        env_messages: list[Message] = []
        for tc in tool_calls:
            output = await self._exec(
                _command_from_tool_call(tc),
                timeout=self._config.command_timeout_s,
            )
            env_messages.append({"role": "tool", "content": _truncate(output)})
        return MessageEnvStepOutput(env_messages=env_messages, done=False)

    async def close(self) -> None:
        # Idempotent: the rollouter calls this in a `finally`, possibly after a failure.
        if self._sandbox is not None:
            try:
                await self._sandbox.delete()
            finally:
                self._sandbox = None

    async def _exec(self, command: str, *, timeout: int) -> str:
        """Run a command in the repo dir under the `testbed` conda env; return combined
        output with a trailing exit-code line. Never raises -- a failed command is
        normal agent feedback."""
        wrapped = (
            f"source {self._config.conda_path}/bin/activate {self._config.conda_env} "
            f"&& cd {self._config.testbed_dir} && {command} 2>&1"
        )
        result = await self._sandbox.process.exec(wrapped, timeout=timeout)
        out = result.result or ""
        return f"{out}\n[exit code: {result.exit_code}]"

    async def _grade(self) -> dict[str, float]:
        """Run SWE-bench's eval script against the agent's final working tree and parse
        the result into the reward signal (handed to the rubric via `env_rewards`).

        The eval script resets only the test files to base, applies the held-out test
        patch, and runs the target tests -- the agent's source edits stay in place. We
        parse its log with the repo's SWE-bench parser and compare against the gold
        FAIL_TO_PASS / PASS_TO_PASS sets.
        """
        await self._sandbox.fs.upload_file(
            self._test_spec.eval_script.encode(), "/eval.sh"
        )
        result = await self._sandbox.process.exec(
            "bash /eval.sh 2>&1", timeout=self._config.test_timeout_s
        )
        grade = compute_grade(self._test_spec, result.result or "")
        logger.info(
            "graded %s: resolved=%s fail_to_pass=%d/%d pass_to_pass_failures=%d",
            self._sample.instance_id,
            grade.resolved,
            grade.num_fail_to_pass_passed,
            grade.num_fail_to_pass_total,
            grade.num_pass_to_pass_failures,
        )
        return grade.to_env_rewards()
