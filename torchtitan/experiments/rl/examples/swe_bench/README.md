# SWE-bench: multi-turn code-fixing GRPO in a Daytona sandbox

A SWE-bench example for torchtitan's RL experiment, the coding analogue of
[Search-R1](../search_r1/README.md). The model is given a `bash` tool and a bug report;
it explores the repo, edits files, and runs commands inside an isolated
[Daytona](https://www.daytona.io/) sandbox over multiple turns, then stops. Reward is
the SWE-bench "resolved" signal: do the held-out `FAIL_TO_PASS` (and `PASS_TO_PASS`)
tests pass on the agent's final repo state.

It runs on the framework's existing multi-turn rollouter and continuous-batching
generator unchanged. The only example-specific pieces are this folder.

## Why a sandbox (and not a tool server like Search-R1)

Search-R1 answers each tool call with a stateless HTTP retrieval lookup. A coding agent
instead needs a **persistent, isolated filesystem across turns** -- edit on turn 1, run
on turn 3, run tests on turn 5 -- plus safe execution of model-generated shell commands.
That is exactly a Daytona sandbox: one per rollout, created at `init`, deleted at `close`.

## How it maps onto the env interface

| Stage | What happens | Daytona call |
|-------|--------------|--------------|
| `init()`  | Create the sandbox from the SWE-bench per-instance image; reset repo to the buggy commit; expose the `bash` tool. | `create(CreateSandboxFromImageParams(...))`, `process.exec` |
| `step()`  | Run the agent's `bash` command (under the `testbed` conda env); return combined stdout/stderr + exit code. | `process.exec` |
| `step()` (terminating) | Agent stops calling tools -> run SWE-bench's eval script (resets test files, applies the held-out test patch, runs the targets) **while the sandbox is alive**; parse the log and report the score via `env_rewards`. | `fs.upload_file`, `process.exec` |
| `close()` | Delete the sandbox. | `delete` |

The grade is computed in the env, not the rubric, because the rollouter closes every env
before scoring (`rollout/rollouter.py`); the sandbox must be alive to run the tests. The
rubric (`rubric.py`) just reads the env-measured score off the last turn.

Grading reuses SWE-bench's own machinery — `make_test_spec` for the canonical per-repo
eval script and `MAP_REPO_TO_PARSER` for the log parser — so the reward matches the
published "resolved" metric and we don't maintain a parallel test runner.

## Files
- `data.py` -- `SWEBenchDataset` / `SWEBenchSample`: streams SWE-bench task instances.
  Grading-only fields (`test_patch`, `fail_to_pass`, `pass_to_pass`) are never rendered
  into the prompt.
- `env.py` -- `SWEBenchEnv(MessageEnv)`: the `bash` tool, the Daytona sandbox lifecycle,
  and the in-sandbox grade.
- `rubric.py` -- `RewardTestsPass`: sparse 0/1 on full resolution by default;
  `partial_credit > 0` rewards the fraction of `FAIL_TO_PASS` passing for a denser signal.
- `rollouter.py` / `config_registry.py` -- wiring + the GRPO recipe.

## Prerequisites
0. RL environment + model: follow the env setup in the parent
   [`rl/README.md`](../../README.md) (venv, monarch/torchstore/renderers, the cu130
   nightly torch+vllm, FA3) and add the checkout to `PYTHONPATH` (`export
   PYTHONPATH=$PWD` from the repo root) so the Monarch-spawned RL workers can import
   `torchtitan`. The exact pins this example was validated against are under
   [Status](#status-last-validated-2026-06-19). Download the model (e.g.
   `hf download Qwen/Qwen3-8B --local-dir <path>`) and pass it via `--hf_assets_path`.
1. `pip install daytona swebench`; set `DAYTONA_API_KEY` (see the daytona skill / dashboard).
2. Nothing to pre-build: sandboxes start from the public SWE-bench per-instance images
   (`swebench/sweb.eval.x86_64.<instance>:latest`). Daytona caches the image after the
   first pull, so subsequent sandboxes for the same instance start fast. Set
   `message_env.image_namespace` if you mirror the images to a private registry.

## Run
```bash
# swe_bench is not in the RL _supported_experiments list, so pass the fully
# qualified module path. On a containerized multi-GPU box also export:
#   NCCL_NVLS_ENABLE=0                       (no NVSwitch SHARP -> NCCL CUDA error 401)
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   (allocator headroom)
python -m torchtitan.experiments.rl.train \
  --module torchtitan.experiments.rl.examples.swe_bench \
  --config rl_grpo_qwen3_8b_swe_bench_run \
  --hf_assets_path=/path/to/Qwen3-8B \
  --metrics.no-enable-wandb --metrics.enable-tensorboard
```

Configs: `rl_grpo_qwen3_8b_swe_bench_run` is the real run (dense reward, trains on the
curated learnable pool); `rl_grpo_qwen3_1_7b_swe_bench_smoke` is a 2-GPU go/no-go.

## Status (last validated 2026-06-19)
End-to-end RL loop runs on 6x H100 (trainer TP=4 + generator TP=2): rollouts -> Daytona
grading -> forward/backward -> optimizer step, stepping reliably with a non-cold-start
gradient (`zero_std_frac < 1`; e.g. django-10914 solved, astropy-7671 mixed within a
group). **Known limitation:** the reward signal is sparse -- most curated instances have a
single `FAIL_TO_PASS` test, so `partial_credit` collapses to binary, and reward bounced in
the noise over the first few steps (no clear learning trend yet). The bottleneck is data,
not the framework.

Validated environment: cu130 nightly stack (torch `2.14.0.dev20260616+cu130`,
vllm `dev20260616`), FA3 native on Hopper. seq_len is capped at 16384 for the 8B run
(`_tune_for_coding`); 32768 OOMs the fp32 8B backward on an 80GB card -- and gradient
accumulation cannot help, since peak memory is one `local_batch_size * seq_len` sequence's
backward and `local_batch_size` is already 1.

## Next steps
- **Re-curate the learnable pool on the *training* model.** The current pool
  (`learnable_instances_4b.json`) was curated with Qwen3.5-4B, a different (and untrainable
  here) model. Run `passk_preflight.py` with Qwen3-8B itself, matched to the training
  rollout settings (same renderer, temp, per-turn `max_tokens`), and keep instances the 8B
  solves ~2-6/8 (the within-group-variance band). Sample diversely across repos.
- **Denser reward:** prefer instances with many `FAIL_TO_PASS` tests so `partial_credit`
  actually shapes partial progress.
- **Model choice is gated by torchtitan model defs** (llama3, qwen3 dense+MoE, gpt_oss,
  deepseek_v3; standard attention only -- the qwen3_5 hybrid cannot train here). Stronger
  drop-in options: Qwen3-14B/32B (dense); higher-upside but MoE bringup: gpt-oss-20b.

## Notes / things to verify on the first run
- **Image naming**: the env builds the image as
  `{image_namespace}/{test_spec.instance_image_key}`. Confirm a `docker pull` of that
  name resolves for your `swebench` version (the `x86_64` arch and any id sanitization
  come from `instance_image_key`).
- **Parser signature**: `MAP_REPO_TO_PARSER[repo]` gained a `test_spec` argument in newer
  `swebench`; `_grade` tries the two-arg form and falls back to one-arg. Pin a known
  `swebench` version in your env.
- **Conda paths**: `_exec` activates `/opt/miniconda3` + the `testbed` env (SWE-bench
  image defaults); override `message_env.conda_path` / `conda_env` if your images differ.
