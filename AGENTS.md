# Repository Guidelines

## Skills

The `skills/` directory contains structured guides for common tasks (running
tests, building containers, managing dependencies, submitting SLURM jobs, etc.).
**Always read the relevant `SKILL.md` before starting any task it covers —
skills are mandatory context, not optional background reading.**

**Workflow — mandatory order for every task:**
1. **Pull information first.** Read the commit, PR, error log, file, or
   whatever artifact the task is about. Do not reason about it yet.
2. **Select and invoke the skill.** Based on what you just read, identify
   the relevant skill and invoke it before forming any answer or plan.
3. **Answer or implement.** Only after the skill is loaded, use its context
   to reason, diagnose, or write code.

Never skip or reorder these steps. Do not wait for the user to name the right
skill keyword — infer it from the artifact you read.

## Contributing

### Pull Requests

- All PRs must be created as **drafts**. Use `gh pr create --draft` or the GitHub UI draft option.
- Never push branches directly to `https://github.com/NVIDIA/Megatron-LM`. You must push your branch to a personal fork (e.g. `https://github.com/<your-username>/Megatron-LM`), then open a PR from the fork's branch against `NVIDIA/Megatron-LM`.
- Commit PR changes with both `-s` and `-S`: `-s` adds the required `Signed-off-by` trailer, and `-S` signs the commit so copy-pr-bot and `/ok to test` can verify the pushed commit without manually specifying the SHA.
- Read @docs/developer/contribute.md for the full contribution policy, including code style, commit message conventions, and issue guidelines.

### Code Quality

- After editing imports in any Python files, always run `uv run isort` on those files to fix import order before committing.

### Megatron Core Process Groups

- In `megatron/core` production code, avoid adding new direct reads of global
  process groups from `parallel_state` (for example,
  `parallel_state.get_tensor_model_parallel_group()` or directly imported
  `get_*_group()` helpers). Prefer accepting a `ProcessGroupCollection` or an
  explicit `torch.distributed.ProcessGroup` from the caller and passing that
  through.
- Allowed compatibility points include `megatron/core/parallel_state.py`,
  `megatron/core/process_groups_config.py`, initialization/bootstrap code that
  materializes a `ProcessGroupCollection` from MPU globals, tests, docs, and
  migration fallbacks with an explicit comment.
- This guidance targets Megatron Core library code. Do not apply it to
  `megatron/training` or other training-loop code unless the PR explicitly
  opts into that migration.
- In reviews, flag new direct `parallel_state.get_*_group()` usage in
  `megatron/core` unless it is one of the compatibility points above. This is
  advisory guidance, not a CI gate.


## Research Experiment Workflow (Mandatory for P-stage work)

These rules apply to research tasks in this repository. They supplement the general repository and skill rules above; they do not replace them.

### Required context

Before planning or changing a P-stage experiment, read:

1. docs/research/RESEARCH_DIRECTION.md
2. docs/research/EXPERIMENT_PROTOCOL.md
3. research_archive/CURRENT_STATUS.md
4. The most relevant prior DESIGN.md, EXPERIMENT_REPORT.md, source code, and data analysis scripts
5. Any relevant skills/*/SKILL.md required by the task

Do not treat a historical plan as the current research direction without checking CURRENT_STATUS and the latest research branch.

### Plan before implementation or GPU execution

Before changing experiment semantics or launching a formal GPU run, create the stage's DESIGN.md from docs/research/EXPERIMENT_TEMPLATE.md. It must state the Research Question, falsifiable Hypothesis, Scope, Guardrails, Controls, Metrics, Definition of Done, Stop Conditions, Run Budget, and Deliverables.

**Definition of Done is mandatory before the first experiment run.** Each execution step and Gate must have an observable acceptance rule and a named evidence artifact. Do not start an expensive or confirmatory GPU run while a required threshold, control, sample unit, or stop rule is undefined. If the work is exploratory, label it EXPLORATORY, state what it can and cannot prove, and do not report confirmatory PASS. Obtain user approval before exceeding the agreed GPU/time budget or changing the research question, primary variables, controls, statistical method, or acceptance thresholds.

Once the plan is approved, execute autonomously within its scope. Do not ask for approval again for routine implementation and debugging that preserve the approved contract.

### Scientific guardrails

- The project objective is to reduce peak memory on every participating GPU by placing required activation Replay in a suitable communication process, while hiding as much recomputation time as possible.
- For end-to-end claims, compare N (No-Recompute), R (same recomputation without target communication overlap), and O (same recomputation overlapped with the target communication). R and O must have the same checkpoint boundaries, Replay count, and effective work.
- Report per-rank peak allocated memory and require every target GPU to meet the pre-registered reduction threshold before claiming all-GPU memory reduction. Report reserved and NVML memory separately.
- Report time saved as T_R - T_O, plus the net Step Time change T_O - T_N. Use full-rank step time and independent process launches as the performance unit.
- P21 communication-primitive × GEMM resource contention is the core research line. Measure communication slowdown and GEMM slowdown separately. Do not select a communication primitive based only on overlap duration or overlap ratio.
- P27 showed that the largest A2A overlap ratios did not produce a speedup or memory reduction under the tested fixed Replay policy. Treat overlap as a mechanism observation, not a performance conclusion.
- P23–P24 fixed CTA tuning is NO-GO for the tested workloads. Preserve NCCL default auto-tuning unless a new isolated, critical-path hypothesis is approved.
- Correctness, real GPU overlap, memory savings, Step Time savings, and scientific support are separate claims. Never infer one from another.
- Do not alter model, data, seed, parallel layout, NCCL algorithm/protocol, communication size, or statistical rules unless explicitly declared as experimental variables in DESIGN.md.
- Keep experimental flags default-off and preserve the native training path when the experiment is disabled.

### Gate-by-Gate execution

Follow docs/research/EXPERIMENT_PROTOCOL.md in order: Step 0 Research Contract; Step 1 source/environment preflight; Gate A static and minimal function checks; Gate B full-rank correctness; Gate C GPU timeline and dependency validation; Gate D no-Profiler performance and per-rank memory; Gate E independent re-analysis and archive validation.

A failed Gate blocks later Gates unless DESIGN.md explicitly defines a diagnostic-only continuation. Mark unexecuted checks NOT RUN; never imply PASS. Stop immediately on unexplained numerical, RNG, routing, rank-order, or cache-lifecycle mismatch. Preserve the failing artifacts.

### Reporting and stage completion

Every stage report must separate:
- Experiment validity: which Gates passed, failed, or were not run.
- Research outcome: hypothesis supported, rejected, partially supported, or inconclusive.
- Scope: exact model, hardware, topology, workload, and sample limits.

Use PASS, PARTIAL, NO-GO, INCONCLUSIVE, and NOT RUN as defined in the protocol. A stage may have correctness and overlap PASS while its proposed policy is NO-GO. A stage is complete only after Gate E and archive updates.

Update both research_archive/README.md and the concise human-readable research_archive/CURRENT_STATUS.md after every completed P stage. The latter must remain brief: stage, question tested, and principal result only.

### Git and evidence hygiene

Start each P-stage or workflow change from the latest relevant research branch and create a new branch. Record the base branch and commit in the design/report. Do not rewrite historical P-stage commits, force-push shared branches, overwrite raw data, or delete failed runs.
