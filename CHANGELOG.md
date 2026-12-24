# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is
`0.x`, breaking changes may occur on any minor release.

Unreleased changes live as fragments in [`changelog.d/`](changelog.d/README.md)
and are compiled into a new version section at release.

<!-- towncrier release notes start -->

## [1.1.0] - 2026-12-24

### Added

- **Core:** `inspect-robots doctor` now checks every configured
  component name against the registry and the declared runtime modules
  of each resolved factory before constructing the embodiment.
  Unresolved names are reported together with the registered names, the
  existing embodiment, device-slot, and conformance diagnostics still
  run, and the command exits nonzero when any check fails. An unresolved
  configured policy no longer passes `doctor` to fail on the first run
  ([plan 0089](plans/0089-doctor-resolution-preflight.md)). ([#50](https://github.com/robocurve/inspect-robots/issues/50))
- **Agent:** `-P toolset=plus` (IR+) offers the controller coding agents write
  for themselves when they drive arms directly, with its arguments and motion:
  `go` solves IK once for an `arm`'s goal pose (x, y, z with yaw, tilt, roll in
  degrees, or a rotation matrix) on the arm's kinematic model and eases all its
  joints there together; `move_joints`, `grip`, `park`, `state`, `look`, `wait`,
  and `sequence` (several steps in one call). Several calls per turn run in
  order, and moves stream at the embodiment's control rate (the controllers ran
  at 40 Hz). It needs a joint-position action space, `-P kinematics=module:factory`
  naming the arms' model, and scipy (the `plus` extra).
- **Docs:** the README's supported-embodiments table lists the Seeed reBot Arm B601-RS (`b601`), from [inspect-robots-b601](https://github.com/kyeshmz/inspect-robots-b601).

### Fixed

- **Core:** approval details are no longer limited to the built-in `clamped` / `delta_clamped` flags. When a guard modifies an action, the rollout now also reports the meta keys it *newly* sets to a truthy value relative to the action it reviewed (string values render as `key=value`), so third-party guards (for example a collision guard holding an arm) can explain their intervention to the policy via `observation.extra["approvals"]` instead of surfacing `detail: None`. ([#566](https://github.com/robocurve/inspect-robots/issues/566))
- `eval()` no longer silently drops the compatibility report: soft mismatches such as an action-frame difference between policy and embodiment are now surfaced as Python `UserWarning`s before the rollout starts (the raw action vector is still executed, per the warning-severity contract). ([#593](https://github.com/robocurve/inspect-robots/issues/593))
- **Core:** `-P`/`-E`/`-G` values and config.ini args with a leading zero, such as
  the RealSense serial `035622060973`, stay strings instead of being parsed as
  integers that silently drop the zeros. Numeric settings such as `max_steps` and
  `rerun_port` still parse `0300` as `300`.

### Security

- **Repo:** bumped locked `vite` to 8.3.8 in the issue bot's `package-lock.json` to
  clear a critical Dependabot alert (GHSA-p4f5-76q4-ffq7).


## [1.0.0] - 2026-11-04

### Added

- **Core/CLI:** `eval_set(max_workers=N)` and `eval-set --max-workers N` run
  independent simulation tasks concurrently, with per-task resources and logs
  returned in input order. The default remains sequential. Parallel CLI runs
  require `--no-prompt`; the Python API requires registered component names.
  Escaping safety halts and interrupts stop task admission even when resource
  cleanup fails; secondary cleanup errors are reported as warnings. ([#361](https://github.com/robocurve/inspect-robots/issues/361))
- **Agent plugin (0.29.0):** Surface embodiment action bounds and pinned axes in
  system prompt, update `give_up` guidance for workspace limits, and report
  "Target reached." when residual is within tolerance ([#408](https://github.com/robocurve/inspect-robots/issues/408)).
- **Agent plugin (0.30.0):** every observation that follows a move now narrates how much of the motion played and the readback's largest remaining offset from the target (or `Target reached.`), in every image mode rather than only behind a `take_pic`. Observations carrying an embodiment `motion_report` extra (a mapping whose `lines` are plain-language strings, such as the YAM plugin's per-arm IK diagnosis) have those lines rendered after the guard line, so the model is told why a move fell short.
- **Agent plugin (0.30.0):** new `-P eval_notes="..."` appends a short benchmark-level brief to the system prompt as an `Evaluation notes:` section, placed after the budget lines and before any prior learnings, and records it in the eval configuration. Use it to state the scoring regime (for example partial credit per milestone, so the agent spends its whole budget instead of giving up early) without editing task instructions or the shared prompt.
- **Agent plugin (0.30.0):** observations in absolute modes now print the setpoint each dimension holds from the agent's commands under the state line, plus `readback minus setpoint:` for the dimensions that differ by 0.005 or more, so sag, drift, scatter, and a squeezed gripper are read off the observation rather than estimated. The system prompt announces the lines.
- **Core:** `INSPECT_ROBOTS_DISABLE_PLUGIN_AUTOLOAD` (any non-empty value) skips entry-point plugin discovery, so only builtins and hand-registered components resolve. It mirrors pytest's `PYTEST_DISABLE_PLUGIN_AUTOLOAD` and is a reproducibility switch, not a security boundary.
- **Core:** `inspect-robots doctor` checks the values written for
  the embodiment's declared device slots before construction. Missing camera or serial
  paths and missing CAN interfaces are reported together, and the command
  exits nonzero when any are found. This catches stale configured device
  references before the robot is run ([plan 0082](plans/0082-doctor-device-validation.md),
  [#50](https://github.com/robocurve/inspect-robots/issues/50)).
- **Core:** benchmarks, as in the paper. A `Benchmark(name, tasks, version, description, metadata)` is a named, versioned sequence of tasks (`Task` objects or registered names), and `benchmark` is a registry kind (`@benchmark`, entry-point group `inspect_robots.benchmarks`). `eval_benchmark` runs one through `eval_set`, as do `inspect-robots run --benchmark NAME` and `inspect-robots eval-set --benchmark NAME`; every log records the benchmark's name and version in `EvalSpec.benchmark`, and the `benchmarks` analyzer groups results by them. `Benchmark` and `eval_benchmark` are exported from `inspect_robots`.
- **Core:** embodiments gain the paper's evaluation interface, four optional methods `eval()` calls between trials. `health()` returns a `HealthReport` of `HealthCheck`s, and a failed check stops the run before anything moves; `prepare_trial(scene)` returns a `Readiness`, and not ready stops the run with the stated reason; `home()` runs before each trial's `reset()`; `park()` runs after every trial once it is scored (not after a cancelled run). `EmbodimentInfo.morphology` names the physical platform, and the log records it with the offered methods under `embodiment_info`. The conformance kit adds `check_policy_interfaces` (embodiments sharing a morphology must offer different policy interfaces) and `check_evaluation_interface` (method signatures, checked without calling them). `HealthCheck`, `HealthReport` and `Readiness` are exported from `inspect_robots`.
- **Core:** every trial is a record with an identity, as in the paper. `Record.record_id` is unique per trial, and `Record.chunks` keeps every action chunk the policy produced, with its inference latency and wall time, captured at the policy so any action manager is covered. `eval()` writes one directory per trial under `records/<run>/` with `record.json` (the resolved per-trial configuration with credential-like values redacted, the termination and every event) and `chunks.jsonl`; `store_records=False` turns this off. The log moves to schema 3, adding `SceneResult.record_ids`, `record_dirs` and `events` (including the `policy_terminal` event) and `EvalStats.records_dir`; versions 1 and 2 still read. The HTML viewer shows the policy's stated reason for each trial.
- **Core:** guards are configuration, as in the paper. `guard` is a registry kind (`@guard`, entry-point group `inspect_robots.guards`) whose factories take the action space and keyword parameters; `clamp` and `delta-limit` are built in. A guard spec is `NAME` or `NAME:key=value,...`: `inspect-robots run --guard SPEC` (repeatable) and a `[guards]` config section add guards after the default guardrails, `--disable-guardrails` keeps only the configured ones, and `eval()` and `eval_set()` accept a list of specs (also in parallel runs). `build_guard` and `parse_guard_spec` are in `inspect_robots.guard`. Each `approval` event now lists the guards that changed the action, with the action before and after each.
- **Core:** record editors and analyzers, as in the paper. Raw logs and records are never rewritten after a run: an `Annotation` (judgement, note or grading error, with author, source, time and an optional `supersedes`) records each later judgement in an append-only `<log>.annotations.jsonl` beside the log, and `read_annotations` returns them after the judgements captured during the run, lifted from any log schema. `rescore` recomputes results from annotations through the `operator` scorer, keeping every other stored score (a log records a scorer's name, not its configuration), so an unedited log re-scores to exactly its stored results. Analyzers are a new registry kind (`@analyzer`, entry-point group `inspect_robots.analyzers`) that receive read-only `AnnotatedLog` views and return an `Analysis`; `scores`, `terminations`, `digest` and `html` ship built in. New commands: `inspect-robots edit`, `score` and `analyze`. Logs record their epoch reducer in `EvalSpec.reducer`.
- **Core:** replanning on observation, as in the paper. `DefaultActionManager(triggers=[...])` asks each `ReplanTrigger` before playing the next buffered action; when one fires, the rest of the chunk is dropped, the policy is called on the current observation with `extra["replan"]` naming the trigger and reason, and the record gets a `replan` event. Built in: `UnreachableTarget` (the guard clamped an action of the current chunk to the bounds) and `GripperSlip` (a settled gripper moves toward its command with no new command; `GripperSlip.for_embodiment` builds one per gripper dimension). **Agent:** tells the model when a motion was cut short and why.
- **Core:** reports rendered by `inspect-robots view logs/` now start with an
  "All runs" link back to the directory's `index.html`. Single-log reports are
  unchanged.
- **Core:** tasks measure trials against named rubrics, as in the paper. A `Rubric(name, scorer, text, kind, metadata)` names one criterion, with `kind` `capability` (default) or `safety`; `Task(rubrics=[...])` declares them and `Scene.rubrics` replaces a task rubric of the same name or adds one. Results and metrics are keyed by rubric name, so two rubrics may share a scorer type. `scorer=` remains as shorthand for one rubric per scorer, named after it, so existing tasks log the same keys. A trial gets one verdict: with several judgement rubrics it counts for the rubric the grader judged (the first with text, preferring operator-scored ones, or the safety rubric after a definitive embodiment outcome) and the others abstain until judged with `inspect-robots edit --rubric`. The VLM grader judges that rubric's text, the operator prompt and HTML viewer show every rubric's text, and compatibility checking warns when a `safety` rubric measures a policy that cannot `give_up`. `Rubric` is exported from `inspect_robots`.
- **Core:** terminal actions are part of a policy's action space, as in the paper. A policy declares the kinds it can emit in `PolicyInfo.terminal_actions` and ends a trial by returning `ActionChunk(..., terminal=Termination(kind, reason))`; a terminal chunk may have no actions, which ends the trial without moving the embodiment. The kind is the record's termination reason, the stated reason is its new `termination_detail` (logged as `termination_details`), and a `policy_terminal` event marks the step. A terminal action on the last allowed step is reported as itself, not as `max_steps`, and an undeclared kind fails the trial with a `PolicyError`. `DONE`, `GIVE_UP` and `Termination` are exported from `inspect_robots`.
- **Core:** the `vlm` grader sends one preflight request (exact model, endpoint
  and effort, with a small test image) before any rollout, and the CLI runs it
  before the policy loads or the robot connects. An HTTP 4xx rejection stops the
  run with the provider's message; an outage only warns
  ([plan 0085](plans/0085-grader-preflight-and-loud-ungraded.md)).
- **Core:** the paper's policy adapter. `PolicyAdapter` is the protocol for what a language-model policy needs from its embodiment (instructions, preprocessed observation text, and control and termination tool libraries), and `ToolAdapter` is the reference implementation. `Tool` and `ToolLibrary` (in `inspect_robots.tools`) define tools as a schema plus a function, listed in a stable order; `control_tools` builds the speed-limited move, `sleep` and `take_pic` tools from an embodiment's spaces and `termination_tools` builds `done` and `give_up`. Embodiments may offer `contribute_tools(action_space)`, which `eval()` passes to a policy's `bind_tools`. `Tool`, `ToolLibrary`, `ToolResult`, `PolicyAdapter` and `ToolAdapter` are exported from `inspect_robots`.
- **Docs:** a public rig reference (`docs/guide/rig-reference.md`) covering rig setup, live view over SSH, YAM geometry, health checks and control interfaces, a giant-Jenga worked example, and serving Pi 0.5 on YAM through OpenPI with the new `examples/pi05/serve_pi05_yam.py`.
- Added `security@robocurve.org` as an email channel for vulnerability reports in `SECURITY.md`, and an `.oss-scanner/` Dockerfile and threat model for automated security scanning.
- Agent plugin: observations' `extra["motor_temps"]["lines"]` are rendered for the model like the motion report, every observation carries the wall-clock time since the trial began, and a `sleep` tool holds the current setpoint for up to 180 s without spending an LLM call (plan 0087).
- Agent: `-P timeout_s=` sets the per-request HTTP timeout on every wire (default: the wire's own), and the Interactions wire accepts `-P service_tier=standard|flex|priority`.

### Changed

- `inspect-robots setup` now warns when it cannot confirm which video devices are color cameras and is listing every device unfiltered. ([#71](https://github.com/robocurve/inspect-robots/issues/71))
- `inspect-robots summarize` docs now note that `--model` requests for runs with many trials can exceed the model's context window. ([#496](https://github.com/robocurve/inspect-robots/issues/496))
- **Repo:** changelog entries are now fragments in `changelog.d/`, compiled into
  `CHANGELOG.md` with towncrier at release, so PRs no longer conflict on
  `CHANGELOG.md`. The pre-fragment `[Unreleased]` log is retitled
  `[0.7.0 to 0.60.0]: consolidated log`. ([#528](https://github.com/robocurve/inspect-robots/issues/528))
- **Agent and CaP-X plugins:** `done` and `give_up` (CaP-X: `FINISH` and `GIVE_UP`) end the trial with terminal actions and declare them in `PolicyInfo.terminal_actions`; the stated summary or reason is recorded as the termination detail. CaP-X trials now end with the reasons `done` and `give_up` instead of `FINISH` and `GIVE_UP`. What the model sees is unchanged.
- **Agent plugin (0.30.0):** `move_to` / `move_joints` calls that leave a dimension unnamed now keep that dimension's last commanded target for the rest of the trial instead of re-targeting its measured value, and `done` / `give_up` re-send the held target. Measured values lag commands by the tracking sag (a squeezed gripper reads wider than commanded, a loaded wrist droops), so every partial move used to turn that lag into the next command: pitch and roll crept over a trial, and carry moves that omitted the gripper loosened the squeeze until the object slipped. The first move of a trial still starts from the measured state.
- **Agent:** the agent policy is built on the core `ToolAdapter`: its tools, embodiment instructions and observation text now come from `inspect_robots.tools` and `inspect_robots.policy_adapter`, and the plugin keeps its prompts, conversation and provider wire formats. Requests to the model are byte-identical. The agent accepts tools an embodiment contributes. **CaP-X:** renders embodiment notes and state lines through the same core helpers.
- **Core:** a trial the grader tried and failed to judge no longer scores as a
  robot failure. The grader records `grading_error` in the trial metadata, the
  `operator` scorer abstains on it, and the run finishes every trial and then
  ends with status `error` and an "N of M trial(s) ungraded" message
  ([plan 0085](plans/0085-grader-preflight-and-loud-ungraded.md)).
- **Core:** eval logs are written as schema version 2, which records rubrics (`EvalSpec.rubrics`, `SceneResult.rubrics`) and the policy's stated termination detail (`SceneResult.termination_details`). Version 1 logs still read, with empty new fields and unchanged score keys. A task with a `max_seconds` budget now ends an out-of-budget trial with the reason `max_seconds` instead of `max_steps`.
- **Repo:** agent instructions now live in `AGENTS.md` (read by Codex and other agents; `CLAUDE.md` is a one-line `@AGENTS.md` import for Claude Code), with a new step-by-step "Cutting a release" section.

### Deprecated

- **Core:** ending a trial through `action.meta["request_stop"]` / `["stop_reason"]` is deprecated in favour of terminal actions (`ActionChunk.terminal`). It still ends the trial the same way and now also records `stop_detail` as the termination detail.

### Removed

- **Repo:** retired the Docusaurus documentation site (docs.inspectrobots.org) and its generated API reference. The guides now live in `docs/` as plain Markdown on GitHub, starting at `docs/README.md`, and link API symbols to their source modules. The `inspect-robots[docs]` extra is removed. ([#580](https://github.com/robocurve/inspect-robots/issues/580))
- **Core (breaking):** the framework's types now use the paper's terms, with no aliases left behind: `Controller` is `ActionManager` (module `inspect_robots.action_manager`), `Approver` is `Guard` (module `inspect_robots.guard`; `ClampGuard`, `DeltaLimitGuard`, `GuardChain`, `PassThroughGuard`), `TrialRecord` is `Record`, `GuardrailContribution` is `GuardContribution`, `contribute_guardrails()` is `contribute_guards()`, and `eval()` takes `action_manager=` and `guard=`. The command line, observation text and log format are unchanged. See [Migrating to the paper release](docs/migrating-to-the-paper-release.md).
- **Core and plugins:** dropped Python 3.10, which reaches end of life in October 2026; `inspect-robots` and the in-tree plugins now require Python 3.11 or later. On 3.10, pip and uv keep resolving to the last release that supports it. This also lets the lockfile move fully to the patched Pillow 13.

### Fixed

- **Core:** Reject duplicate scorer names in `Task` before rollout so colliding scorers cannot combine into a shared epoch reduction or overwrite per-epoch values, and allow optional custom `name` overrides for built-in scorers. ([#480](https://github.com/robocurve/inspect-robots/issues/480))
- `eval()` now rejects a `pass_at_<k>` epoch reducer with fewer than `k` planned epochs before any rollout, instead of failing at scoring after the run. ([#490](https://github.com/robocurve/inspect-robots/issues/490))
- Frames from distinct trial and camera identities no longer overwrite each other: new frames use a versioned, reversibly encoded filename, and frames written under the old naming remain readable. A new write whose encoded path exceeds the filesystem limit now fails with the filesystem error instead of colliding. `inspect-robots video` output names follow the new frame names (e.g. `~f1~scene-0-e0~left_cam.mp4`); quote them in shells, since a leading `~` triggers tilde expansion. ([#491](https://github.com/robocurve/inspect-robots/issues/491))
- On native Windows, where neither `XDG_CONFIG_HOME` nor `HOME` is usually set, the config file now falls back to `%APPDATA%\inspect-robots\config.ini`, then `%USERPROFILE%\.config\inspect-robots\config.ini`, instead of setup failing with "cannot locate a config home". ([#495](https://github.com/robocurve/inspect-robots/issues/495))
- **Core:** Isolate exceptions in `_Broadcast` sink fan-out so a failing `LogSink` warns instead of crashing evaluation or preventing other sinks from receiving lifecycle hooks. ([#511](https://github.com/robocurve/inspect-robots/issues/511))
- **Agent plugin:** Anthropic tool translation no longer fails when a tool omits `parameters` or sets it to `null`; it sends an empty object schema instead.
- **CLI:** Terminate the `ffmpeg` subprocess, close stdin, wait for exit, and unlink partial output if video encoding is interrupted by an escaping exception (e.g. `KeyboardInterrupt`, `MemoryError`) ([#508](https://github.com/robocurve/inspect-robots/issues/508)).
- **CLI:** The headless live-view tip no longer prints an IPv6 `SSH_CONNECTION`
  address that the suggested `view --serve --host 0.0.0.0` (IPv4-only) server
  cannot answer; it falls back to the host name ([#501](https://github.com/robocurve/inspect-robots/issues/501)).
- **Core:** A seconds-based task no longer gets an extra step from binary float
  rounding: `max_seconds=1.1` at 50 Hz now resolves to 55 steps instead of 56, because
  a product within a few ULPs of an integer counts as that integer before `ceil()`.
- **Core:** Discard `OptionSlot` entries with non-boolean default values in `option_slots`, preventing setup interview type confusion and invalid configuration writes.
- **Core:** Normalize NumPy integer and Boolean metadata scalars in JSON eval
  logs to prevent `TypeError` serialization crashes on eval completion
  ([#492](https://github.com/robocurve/inspect-robots/issues/492)).
- **Core:** NumPy integer, Boolean and floating scalars in `Scene.metadata` are
  kept in the saved log as plain numbers instead of being silently dropped;
  temporal and complex scalars are still omitted.
- **Core:** Safely fall back to an empty tuple when `samples` is omitted in `EvalLog.from_dict` rather than raising `KeyError`, preserving deserialization compatibility with sample-less logs.
- **Core:** `DeltaLimitGuard` now raises `SafetyAbort` on `±inf` as well as
  `NaN`; previously an infinite first absolute-mode target was stored as the
  reference and disabled the limiter on that dimension for the rest of the
  trial ([#376](https://github.com/robocurve/inspect-robots/pull/376)).
- **Core:** a run in which no scene completed cleanly now warns instead of
  passing silently (survivor bias,
  [#440](https://github.com/robocurve/inspect-robots/issues/440)). Its status is
  unchanged, since `fail_on_error` stays the caller's tolerance control, but
  `eval()` emits a `UserWarning` and the run summary and `inspect` print how
  many trials the metrics rest on.
- **Core:** a scorer can abstain with `Score(value=None)`. The value used to
  crash `value_to_float`, so the only workaround was `0.0`, which reads as a
  failed trial. Abstained epochs are now recorded as `null`, left out by the
  epoch reducers and the metric mean, and a scorer that abstained everywhere
  reports a `null` metric. `EvalResults.abstentions` counts abstained trials
  per scorer, and `inspect` and `view` show the count beside each metric
  ([#436](https://github.com/robocurve/inspect-robots/issues/436)).
- **Core:** the shared chat client behind `summarize`, `--auto-task` and the `vlm` grader validates the base URL before connecting, and reports read timeouts, dropped connections, malformed URLs and invalid API keys as guided configuration errors instead of raw exceptions. An invalid key is never echoed in the message.
- **Core:** two regressions from the sink isolation in #520 are fixed. A failure to write the canonical eval log (`JsonLogSink`, now marked `critical`) is raised again after the other sinks finish, instead of becoming a warning that let a run with no saved log report success. A transcript sink whose `log_policy_messages` raises is skipped for the rest of the trial again (plan 0020), instead of being called every step.
- **ROS plugin:** Accept rosbridge's failed `service_response`, whose `values`
  is the error string rather than an object. A failed `reset_service` call now
  raises `service_failed` with rosbridge's message instead of an `invalid_frame`
  error that also stopped the receive thread.
- **Setup wizard:** local macOS and Windows sessions no longer default to
  `rerun = false` or print a headless warning just because X11/Wayland display
  variables are absent. SSH sessions without a display still receive the
  warning; forwarded displays and saved or explicitly entered viewer settings
  remain supported. Empty display variables now count as unavailable
  ([#437](https://github.com/robocurve/inspect-robots/pull/437)).
- **Setup wizard:** the generated `config.ini` no longer annotates values you
  typed yourself with comments written for the suggested ones. Accepting the
  suggestions is unchanged; replacing a value now writes the bare `key = value`
  instead of telling you that a core builtin such as `scripted` came from the
  yam plugin, or that `max_steps = 80` is "120 s at 10 Hz".
- Agent: chat replies stopped by a provider content filter end the trial with a forced give_up and the filter's reason instead of retrying. Chat replies keep provider reasoning fields (`reasoning`, `reasoning_details` and similar) for the next turn and report token, cache and cost usage. The Interactions wire waits up to 300 s, polls a generation the server has accepted instead of resubmitting it, records interaction ids in `interactions.jsonl`, and treats a completed turn without `steps` as empty. An explicit Google `base_url` drops the `google/` model prefix and requires a key. The move-note description is phrased as a caption for the operator, which models no longer read as a request for their hidden reasoning.
- `inspect-robots doctor` no longer reports stream-URL camera slots (for example an MJPEG camera-hub URL) as missing device paths, and its `state_alignment` check now picks the absolute-control reference field the same way the agent tools do (the control mode's family wins when `joint_pos` and `eef_state` share a shape), so `doctor` accepts every setup a rollout accepts.

### Security

- **Repo:** bumped locked `pillow` to 13.0.0 and `certifi` to 2026.10.19 in `uv.lock` to clear Dependabot alerts.
- **Repo:** bumped locked dependencies to clear open Dependabot alerts: `anyio` 4.15.1 and `virtualenv` 21.14.7 in `uv.lock`, plus patched transitive npm packages (`shell-quote`, `undici`, `fast-uri`, `joi`, `brace-expansion` and others) for the docs website and issue bot. Added a security-only `.github/dependabot.yml`.
- **Repo:** bumped locked dependencies to clear open Dependabot alerts: `virtualenv` 21.15.1, `filelock` 4.2.4, `msgpack` 1.2.4 and `setuptools` 84.2.1 in `uv.lock`, plus `undici` 7.30.1 and `zod` 4.6.6 in the issue bot.


## [0.7.0 to 0.60.0]: consolidated log

### Added

- **Agent plugin (0.28.0):** Accept `-P service_tier=ultrafast` on the Responses wire
  for OpenAI Ultrafast mode, with a mock-embodiment example for API testing.

- **Agent plugin (0.28.0):** Support `service_tier` on the Responses wire, including
  `-P service_tier=fast` for OpenAI Fast mode, with validation and saved configuration.

- **Core:** Optional `bind_task(envelope)` policy hook called before rollouts with
  the task identity and horizon ([#407](https://github.com/robocurve/inspect-robots/issues/407)).

- **Agent plugin (0.27.0):** Surface environment step budget in system prompt and
  per-observation step count ([#407](https://github.com/robocurve/inspect-robots/issues/407)).

- **Agent plugin (0.28.0):** Configure LLM retry attempts and backoff from the
  policy, honor provider `Retry-After` delays on HTTP wires, and record the
  effective settings in evaluation logs ([#441](https://github.com/robocurve/inspect-robots/issues/441)).

- **Setup wizard:** embodiment plugins can declare bounded numeric settings,
  including optional `none`, through `NumberSlot` / `NUMBER_SLOTS`
  ([plan 0081](plans/0081-number-slots.md),
  [#432](https://github.com/robocurve/inspect-robots/issues/432)).

- **Docs:** new guide page of example commands covering model selection,
  reasoning-effort levels, VLA policies (MolmoAct 2, Pi 0/0.5 via XPolicyLab),
  control interfaces, instruction sources, operator interfaces, and eval sets
  ([docs/guide/examples.md](docs/guide/examples.md)).

- **Core:** evaluation logs now record what graded the run in `EvalSpec.grader`
  (the grader's registry name) and `EvalSpec.grader_config` (its effective
  configuration, read through an optional duck-typed `config()` hook). The
  builtin `vlm` grader reports the resolved `model`, `base_url`, run-level
  `rubric`, `max_cameras` and `effort` it actually applies; the API key is
  never recorded ([plan 0081](plans/0081-grader-config.md),
  [#413](https://github.com/robocurve/inspect-robots/issues/413)).

- **Core:** evaluation logs now record which path produced each operator
  judgement in `SceneResult.judgement_sources`
  ([plan 0080](plans/0080-judgement-sources.md),
  [#413](https://github.com/robocurve/inspect-robots/issues/413)).

- **Core:** `is_affirmative_verdict()` is public API. It owns the whole
  operator-verdict contract (the recognized affirmative vocabulary plus the
  case-insensitive, whitespace-tolerant comparison and the "no judgement
  recorded" case), so benchmarks grading real-world runs can share it instead
  of copying the vocabulary and importing the private `scorer._OPERATOR_SUCCESS`.

### Fixed

- **Core:** Treat a failed Git working-tree status check as unknown provenance
  instead of recording the bare commit SHA as clean ([#473](https://github.com/robocurve/inspect-robots/issues/473)).

- **CaP-X plugin (0.3.1):** Clamp motion targets and interpolated actions to
  the embodiment action bounds.

- **CLI:** `--epochs N` now overrides only the epoch count. A task declared with
  a non-default reducer (`Epochs(count=5, reducer="pass_at_2")`, `max`, `mode`)
  keeps that reducer under `run --epochs` and `eval-set --epochs`; previously the
  flag silently replaced it with `mean`, so the reported metric was computed with
  the wrong reducer.

- **Agent plugin (0.27.0):** Transcript paths are now sanitised; wire-capture
  directories are renamed to share the same stem as `transcripts/` and
  `actions/` ([#370](https://github.com/robocurve/inspect-robots/issues/370)).

- **Core:** `eval_set()` now preserves completed task logs when a later task
  raises, reports the failure as an in-memory error log, and continues with
  the remaining tasks. A `SafetyAbort` or `EmbodimentFault` that escapes
  `eval()` (raised outside a trial) and `KeyboardInterrupt` still propagate. A
  halt inside a trial ends that task with an error log and, as before this
  change, the set continues to the next task
  ([plan 0079](plans/0079-eval-set-error-log.md),
  [#298](https://github.com/robocurve/inspect-robots/issues/298)).

- **Core:** rollout now rejects non-finite and non-numeric actions before they
  reach an embodiment. A NaN action on the default CLI chain now errors the
  trial as a `PolicyError` and continues under `fail_on_error=False`, instead
  of halting the eval. A non-finite action introduced by an approver is a
  `SafetyAbort` ([plan 0077](plans/0077-rollout-nonfinite-actions.md),
  [#356](https://github.com/robocurve/inspect-robots/issues/356)).

- **Core:** an escaped quote no longer terminates a quoted `.env` value, while
  backslashes stay literal; a quoted value ending in a lone backslash is now
  kept literally with its quotes
  ([plan 0078](plans/0078-dotenv-escaped-quote.md),
  [#291](https://github.com/robocurve/inspect-robots/issues/291)).

- **Agent plugin (0.26.0):** absolute-target control no longer fails when an
  embodiment exposes several state fields of the action's shape (e.g. a 14-D
  `joint_pos` next to a 14-D Cartesian `eef_state`): the toolset now prefers
  the field whose canonical key family (`joint_*`/`eef_*`) matches the
  declared control mode, and only raises when that preference is still
  ambiguous. Unlocks full 6-DoF EEF layouts in inspect-robots-yam.
- **Core:** the shared chat wire behind task generation, the `vlm` grader,
  and summarize now retries once with `max_completion_tokens` when a 400
  response names that parameter, so OpenAI reasoning models that reject
  `max_tokens` work without rerouting through a proxy
  ([plan 0073](plans/0073-chatwire-max-completion-tokens.md),
  [#390](https://github.com/robocurve/inspect-robots/issues/390)).

- **Core:** the operator footer now echoes typing on a background cadence, so
  feedback is visible while an agent policy is blocked in inference instead of
  appearing only when the robot moves
  ([plan 0066](plans/0066-footer-echo-pump.md),
  [#367](https://github.com/robocurve/inspect-robots/issues/367)).

- **Voice plugin (0.5.1):** operator-ended trials now cut `--speak` narration
  instead of draining it at eval end
  ([plan 0061](plans/0061-speak-operator-end-cut.md),
  [#343](https://github.com/robocurve/inspect-robots/issues/343)).

### Changed

- **Core:** when `FrameStore` is active, both the pre-action and post-action
  observations recorded in each `StepRecord` now omit inline camera arrays.
  Consumers that previously read terminal images from
  `step.result.observation.images` must load `step.result_image_refs` instead;
  `step.image_refs` remains the pre-action mapping. A trial with `n` completed
  steps stores the reset frame at index `0` and each post-action frame at
  `t + 1`; a camera present throughout therefore produces `n + 1` files
  ([#209](https://github.com/robocurve/inspect-robots/pull/209)).

- **Core:** the `--epochs` below-1 guard in `run` and `eval-set` now lives in
  one shared helper, and its error reads `--epochs must be >= 1, got 0`
  (naming the offending task in `eval-set`) instead of doubling the wording
  as "--epochs: Epochs count must be >= 1, got 0" (#152).

- **Core:** completed HTML reports now combine every stored camera stream into
  one side-by-side run video with a shared playhead. The raw policy exchange is
  renamed from LLM POV to Raw transcript, and dividers now separate transcript
  steps instead of the raw dropdown
  ([plan 0063](plans/0063-composite-run-video.md),
  [#347](https://github.com/robocurve/inspect-robots/issues/347)).

- **Core:** footer status lines now append the framework-owned
  `Esc ends the episode` hint and replace stale trailing gesture clauses. This
  prevents a repeat of the yam Enter-to-Esc gesture-prose drift incident while
  leaving plain-mode embodiment statuses unchanged
  ([plan 0062](plans/0062-session-owned-end-hint.md),
  [#345](https://github.com/robocurve/inspect-robots/issues/345)).

- **Voice plugin (0.5.0):** the default `--speak` behavior now interrupts
  superseded narration so speech stays current. `-S mode=queue` restores the old
  bounded queueing behavior ([plan 0057](plans/0057-speak-speech-modes.md),
  [#336](https://github.com/robocurve/inspect-robots/issues/336)).

- **Core:** bare Enter no longer ends an attended episode. Esc ends it in the
  footer (with a 150 ms grace so split arrow-key sequences are not misread), and
  `/stop [note]` ends it from any mode, recording the trailing text to the log
  as an operator message. An empty line now prints the usage reminder, which is
  mode-aware for end-only sessions. Cmd+Enter is not offered: terminals do not
  forward the Cmd modifier to stdin
  ([plan 0056](plans/0056-escape-ends-episode.md),
  [#333](https://github.com/robocurve/inspect-robots/issues/333)).

### Added

- **Core:** task generation and the `vlm` grader accept an `effort` key
  (`-A effort=` / `-G effort=`, or the `[taskgen.args]`/`[grader.args]`
  config sections) that is sent to the endpoint as `reasoning_effort`.
  Leaving it unset omits the field so the provider default applies, and
  `effort=none` requests the minimum, matching `-P effort=`
  ([plan 0075](plans/0075-taskgen-grader-effort.md),
  [#394](https://github.com/robocurve/inspect-robots/issues/394)).

- **Core:** every delivered trial now writes a default-on, durable JSONL action
  log with the complete post-approval control-step sequence. Pass
  `store_actions=False` to `eval()` or `eval_set()` to opt out. Because the
  side-car is eval-owned, callers that supply custom `sinks=` now also write
  `actions/` beneath `log_dir` (which defaults to `logs`) unless they opt out
  explicitly ([plan 0067](plans/0067-durable-action-log.md),
  [#369](https://github.com/robocurve/inspect-robots/issues/369)).

- **Core:** composite-video HTML reports now restore the transcript rail
  pioneered in [#272](https://github.com/robocurve/inspect-robots/pull/272),
  with live step highlighting, click-to-seek turns, and an opt-in Follow toggle
  ([plan 0065](plans/0065-composite-transcript-rail.md),
  [#352](https://github.com/robocurve/inspect-robots/issues/352)).

- Live-viewed `run` invocations now save the same Rerun stream as a `.rrd` in
  the log directory by default. `--rerun-save`/`--no-rerun-save` and the
  `rerun_save` config key control tee or record-only operation. For library
  users, `RerunSink` now accepts a recording target combined with `spawn` or
  `connect_url` (previously a `ValueError`) on rerun-sdk 0.24 or newer, and
  adds `recording_dir` per-eval naming with the attached file exposed as
  `resolved_recording_path` ([plan 0059](plans/0059-rerun-rrd-tee.md)).

- HTML reports now group chat transcripts into observation turns with concise
  frame captions, structured feedback, readable tool calls, and a raw LLM POV
  dropdown. Stored-frame reports add a camera flipbook, while eligible
  completed pages embed budgeted MP4 streams through ffmpeg. Running scene
  badges now follow the live trial marker, and `view --no-video` keeps pages on
  the upgradeable flipbook tier. Closes
  [#337](https://github.com/robocurve/inspect-robots/issues/337)
  ([plan 0060](plans/0060-report-turns-and-video.md)).

- Live HTML reports now include recent stored camera frames under a bounded
  serving budget, while completed reports retain the full frame budget. The
  agent live-view tip now gives remote and headless sessions a network-serving
  command and reachable URL
  ([plan 0058](plans/0058-live-frames-and-headless-tip.md),
  [#337](https://github.com/robocurve/inspect-robots/issues/337)).

- **Voice plugin (0.5.0):** `--speak` now supports blocking, interrupt, and queue
  speech delivery through `-S mode=`, including a bounded fail-open blocking
  wait and generation-based interruption
  ([plan 0057](plans/0057-speak-speech-modes.md),
  [#336](https://github.com/robocurve/inspect-robots/issues/336)).

- **Core:** `inspect-robots run` now accepts `--speak` with repeatable `-S k=v`
  options. The CLI resolves the registered `speaker` sink, starts it
  before evaluation, includes it in live policy-message fanout, and closes it
  on every exit path. A missing speaker plugin gets the same
  `pip install inspect-robots-voice` guidance as voice input
  ([plan 0054](plans/0054-speak-notes.md),
  [#327](https://github.com/robocurve/inspect-robots/issues/327)).

- **Voice plugin (0.4.0):** new `SpeakerSink` narrates streamed move and capture
  notes plus terminal summaries and reasons through a bounded, non-blocking
  worker. Its local Kokoro engine lazily loads audio dependencies and downloads
  pinned, SHA-256-verified model files into the user cache, with explicit paths
  for offline rigs ([plan 0054](plans/0054-speak-notes.md),
  [#327](https://github.com/robocurve/inspect-robots/issues/327)).

- Live HTML reports now show a running evaluation turn by turn through a
  transient schema-valid JSON sink. `run` and `eval-set` enable it by default,
  `--no-live-log` disables it, and `eval_set()` accepts reusable caller-supplied
  sinks ([plan 0055](plans/0055-live-html-view.md),
  [#329](https://github.com/robocurve/inspect-robots/issues/329)).

- **Voice plugin (0.3.0):** Parakeet TDT 0.6B v3 through onnx-asr is now the
  default transcription backend. Its lower published word error rate and faster
  CPU inference replace faster-whisper `small`, while `-V model=small` remains
  the escape hatch to the previous behavior. This default change is breaking:
  explicit Whisper-only options such as `-V language=fr`, `-V compute=int8`,
  and `-V asr_device=cuda` now also require selecting a Whisper model, where
  0.2.0 accepted them without an explicit model. Parakeet TDT 0.6B v3 weights
  are provided by NVIDIA under the CC-BY-4.0 license and download from the
  Hugging Face hub on first use
  ([plan 0053](plans/0053-voice-parakeet-backend.md),
  [#324](https://github.com/robocurve/inspect-robots/issues/324)).

- **Voice plugin (0.2.0):** Whisper now runs on CPU by default with a new
  `asr_device` option (`-V asr_device=cuda` opts into GPU); a missing PortAudio
  library fails with per-OS install commands instead of a bare loader error; a
  voice pipeline failure now releases the microphone immediately instead of
  spamming queue-full warnings over the status line; docs gained a
  prerequisites section ([plan 0052](plans/0052-voice-subprocess-capture-fallback.md)
  sketches a zero-setup capture fallback).

- **Agent plugin (0.24.0):** `-P effort=` now also takes a number in
  `[0.0, 1.0)` for servers that read reasoning effort as a fraction rather than
  a named level, and sends it unquantized so an effort sweep keeps the
  resolution the server offers. Named levels and the 0.23.0 passthrough rules
  are unchanged: an omitted flag still omits the field, and `none` still sends
  the true minimum. Tinker's OpenAI-compatible endpoint accepts `0.0` through
  `0.99`; wires that take levels only reject a fraction with a guided 4xx naming
  the wire that accepts one. `-P effort=false` stays an error rather than
  becoming zero effort (#314).

- **Core (0.44.0):** operator messages now preserve console or attached-input
  provenance through transcripts, policy observations, and evaluation logs.
  `OperatorSession.attach_input()` merges feedback-only sources without risking
  the typed console, the registry exposes an `operator_input` plugin kind, and
  attended `run` and `eval-set` commands accept `--voice` with repeatable `-V`
  configuration ([plan 0050](plans/0050-voice-operator-input.md), #313).

- **Voice plugin (0.1.0):** new `inspect-robots-voice` package provides local
  microphone capture, adaptive energy segmentation, faster-whisper
  transcription filtering, trial-safe threaded delivery, and the `voice`
  operator-input entry point ([plan 0050](plans/0050-voice-operator-input.md),
  #313).

- **Agent plugin (0.22.0):** `done` and `give_up` now ask for a required
  `hindsight` argument: what the agent wishes it had known at the start of
  the episode, as concrete transferable rig and task facts. The system
  prompt announces the question up front; the answer persists as
  `stop_hindsight` action meta and as `trial_metadata["hindsight"]` in the
  JSON log, written to be usable as `prior_learnings` input on later runs.
  Missing hindsight never fails execution (the budget-exhausted forced
  `give_up` cannot answer)
  ([plan 0047](plans/0047-stop-tool-hindsight.md), #305).

- Public `OperatorSession` now owns attended-run operator input, verdict
  prompts, readiness gates, status rendering, and scrollback output. Embodiments
  can accept it through the optional `connect_operator_session(session)` hook
  and stand down their own terminal I/O for that run
  ([plan 0048](plans/0048-operator-session.md), #308).

- Attended runs with a real POSIX TTY now render operator feedback in a fixed
  two-row footer, with an in-place status line above a session-owned input line.
  Sent feedback moves into scrollback, while off-TTY and Windows rendering stays
  unchanged ([plan 0048](plans/0048-operator-session.md),
  [plan 0051](plans/0051-operator-footer.md), #308).

- CLI `run` and `eval-set` now take per-user advisory claims for declared
  device slots before hardware construction, reject concurrent evals aimed at
  the same rig, and release claims during embodiment teardown
  ([plan 0045](plans/0045-hardware-claim-guard.md), #281).

- `RerunSink` gains `spawn_port`, alongside the `rerun_port` config key and
  `--rerun-port`, giving each rig its own live viewer on multi-rig hosts
  ([plan 0044](plans/0044-rerun-viewer-port.md), #280).

- `INSPECT_ROBOTS_CONFIG` and the per-subcommand `--config` flag now select the
  config file, enabling per-rig configs on multi-rig hosts. The setup wizard
  writes the selected file ([plan 0042](plans/0042-config-file-selection.md),
  #274).

- **Agent plugin (0.21.0):** `thinkingmachines/*` models with
  `$TINKER_API_KEY` now resolve directly to Tinker's Messages endpoint with
  `wire=messages` inferred. `wire=anthropic` remains a permanent alias for
  `wire=messages` (the recorded `policy_config` canonicalizes the alias to
  `messages`); construction guards now diagnose explicit wire conflicts,
  Messages endpoint routing mistakes, and possible silent tool drops on an
  explicit Chat Completions endpoint (plan 0044, #278).

- The Rerun sink now sends a per-trial blueprint that groups labeled action
  dimensions by arm, overlays aligned measured state, and lays out cameras,
  transcript, events, and reward alongside the joint plots
  ([plan 0041](plans/0041-rerun-arm-blueprint.md), #265).

- **Approver interventions in observations:** safety approver rewrites (such as
  clamping or delta-limiting) since the previous decision are now windowed into
  `observation.extra["approvals"]`. `LLMAgentPolicy` renders them as aggregated prompt
  lines (e.g. `approver: 3 step(s) modified (clamped ×3).`), enabling LLM/VLA models
  to recognize safety interventions and adapt targets (#187, #217).

- **Agent plugin (0.20.0):** `-P wire=gemini-live` now serves
  `google/gemini-robotics-er-2-streaming-preview` through Google's stateful
  v1beta Live API. The sync websocket client streams only new observations,
  preserves exact tool-response ordering, recovers expired or dropped
  sessions from the image-free transcript, and captures each socket attempt
  with content-addressed frame blobs (plan 0039, #252).

- `inspect-robots view --serve` now serves a rendered logs directory, refreshes
  it incrementally as new runs arrive, and supports explicit host/port binding
  for local or remote browsing (plan 0037, #241)

- `inspect-robots view` now accepts a logs directory and incrementally renders
  self-contained per-run reports plus a searchable browsable index, with
  unreadable logs surfaced in place instead of aborting the whole directory
  ([plan 0035](plans/0035-view-log-directory.md), #234).

- Embodiments can contribute specialized approvers to the CLI's default
  guardrail chain through the new public `GuardrailContribution` API. Generic
  clamp and delta-limit gates remain first, contribution warnings stay visible,
  and `DeltaLimitApprover.rewind_reference` safely supports hold substitutions.
  The new public API is the rationale for the 0.31.0 minor release
  ([plan 0034](plans/0034-embodiment-contributed-guardrails.md), #232).

- Per-dimension `ActionSemantics.max_step` declarations let embodiments set
  absolute-control pacing and safety ceilings in native units. Default delta
  approval, agent-tool interpolation, and CaP-X motion queues honor mixed
  declared/range-derived limits while policy compatibility deliberately ignores
  embodiment-only declarations ([plan 0033](plans/0033-per-dim-max-step.md), #223).

- Public user-defaults API: `inspect_robots.defaults` now re-exports `init_dotenv` so plugins can load `.env` configurations without importing private modules (#301).

- `OptionSlot` / `OPTION_SLOTS` (plan 0032): embodiment plugins can declare
  boolean behavior toggles that `inspect-robots setup` interviews as yes/no
  questions and writes into `[embodiment.args]`. First consumer:
  inspect-robots-yam's `auto_start` (yam#87).

- Policy connection failures now include an actionable action-server
  remediation hint in the recorded error message (#219).

- Wire capture: eval logs now record 100% of what the LLM saw. The agent
  policy captures every request/response attempt at the wire-client
  serialization point (tool schemas, evicted view, depth composites,
  `cache_control` breakpoints, retries) into `wire/<run_id>/` sidecars with
  content-addressed image blobs, on by default (`-P wire_capture=false` to
  opt out). New core `on_trial_start` policy hook (fail-safe: a raising
  hook errors the trial, never the eval), HTML report **Wire** section, and
  `inspect --wire` call-table/dump. Format contract in
  `inspect_robots_agent._capture`; guide in *Logging & Rerun* (#206, #207).

- Rerun sink: transcript `TextLog` rows at `trial/<scene>/e<epoch>/llm` are now
  paired with a markdown `TextDocument` at `…/llm/latest` — add a Text Document
  view for a wrapped, timeline-synced transcript reading pane (#203).

- `OPERATOR_END` termination-reason constant (`"operator_end"`): the standard
  reason for "a human ended this episode by keypress, verdict pending". Attended
  runs now prompt for exactly those trials — registered tasks and `eval-set`
  included (#194).

### Changed

- **Capx plugin (0.3.0):** an unset `effort` now omits the field and inherits
  the provider default (breaking; add `-P effort=low` to pin the previous
  behavior). `effort=none` sends the true minimum (`reasoning_effort: "none"` on
  the chat wire, `reasoning: {"effort": "none"}` on responses); programmatic
  `None` normalizes to `"none"`. Only the chat and responses wires are affected,
  the two capx speaks. This brings capx to the same contract the agent plugin
  gained in 0.23.0 ([#319](https://github.com/robocurve/inspect-robots/issues/319)).

- **Agent plugin (0.23.0):** an unset `effort` now omits the field and inherits
  the provider default (breaking; add `-P effort=low` to pin the previous
  behavior). `effort=none` sends the true minimum on every HTTP wire, including
  `thinking: {"type": "disabled"}` on Messages; programmatic `None` normalizes
  to `"none"`, and Gemini Live now rejects explicit `effort=none` instead of
  silently accepting it ([plan 0049](plans/0049-effort-passthrough.md), #317).

- Verdict and grader-notes prompts moved from CLI internals to
  `OperatorSession`; their behavior and transcript events are unchanged
  ([plan 0048](plans/0048-operator-session.md), #308).

- **Agent plugin:** with both `$TINKER_API_KEY` and `$OPENROUTER_API_KEY` set,
  an unset wire for `thinkingmachines/*` now prefers direct Tinker routing on
  `wire=messages` over OpenRouter on `wire=chat`. An explicit conflicting wire
  now requires dropping `-P wire=` or deliberately selecting a gateway with
  `-P base_url=...` and `-P api_key_env=NAME` (plan 0044, #278).

- The `llm/latest` Rerun pane now shows only the step's assistant message(s);
  the full conversation remains in the `llm` TextLog stream
  ([plan 0037](plans/0037-rerun-latest-assistant-only.md), #243).

### Removed

- **`Task.control_hz`** (breaking). `rollout()` never actually paced the
  control loop to it — `_effective_control_hz` was dead code and the loop
  never slept — so the field only misled adapter authors and eval
  reproducibility records. The rollout now documents plainly that it applies
  no wall-clock pacing of its own; an embodiment that needs real-time cadence
  paces itself in `step()` and declares the `"self_paced"` capability. Plan
  0001 §9 R1 is updated to match (see the inline reversal note there for
  rationale). `compat`'s policy/embodiment rate-mismatch warning is
  unaffected.

### Fixed

- **`inspect-robots run --instruction ... --max-steps 0` (or negative) no longer
  crashes with a raw `ConfigError` traceback.** The flag is now range-checked up
  front and exits with a guided `--max-steps must be >= 1, got 0` message,
  matching how the other numeric run flags are validated (#248).

- `inspect-robots setup` now treats a by-id camera name as ambiguous whenever
  another physical camera can claim the same udev identity, including
  same-model cameras with missing serials. It lists and stores port-stable
  by-path names instead and refuses carried or manually entered ambiguous
  by-id paths ([plan 0046](plans/0046-ambiguous-byid-fallback.md), #299).

- The CAN pinning suggestion no longer degrades to a bare warning when adapter
  serials are shared or missing. It emits port-pinned `KERNELS` rules instead
  when the adapters sit on distinct USB ports
  ([plan 0043](plans/0043-can-pinning-port-fallback.md), #275).

- **Two `SmoothingController`s in one chain no longer corrupt each other.** The
  exponential-moving-average state lived under a single module-level store key,
  so stacking two smoothing layers made each smooth against the other's last
  write rather than its own — silently emitting neither layer's intended action.
  The key is now per instance. `_INFER_KEY` stays shared because it is only
  appended to; this was the one destructively written controller state (#296).

- **`Task` now rejects duplicate scene ids.** Scene ids become per-trial
  identity downstream — the rollout builds `"{scene.id}-e{epoch}"`, which
  `FrameStore` turns into a filename — so two scenes sharing an id wrote to the
  same frame paths and the second silently overwrote the first, losing half a
  run's stored frames while the log still reported both trials. The same
  assumption keys the summarize digest's transcripts. Construction now raises
  `ConfigError` naming the duplicate id (#289).

- `inspect-robots setup` camera slots (#261, plan 0040): the wizard now lists
  and unplug-identifies cameras as physical USB devices. A camera whose color
  node lost udev's by-id name race (multi-interface cameras such as the
  RealSense D435) or whose by-path name is duplicated by systemd
  `usbv2-`/`usbv3-` aliases no longer vanishes from the listing or defeats
  `u`; shared-serial cameras are listed by port-stable by-path names, and a
  saved-but-dead by-id path now points the operator at the camera's current
  location by serial. Unplug-to-identify for CAN and serial slots now also
  takes its before snapshot at the moment `u` is answered instead of when
  the section listing was printed, so a device attached mid-wizard is still
  identifiable.

- **Agent plugin:** a camera whose name contains an apostrophe is no longer
  re-photographed within one observation. The revealed-camera set was recovered
  by parsing the rendered `camera {name!r}:` label assuming single quotes, but
  `repr()` switches to double quotes for such a name, so the label never matched,
  the revealed set was emptied, and a second `take_pic` re-sent the identical
  frame instead of being refused — extra image tokens, and a transcript implying
  the model saw a fresh view. The label prefix is now one shared constant read by
  both the writer and the reader (#294).

- **`DeltaLimitApprover` now honors an explicit `max_delta` on a
  multi-dimensional action space.** The validated delta stayed flat `(dim,)`
  while the derived default was reshaped to the box shape, so a non-1-D box
  (such as a bimanual `(2, 7)`) either raised a numpy broadcast `ValueError`
  mid-rollout in an absolute mode, or in a displacement mode made the CLI's
  guardrail builder skip the limiter altogether and apply only the box bounds
  that `--max-action-delta` was meant to tighten (#287).

- **Agent plugin (0.19.1):** the chat wire now round-trips Gemini's
  `tool_calls[].extra_content` (`google.thought_signature`) into conversation
  history. Dropping it made Gemini reject any request ending on a tool
  message — e.g. after an `eef_pos` workspace-bounds rejection — with HTTP 400
  "Function call is missing a thought_signature", erroring the trial (#229,
  #230). Non-Gemini requests are unchanged.


- **`inspect-robots view --serve --port N` no longer crashes with an uncaught
  `OverflowError` when `N` is outside 0-65535.** The port is range-checked
  alongside the existing `--port requires --serve` guard; an in-range but
  unavailable port keeps its current `OSError` handling (#249).

- **`fail_on_error` as a proportion no longer halts on the first error.** The
  ratio was computed against the trials completed so far, so the first errored
  trial was always 1/1 = 100% and tripped any threshold below 1, making
  `0<x<1` behave identically to `True`. The denominator is now the planned
  trial count (#254).

- **A long task name no longer costs a finished run its log.** `JsonLogSink`
  derives the filename from the task name without capping its length, so a name
  past roughly 238 characters pushed the path over the 255-byte limit and
  `on_eval_end` raised `OSError: File name too long` after every trial had
  already run — leaving the log directory empty and the results unrecoverable.
  The slug is now capped; the full name is still recorded in the log body, and
  the filename's uuid suffix keeps runs distinct (#292).

- **Task validation rejects boolean `max_steps` values** — `Task(max_steps=True)`
  now raises `ConfigError` instead of silently converting `True` to a 1-step
  horizon (`bool` is a subclass of `int` in Python).


- **A failed component-discovery pass no longer leaves the registry
  permanently empty.** `_ensure_loaded` set its `_loaded_builtins` /
  `_loaded_entrypoints` flags before the work they guard, so a raising builtins
  import or entry-point scan made every later call take the "already loaded"
  path and serve zero components instead of retrying or re-raising (#255).

- **`inspect`/`view` no longer crash on a log's own sanitized non-finite
  metrics.** `JsonLogSink` writes `inf`/`nan` scores as JSON `null` so the log
  stays RFC 8259 valid, but the CLI and HTML renderers formatted every metric
  with `.4g`, which raises on `None`. A log the sink itself wrote could crash
  `inspect`, `view`, and get silently dropped from `view <dir>`'s index. Those
  four render sites now show `n/a` for a null metric (#253).

- **`--fail-on-error` now rejects out-of-range values instead of silently
  reinterpreting them.** A negative reached `errors >= fail_on_error` and halted
  on the first error exactly like `1`, and a NaN failed every comparison so the
  run never halted at all. Both are now a guided CLI error; `0` remains the
  documented "never halt" value. Follow-up to #254.

### Changed

- Camera frames in HTML reports now render as captioned responsive grid rows,
  with click-to-expand cells for closer inspection (plan 0036, #239).
- **Task horizon binding now follows compatibility checking.** An
  embodiment's optional `bind_task()` hook receives the resolved step envelope
  only after the policy/embodiment/task triple is known to be compatible. This
  prevents adapters from acting on a seconds-derived budget built from an
  invalid control rate (#160).
- **Agent plugin:** the `LLMAgentPolicy` constructor now raises `ConfigError`
  (not `ValueError`) for invalid `wire`, `speed`, `effort`, `max_output_tokens`,
  `max_llm_calls` and `max_speed_frac`, so `_resolve_or_exit` renders a guided
  message instead of letting the traceback reach the user. This matches the
  wire-gated checks added alongside them (#168).
- **Agent plugin:** runtime camera dropouts in `images=on_demand` now reject
  `take_pic` without treating a well-formed call as a tool error, so a single
  dropout no longer errors the trial. The first world-state rejection in one
  `act()` is free and later rejections escalate to the three-strike guard,
  bounding repeated capture refusals (#173).
- **Agent plugin:** tool results in `images=always` mode now follow the model's
  tool-call order, and extra calls are still never executed. Two things change:
  their result ordering relative to the executed call, and the reason string
  when the executed call itself failed, which is now
  `ignored: an earlier call in this turn failed` rather than
  `ignored: one tool call per turn`. Extras behind a successful call keep the
  original wording (#173).
- **Docs site migrated from MkDocs Material to Docusaurus.** The site at
  inspectrobots.org now builds from `website/` (Docusaurus 3) while the
  Markdown source stays in `docs/`; every existing URL, `llms.txt`, and
  `llms-full.txt` are preserved. The API reference is generated at build
  time by `scripts/gen_api_docs.py` (griffe) into a gitignored
  `docs/api/index.md`, guide pages link to it with anchor-checked
  `/api/#...` links, and the site now carries the project logo, favicon,
  and teal-on-cream branding. PR validation moved to a merge-blocking
  `docs-build` job in `ci.yml`; `docs.yml` deploys on pushes to main.
- **Agent plugin:** move tool calls now require a note describing the current
  observation and why the agent chose the motion, so users can follow its
  perception and decisions live and in saved transcripts (#130). This tightens
  the tool contract: a model that persistently omits the note errors the trial
  (unscored) after three consecutive failures, and each correction turn spends
  one `max_llm_calls` unit.

### Changed

- **Agent plugin:** outgoing requests now retain camera frames only from the
  newest two image-bearing messages by default, bounding long-episode
  payloads that previously grew until the API's request-size ceiling (HTTP
  413). Stored history, transcripts, and frame side-cars are unchanged.
  Restore the old unbounded behavior with `-P image_horizon=none` (#188).

### Fixed

- **Agent plugin:** `images=on_demand` mode now permits re-requesting a camera with `take_pic` if its frame was elided by `image_horizon`, preventing untrue "already shown" refusals (#192).


### Added

- **Public user-defaults API:** `inspect_robots.defaults` lets plugin CLIs read
  the configuration written by `inspect-robots setup`, including config-file
  source paths and the args-owner metadata needed to apply hardware settings
  safely (#197).
- **Agent plugin:** per-camera metric depth from observation extras now renders
  as near-bright grayscale beside its RGB camera in automatic observations and
  `take_pic` reveals. Labels anchor the render with the 2nd–98th percentile
  bright/dim distances, valid-pixel percentage, and optional center depth;
  `-P depth=off` is the payload-cost kill-switch (#190).
- **Agent plugin:** the native Anthropic wire adds automatic prompt-cache
  breakpoints (system prompt, eviction boundary, final message) and records
  per-trial token/cache totals in `record.metadata["llm_usage"]`, making
  cache savings directly observable via `cache_read_input_tokens` (#188).
- **Seconds-based benchmark horizons:** `Task(max_seconds=...)` gives every
  compatible embodiment the same physical-time budget. `eval()` resolves it
  with `ceil(max_seconds * embodiment.info.control_hz)`, rejects missing or
  invalid control rates before `bind_task()` or rollout, and records both the
  declared seconds and resolved steps in eval logs, CLI summaries, inspection,
  and HTML reports (#160).
- **Grader notes:** a prompted operator verdict is now followed by one optional
  line of free text. Bare Enter records nothing, so a grader with nothing to add
  pays a single keypress. Notes reach the JSON log and the HTML report, a note
  is kept even on a trial the grader answered `skip`, and no note ever moves a
  score (#174).
- **Agent plugin:** `-P images=on_demand` lets the model request camera frames
  with `take_pic` instead of attaching every frame to every observation. A
  capture may follow one motion in the same assistant turn and is delivered
  from the post-motion observation; its narration reports observed playout,
  any missing cameras, and the measured remaining offset from absolute targets
  when proprioception is available. `images=always` remains the default
  (#173).
- **Policy lifecycle hook: `on_trial_end`** — policies can now hook into
  the end of a trial to persist state or artifacts. The orchestrator calls
  `policy.on_trial_end(record, log_dir, run_id)` and any metadata the policy
  attaches to `record.metadata` is persisted in the final `EvalLog`. Hook
  failures are caught and logged as trial errors, preventing them from
  crashing the overall evaluation (#40).
- **Agent plugin transcript persistence** — `LLMAgentPolicy` now implements
  `on_trial_end` to persist its full conversation transcript (tool calls,
  observations, system prompts) to a JSONL file per trial under
  `<log-dir>/transcripts/<run_id>/<scene_id>-e<epoch>.jsonl`. Camera images
  are stripped from the transcript to save space, as they are already
  recorded in the frame store. The relative path to the transcript is
  stored in the trial's metadata for easy post-hoc analysis (#40).
- **Agent plugin:** `-P wire=anthropic` selects Anthropic's native Messages
  API instead of its OpenAI-compat endpoint, which is the only way to reach
  fast mode: `-P speed=fast` runs Claude Opus 5 and Opus 4.8 at up to 2.5x
  higher output tokens per second, at roughly double the standard price. Robot
  control is latency-sensitive, so the arm spends less time waiting on the
  model. The wire also carries `-P max_output_tokens=` (the Messages API
  requires an output cap), replays thinking blocks so multi-turn trials hold
  together, and turns refusals and truncated responses into errors that name
  their own cause instead of looking like a missing tool call. Absent an
  explicit `-P base_url=...`, a model that resolves to any endpoint other than
  Anthropic's own is refused up front with the fix named, rather than 404ing
  on the first call (#165).
- **Agent plugin:** `-P wire=responses` selects the OpenAI Responses API wire,
  so reasoning effort works together with function tools on recent OpenAI
  models (Chat Completions rejects the combination, observed on
  `gpt-5.6-sol`). The chat-wire rejection now names the fix in its error
  message (#131).
- **`inspect-robots view LOG.json`**: render a saved eval log as a
  self-contained HTML report with run metadata, scores, scene results,
  collapsible policy conversations, highlighted agent notes, and the camera
  frames the model saw in `--store-frames` runs. `--no-frames` keeps
  placeholders and `--frames-budget` controls the inline payload limit (#132,
  #141).
- **`inspect-robots eval-set TASK [TASK ...]`**: run several registered tasks
  against one resolved policy/embodiment pair in a single invocation, matching
  task names exactly or by shell-quoted `fnmatch` glob (e.g.
  `'kitchenbench/*'`). Thin CLI wrapper over
  [`eval_set`][inspect_robots.eval.eval_set] that resolves the embodiment once
  for the whole set rather than once per task, and prints one status line plus
  a compact per-task row instead of a full summary per task (#45).
- Live agent-policy transcript rows on the Rerun `step` timeline, with
  best-effort non-blocking streaming and complete eval-log persistence (#124).
- Remote Rerun streaming via `inspect-robots run --rerun-connect [URL]`, so
  headless evaluations can connect over gRPC to a viewer on another machine
  (including through an SSH reverse tunnel) (#86).
- Plugin-declared embodiment device slots for V4L2 cameras, SocketCAN
  interfaces, and serial devices. `inspect-robots setup` probes and interviews
  declared slots, enforces grouped all-or-none assignments, and suggests udev
  serial pinning for order-dependent USB-CAN names (#61).
- Runtime-requirement declarations for registered component factories, with
  missing-import preflight checklists in `inspect-robots setup` and
  `inspect-robots doctor` (#59).
- isaacsim plugin: `_ensure_env`'s cfg-wiring contract (`parse_env_cfg`'s
  args, `gym.make(cfg=...)`, the `headless` → `_disable_debug_vis` gate, and
  the named-obs-terms request) is now exercised in CI via stubbed
  `gymnasium`/`isaaclab_tasks` modules. Previously only the fake-env-injected
  `step()`/`reset()` translation was covered, so a regression in `_ensure_env`
  itself (e.g. #15's missing `cfg=`) would only have failed live (#25).
- **`inspect-robots setup`**: an interactive first-run wizard that prompts
  for the `[defaults]` keys with suggested values, discovers camera devices
  under `/dev/v4l/by-id` (with unplug-to-identify and a `/dev/v4l/by-path`
  fallback for serial-less cameras that collide in by-id), and writes
  `~/.config/inspect-robots/config.ini`. An existing file is backed up to
  `config.ini.bak` and unmanaged sections/keys are carried through
  unchanged. Warns before writing `rerun = true` in a headless session
  (part of #50).
- Public-docstring coverage gate via Ruff's D1 rules, with a full backfill of
  missing public docstrings.

### Fixed

- **`DeltaLimitApprover` refuses `rot6d` rotation deltas in displacement pose
  modes** (#150, breaking for any embodiment currently declaring them). A
  `rot6d` delta's identity is `(1, 0, 0, 0, 1, 0)`, not the zero vector, so
  per-dimension clamping toward a symmetric `±max_delta` box drags it away
  from identity; the Gram-Schmidt re-normalization every consumer applies can
  then amplify the rotation instead of limiting it — the same failure class
  as clamping an absolute quaternion, and pre-existing behavior rather than a
  regression (`eef_delta_pose` + `rot6d` already reached the displacement
  clamp path before #143/#144). `euler_xyz` and `axis_angle` deltas have no
  such problem and remain guardrail-conformant.
- **Agent policy configuration parameters now strictly reject non-strings**
  in `LLMAgentPolicy` constructor, raising a guided `ConfigError` (#169). This
  prevents unquoted CLI values (e.g., `-P model=42` or `-P api_key_env=false`)
  from causing downstream errors or incorrect fallback logic, prompting the
  user to pass quoted strings instead.
- **An explicit invalid `--max-action-delta` now fails fast instead of silently
  running with weaker guardrails** (#154). Non-finite or non-positive values
  were previously caught by `_build_guardrails`'s degrade-per-component path
  (meant for derived limits an embodiment's space can't support) and
  downgraded to a stderr warning, so the run proceeded with clamp-only
  guardrails despite the operator explicitly asking for a tighter limit. Both
  `run` and `eval-set` now reject a malformed explicit value in the shared
  conflict check, before anything resolves or energizes. Derived-limit
  degradation (no explicit flag, an embodiment declaring no bounds) is
  unaffected — it still warns and continues.
- **`--epochs 0` or a negative value now exits with a guided error instead of a
  raw traceback** (#145). Both `inspect-robots run` and `inspect-robots eval-set`
  catch the `ConfigError` raised by `Task`'s epoch validation and surface it
  through the existing `_resolve_or_exit` pattern, matching how invalid
  constructor kwargs are handled for config-file components (#47).
- **`DeltaLimitApprover` no longer rejects displacement pose modes whose
  rotation deltas are safe to clamp per dimension** (#143). The per-dimension
  rotation-repr refusal now fires for absolute pose modes (`eef_abs_pose`,
  where clamping an absolute orientation has wraparound and axis-coupling
  problems) and, separately, for quaternion deltas in displacement pose modes
  (`eef_delta_pose` + `quat_wxyz`/`quat_xyzw`, whose identity is not the zero
  vector, so per-dimension clamping distorts the rotation instead of limiting
  it). Euler and axis-angle deltas have no such problem and clamp fine, so an
  euler-delta embodiment (e.g. BridgeData V2's 7-D xyz+euler deltas) is now
  guardrail-ready: `doctor` reports it conformant, and CLI runs keep delta
  limiting instead of silently degrading to clamp-only.
- **Operator scoring no longer prompts twice for self-confirming embodiments**
  (#53). On interactive ad-hoc runs, definitive `success` or `failure`
  termination verdicts are adopted as the operator judgement, announced on the
  terminal, and identified as embodiment-sourced in the in-memory transcript.
- **Literal percent signs in config values now round-trip unchanged** (#54).
  Config reads no longer treat `%` as interpolation syntax, so values such as
  `policy = 50%off` work with `config set`, `config show`, and normal runs.
- **Component argument mistakes now fail cleanly and stale args are flagged**
  (#47). Changing a configured component warns when its non-empty args section
  still belongs to the old name, and invalid constructor kwargs exit with
  guidance to check the config section or CLI args flag instead of a traceback.
- **`inspect-robots run` now surfaces evaluation failures in its summary**:
  top-level errors, per-scene failure context, and a ready-to-run postmortem
  `inspect` command are printed after unsuccessful runs (#57).
- **Config `[*.args]` sections no longer follow a differently-selected
  component** (#44). `[policy.args]` / `[embodiment.args]` /
  `[sim_embodiment.args]` now apply only when the selected component matches
  the `[defaults]` name they were configured alongside; selecting another
  component (by flag or env var) ignores them with a stderr note instead of
  crashing its constructor with foreign kwargs. Selecting the configured
  default explicitly (e.g. `--embodiment` naming the config default) still
  applies its args.

## [0.6.0] - 2026-07-10

### Added

- **New plugin: `inspect-robots-agent`** — frontier LLMs (Claude, GPT,
  anything behind an OpenAI-compatible API) drive any registered embodiment
  through tool calls, as the first-class policy `agent`
  (`--policy agent -P model=anthropic/claude-fable-5`). Each tool call becomes
  one smooth, approver-checked action chunk (`move_joints` with named partial
  targets for absolute control, `move_by` for displacement control;
  `done`/`give_up` end the trial). One `httpx` client speaks the wire format;
  keys resolve from `$ANTHROPIC_API_KEY` / `$OPENAI_API_KEY` /
  `$OPENROUTER_API_KEY` or a custom `base_url` (plan 0008).
- Safety approvers: `DeltaLimitApprover` (semantics-aware "no wild swings"
  per-step limiting) and `ChainApprover` (sequential composition) join
  `ClampApprover` in `inspect_robots.approver`.
- **CLI guardrails on by default**: every `run`/ad-hoc invocation wires
  `ChainApprover(ClampApprover, DeltaLimitApprover)` from the embodiment's
  action space; `--disable-guardrails` is the explicit, loudly-warned opt-out
  and `--max-action-delta` tunes the per-step limit. The chain degrades per
  component with stderr warnings (never blocking, never silent).
- CLI: `inspect-robots config set KEY VALUE` / `config show` persist and
  display `[defaults]` config keys; guided errors now point at `config set`.
- `ActionSemantics.dim_labels` names action dimensions (validated against the
  owning `Box`); `ControlMode` gains `"joint_delta"` for joint-space
  displacement control.
- Policies may define an optional `bind(embodiment_info)` hook — `eval()`
  calls it after resolution and before the compatibility check, so
  embodiment-adaptive policies (like the LLM agent) can adopt the
  embodiment's spaces.
- Adapter conformance kit (`inspect_robots.conformance`):
  `check_embodiment` / `assert_embodiment_conformant` verify an embodiment's
  declared spaces are guardrail-ready and agent-ready (semantics, finite
  bounds, unique `dim_labels`, aligned `StateSpec` for absolute modes,
  limitable rotation reps). Adapter repos enforce it with one CI test; the
  new `inspect-robots doctor --embodiment NAME` command audits installed
  adapters the same way. The `CubePick` mock now labels its dims (`dx`/`dy`)
  and passes its own kit. See the new adapter authoring guide
  (`docs/guide/adapters.md`) for the non-mechanical half (honest control
  modes, per-step delta bounds, hold-behavior verification).
- Rollout honors a policy-requested stop via the pre-review action's
  `meta["request_stop"]` (ends the trial as a truncation; embodiment
  termination wins; not preserved under ensembling).

### Fixed

- The CLI exits with the guided message (not a traceback) when a component
  factory raises `ConfigError` during resolution.

## [0.5.0] - 2026-07-10

Backfilled: this version was released tag-only; the entries were reconstructed
from the merged PRs.

### Added

- CLI: `--rerun` flag and `rerun` config default open a live Rerun viewer
  streaming cameras, state, and actions for each run (#36).
- CLI: `store_frames` config default and per-run frame directories under
  `<log-dir>/frames`; `--store-frames` became tri-state so `--no-store-frames`
  overrides the config (#30).
- CLI: minimal ANSI styling on interactive terminals; plain output when piped
  or `NO_COLOR` is set (#37). `inspect-robot` is accepted as an alias for the
  common typo (#34).

### Fixed

- The CLI closes the embodiment it resolves, even when `eval()` raises: a
  real robot never stays energized after a crashed run (#30).

## [0.4.0] - 2026-07-09

Plugin releases alongside this version: `inspect-robots-xpolicylab` 0.1.0
(first release) and `inspect-robots-isaacsim` 0.1.1 (ships the env-creation
fix below).

### Added

- **New plugin: `inspect-robots-xpolicylab`** — a `Policy` adapter for
  [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy servers,
  making its zoo of 40+ served VLAs (π0/π0.5, GR00T, OpenVLA-OFT, RDT-1B,
  SmolVLA, ACT, …) evaluable with any Inspect Robots embodiment
  (`--policy xpolicylab -P url=ws://host:19000`). Speaks XPolicyLab's
  msgpack-over-websocket protocol directly — no `xpolicylab` install needed
  on the eval side.
- CLI: `inspect-robots run` gained `--epochs`, `--fail-on-error`, and
  `--store-frames`; the written log's path is printed at the end of a run.
- Tests are now type-checked under strict mypy (`files = ["src/inspect_robots",
  "tests"]`).
- CI: a blocking `test-rerun` job installs the real `rerun-sdk` and runs
  `test_rerun_sink.py` against it — previously `RerunSink` was only exercised
  against a fake `rerun` module, so a real SDK API change would go unnoticed
  (#6). The `plugin-isaacsim` CI job gained a `ruff format --check` step and
  now reports (but does not gate on) its own test coverage.

### Changed

- **Documentation site moved to a custom domain:** <https://inspectrobots.org/>.

### Fixed

- **`EvalLog` and friends are now actually immutable.** `EvalLog`, `EvalSpec`,
  `EvalStats`, `EvalResults`, and `SceneResult` are frozen dataclasses, and
  `SceneResult.epochs`/`operator_judgements` and `EvalLog.samples` are tuples
  instead of lists — previously nothing stopped e.g. `log.samples.clear()`
  despite the "immutable EvalLog" documentation (#4). `read_eval_log` coerces
  older on-disk logs (whose JSON arrays deserialize as lists) back into tuples,
  so the read-back guarantee is unaffected.
- **isaacsim plugin: real env creation was broken.** `_ensure_env` called
  `gym.make(task_id)` without the mandatory Isaac Lab `cfg` object, so every
  live run failed with `missing 1 required positional argument: 'cfg'`; the
  config is now resolved via Isaac Lab's own `parse_env_cfg`. Alongside it:
  observation groups are requested as *named* dicts (`concatenate_terms=False`
  — a flat tensor left `Observation.state` empty; a warning fires when the
  request can't be honored), and headless runs disable every `debug_vis` flag
  (markers exist for a viewport nobody has, and their material machinery can
  hang env creation on hosts with a broken render stack).
- **Eval logs are strict RFC 8259 JSON.** Non-finite floats (e.g. an inf
  `min_distance_to_goal` when no distance was ever recorded) are mapped to
  `null` at the JSON boundary, so `jq` and other conforming parsers accept the
  file; `json.dump(..., allow_nan=False)` stays on as a regression backstop.
  In-memory scores keep the inf sentinel.
- **`ClampApprover` hardening:** a NaN action raises `SafetyAbort` (a NaN has
  no meaningful clamp and must never reach hardware) while `±inf` clamps to the
  finite bound like any out-of-range value; one-sided boxes (`low`-only /
  `high`-only) are honored instead of ignored; an unmodified action is returned
  as the *same* object so the rollout's identity-based `approval_event` stays
  accurate.
- **Never lose the log.** `eval()` always produces and persists an `EvalLog`
  once rollouts have started: scorer/reducer failures degrade the run to an
  error log instead of crashing; `policy.reset`/`embodiment.reset` failures are
  wrapped into the error taxonomy; every error raised from inside a trial
  carries the partial `TrialRecord` on `exc.record` (recorded and delivered to
  sinks — errored trials are never scored); `on_trial_end` fires for halted
  trials too.
- **A crashing approver now halts the eval as `SafetyAbort`** — an approver that
  crashed cannot vouch for safety — and approved-but-modified actions emit an
  `approval_event`.
- **`eval()` owns what it opens:** an embodiment resolved from a registry name
  is closed when the run finishes (even on a halt); caller-constructed
  embodiments stay caller-owned.
- **`fail_on_error` is checked after every trial** (Inspect semantics:
  `True` = first error, `0<x<1` = proportion, `x>1` = count), not just at the
  end of the run.
- `derive_seed`: `seed=None` no longer aliases `seed=0` — unseeded runs draw a
  fresh OS seed and record it in the log.
- `Task`/`Epochs`/`Box`/`ObservationSpace` validate their configuration at
  construction (`max_steps`/`epochs` must be positive, `Box` bounds must be
  elementwise ordered, `state_keys` must agree with `StateSpec`), raising
  `ConfigError`/`ValueError` instead of failing mid-eval. `Task.scorer` also
  accepts registry names.
- Inference events no longer overstate `chunk_len` when `replan_interval`
  exceeds the chunk; the ensembling no-semantics warning fires per instance
  (at construction) instead of once per process.
- Collision-safe frame-file slugs (camera names and trial ids are fully
  sanitized); broken plugin entry points warn loudly instead of being silently
  skipped.
- Rerun sink: per-trial namespacing, new-SDK (`>=0.23`) compatibility, and a
  correct install hint.

## [0.3.0] - 2026-07-01

### Changed

- **Renamed the framework RoboInspect → Inspect Robots.** The import package is
  now `inspect_robots`, the distribution/CLI `inspect-robots`, the error base
  class `InspectRobotsError`, the log field `inspect_robots_version`, and the
  plugin entry-point groups `inspect_robots.*`. The Isaac Sim plugin follows as
  `inspect-robots-isaacsim` (import package `inspect_robots_isaacsim`, entry
  point group `inspect_robots.embodiments`).

## [0.2.0] - 2026-06-30

### Added

- **Isaac Sim / Isaac Lab plugin** as an in-repo uv-workspace package
  (`plugins/`): an `Embodiment` adapter backed by an Isaac Lab physics
  simulation (default profile: 7-DoF Franka Panda under joint-position control
  with a binary gripper), registered via entry point, with Isaac imported
  lazily so the plugin installs anywhere and the core stays NumPy-only.
  First-party plugins live as their own packages with their own pyproject,
  tests, and coverage scope; `uv sync --all-packages --extra dev` installs
  core + plugins editable.

### Changed

- Renamed the package RoboLens → RoboInspect (superseded by the 0.3.0 rename).

## [0.1.0] - 2026-06-27

### Added

- **Widened the public API for plugin authors.** `inspect_robots.__all__` now exports
  the authoring primitives directly — `Task`/`Epochs`, `Scene`/`Target`,
  `Scorer`/`Score` and the builtin scorers, `Policy`/`PolicyBase`/`PolicyInfo`/
  `PolicyConfig`, `Embodiment`/`EmbodimentBase`/`EmbodimentInfo`, the
  `types`/`spaces` dataclasses, `TrialRecord`, and the `@task`/`@policy`/
  `@embodiment`/`@scorer`/`@sink` registry decorators plus `registered`/`resolve`.
  Out-of-tree benchmarks (e.g. KitchenBench) and adapters can now `from inspect_robots
  import Task, Scene, task, ...` against a stable surface.

- **Core framework foundation.** The two-input model for robotics evals:
  `Policy` (VLA) and `Embodiment` (real robot or simulator), with a benchmark
  `Task` defined independently of both.
- **Types & spaces:** `Observation`, `Action`, `ActionChunk` (open-loop chunked
  execution), `StepResult`; `Box`/`ObservationSpace`, `ActionSemantics`, and a
  canonical proprioception `StateSpec` vocabulary.
- **Scenes & scoring:** `Scene`/`Target` datasets; `Scorer`/`Score` with an
  epoch-reducer split (`mean`/`median`/`max`/`min`/`mode`/`pass_at_k`); builtin
  scorers including `success_at_end`, `min_distance_to_goal`, `reached_goal_state`,
  and an operator-verdict scorer; reserved `VLMScorer` interface.
- **Rollout engine:** open-loop chunk execution via a composable `Controller`
  middleware layer (`DefaultController`, `SmoothingController`,
  `EnsemblingController` for ACT/ALOHA temporal ensembling); an `Approver`
  safety gate (`AutoApprover`, `ClampApprover`); an error taxonomy
  (`PolicyError` continue vs `EmbodimentFault`/`SafetyAbort` halt); a typed
  transcript; per-trial seeding; and a `FrameStore` that streams frames to disk.
- **Compatibility checking:** fail-fast action/observation/semantics checks with
  key remapping, control-rate reconciliation, and scene realizability.
- **`eval()` / `eval_set()`:** Inspect-style orchestration returning immutable,
  schema-versioned `EvalLog`s with `fail_on_error` semantics; atomic JSON logs
  with a read-back guarantee; optional frame side-cars.
- **Registry & plugins:** decorators and `importlib.metadata` entry-point
  discovery so out-of-tree backends register without being imported.
- **Logging sinks:** canonical `JsonLogSink`; optional, lazily-imported
  `RerunSink` for [Rerun](https://github.com/rerun-io/rerun) visualization.
- **CLI:** `inspect-robots list`, `inspect-robots run`, and `inspect-robots inspect <log>`.
- **String resolution:** `eval()`/`eval_set()` accept registry names
  (`eval("cubepick-reach", "scripted", "cubepick")`) in addition to objects.
- Dependency-free `CubePick` mock world and scripted/random/noop policies.
- **Documentation site** (MkDocs + Material + mkdocstrings) auto-generated from
  docstrings, deployed to GitHub Pages, with guides, an API reference, and
  `llms.txt` / `llms-full.txt` for LLM consumers. Homepage-style README.
- **100% test coverage**, enforced by `--cov-fail-under=100` in CI (a blocking PR
  check). Genuinely unexecutable lines (Protocol stubs, `__main__` guards,
  defensive branches) are excluded via `tool.coverage.report`.
- **Pre-commit hooks** (`.pre-commit-config.yaml`): ruff (lint + format) and
  strict mypy on commit, the 100% coverage gate on push. Install with
  `uv run pre-commit install`. Documented in `CONTRIBUTING.md`.

[0.3.0]: https://github.com/robocurve/inspect-robots/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/robocurve/inspect-robots/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/robocurve/inspect-robots/releases/tag/v0.1.0
