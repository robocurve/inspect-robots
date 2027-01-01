# inspect-robots-agent

LLM agent policy for [Inspect Robots](https://github.com/robocurve/inspect-robots):
frontier LLMs (Claude, GPT, anything behind an OpenAI-compatible API) drive any
registered embodiment through tool calls, as a first-class `Policy` named
`agent`. The same policy runs ad-hoc instructions and scores on registered
tasks next to fine-tuned VLAs.

## Install

```bash
pip install inspect-robots inspect-robots-agent
```

## Quickstart (no hardware)

```bash
export ANTHROPIC_API_KEY=sk-ant-...

inspect-robots "pick up the cube" --policy agent \
    -P model=anthropic/claude-fable-5 -P effort=low --embodiment cubepick
```

Model strings are OpenRouter-style `provider/model`, resolved from
`-P model=...` or `$INSPECT_ROBOTS_MODEL`. API keys come from the environment:

1. `-P base_url=...` (with `-P api_key_env=NAME`): any supported compatible endpoint
2. A known provider prefix with that provider's key set: the provider's own
   endpoint, with the prefix stripped unless that endpoint requires the full id
3. `OPENROUTER_API_KEY`: OpenRouter, any model string. Ids ending in a known
   OpenRouter variant suffix (`:free`, `:nitro`, `:floor`, `:extended`,
   `:online`, `:thinking`) always route here, since the variant means nothing
   to a provider's own API; other colons (fine-tune ids like `openai/ft:...`)
   still resolve directly.

Providers resolved directly by prefix:

| Prefix | Key | Endpoint |
|---|---|---|
| `anthropic/*` | `ANTHROPIC_API_KEY` | Anthropic (OpenAI-compat, or native with `-P wire=messages`) |
| `openai/*` | `OPENAI_API_KEY` | OpenAI |
| `google/*` | `GEMINI_API_KEY` | Google Gemini (OpenAI-compat) |
| `x-ai/*` or `xai/*` | `XAI_API_KEY` | xAI |
| `groq/*` | `GROQ_API_KEY` | Groq (rest of the id passed through, slashes and all) |
| `mistralai/*` | `MISTRAL_API_KEY` | Mistral |
| `deepseek/*` | `DEEPSEEK_API_KEY` | DeepSeek |
| `atlascloud/*` | `ATLASCLOUD_API_KEY` | [Atlas Cloud](https://www.atlascloud.ai/docs?utm_source=github&utm_medium=link&utm_campaign=inspect-robots) (rest of the id passed through, e.g. `atlascloud/deepseek-ai/deepseek-v4-flash`; keys at [console](https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=inspect-robots)) |
| `thinkingmachines/*` | `TINKER_API_KEY` | Tinker Messages API (full model id passed through) |

### Gemini Robotics ER 2

Google serves two Gemini Robotics ER 2 model ids. Use
`google/gemini-robotics-er-2-preview` on the default `chat` wire. The
latency-oriented `google/gemini-robotics-er-2-streaming-preview` id requires
the stateful Live API wire:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=google/gemini-robotics-er-2-streaming-preview \
    -P wire=gemini-live --embodiment cubepick
```

The Live wire does not accept `effort` and does not use `image_horizon`.
Leave both unset. Google's own Live context-window compression is the
equivalent history mechanism because frames already streamed into a session
cannot be evicted by the client. Live usage counts include the empty resumed
generation and the observation-triggered generation on a normal step, so
input token totals cover two generations per step.

### Gemini Interactions API

Use Google's stateful HTTP API for GA Gemini models that do not support the
Live wire, including `gemini-3.7-flash`:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=google/gemini-3.7-flash -P wire=interactions \
    -P effort=low --embodiment cubepick
```

The Interactions wire sends only each new observation and tool result while
Google retains the conversation history behind an interaction id. Leave
`image_horizon` unset because frames already absorbed by that server-side
history cannot be evicted client-side.

The wire format defaults to Chat Completions for broad OpenAI-compatible
endpoint support:

| `-P wire=` | Endpoint | Use it when |
|---|---|---|
| `chat` (default) | `/chat/completions` | Anything OpenAI-compatible: OpenRouter, vLLM, Ollama, the Anthropic and Gemini compat endpoints |
| `responses` | `/responses` | A direct OpenAI or compatible endpoint requires the Responses API |
| `messages` (`anthropic` alias) | `/messages` | Anthropic, Tinker, or a compatible Messages endpoint |
| `gemini-live` | `BidiGenerateContent` (WSS) | Google's Live API: required for the `-streaming-` robotics model ids |
| `interactions` | `/interactions` | Google's stateful HTTP API: server-side history for GA Gemini models, e.g. `gemini-3.7-flash` |

## How it works

Motion tool calls state where to go, not how long to move. For absolute modes,
the move tool (`move_joints` for joint spaces, `move_to` for Cartesian pose
modes) interpolates named partial targets from the observed state at a fixed
safe speed. Dimensions a call leaves unnamed keep the last target commanded in
the trial (their measured value before the first move), so a gripper squeeze or
a wrist rotation stays commanded without being repeated on every call, and the
measured tracking sag never becomes the next command; `done` and `give_up`
re-send that held target too. The default `max_speed_frac=0.1` allows a tenth
of each dimension's range per second, subject to a 5%-of-range per-step
ceiling that
matches the core's default delta backstop. At that default a near-full-range
move exceeds the 10 s per-call playout cap, so the agent receives a
split-the-move error and issues it as two smaller motions; raise the fraction
(up to `0.5` before the ceiling binds at 10 Hz) for faster arms. The tool
result reports the computed step count and, when the embodiment declares
`control_hz`, the corresponding playout time. `duration_s` is not part of either motion tool.

Every move tool call also requires a `note` with one or two plain sentences
describing the current observation and why the agent chose that motion. The
user reads these notes live and in the saved transcript to follow what the
agent sees and decides.

Camera images are attached to every observation by default
(`-P images=always`), though `inspect-robots setup` suggests `on_demand`. Set
`-P images=on_demand` to send state without image payloads and give the model a
`take_pic` tool instead:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=anthropic/claude-fable-5 -P images=on_demand \
    --embodiment cubepick
```

`take_pic` requires a human-readable `note` and accepts an optional `cameras`
list. Omitting the list requests every camera available in that observation.
A camera can be revealed only once per observation because its view cannot
change until the robot moves. If a runtime camera dropout leaves the
observation with no images, the well-formed call is rejected with `no camera
images are available in this observation` instead of counting as a malformed
tool call. The first such world-state rejection in one policy decision is
free; repeated rejections escalate to the normal three-strike guard.

A standalone `take_pic` shows the current frame and lets the model decide
again before moving. A `take_pic` placed after one motion in the same assistant
turn is queued with `queued: frames arrive with the next observation, after
the motion plays`: the motion chunk is returned immediately, and the requested
frames are attached to the next observation after the action manager has played
the available part of the chunk. Two motions still cannot be chained.

Queued-capture narration reports what the rollout actually observed. It says
whether all requested chunk steps played or only a prefix did, names camera
frames missing on arrival, and, for absolute control modes with matching
proprioception, reports the largest measured offset from the requested target.
The residual is the arrival check: a full step count alone does not prove the
arm reached its target when a guard rewrote actions or a smoothing
action manager blended them.

ActionManager choice affects that report. `DefaultActionManager` buffers
`min(replan_interval, chunk_len)` actions, so a `replan_interval` shorter than
the interpolation always reports partial playout; a chunk shorter than the
interval reports finished. `EnsemblingActionManager` re-queries every control
step, so the observed advance is always one step. `done` and `give_up` still
end the trial: the ensembler carries a chunk's terminal action onto the blended
action it plays. A trial that terminates or reaches
its step limit before the next policy call drops any queued capture.

For displacement modes, `move_by` splits the requested total so every action
fits the box side in that direction. The action box is the embodiment author's
per-step speed statement, so `max_speed_frac` does not apply to displacement
modes. `done` and `give_up` end the trial through the core's policy-stop
channel. Both tools ask for a required `hindsight` argument: what the agent
knows now that it wishes it had known at the start of the episode, as
concrete transferable rig and task facts. The system prompt announces the
question up front so the model tracks learnings during the rollout. The
answer persists twice deliberately (the transcript naturally carries the tool
call as well): as `stop_hindsight` in the stop action's meta, and as
`trial_metadata["hindsight"]` in the JSON log next to `llm_usage`. Missing
hindsight never fails execution (the budget-exhausted forced `give_up`
cannot answer). Harvested hindsight is written to be usable as
`prior_learnings` input on later runs, which closes the relearning loop.

When `control_hz` is `None`, the plugin uses a 10 Hz fallback to compute step
counts and the per-call playout cap, but leaves the emitted chunk rate unset.
The embodiment then plays the chunk at its native rate. In this case the speed
and playout caps are step-count constructs, not wall-clock guarantees, and the
tool result does not report seconds.

Every observation in an absolute mode also prints the setpoint, the target
each dimension is holding from the agent's commands, under the state line,
followed by `readback minus setpoint:` for the dimensions that differ by
0.005 or more (before the first move of a trial it says the next move starts
from the readback). Gravity sag, drift on an idle arm, measurement scatter,
and a gripper squeezing an object all show up there as offsets the agent can
read instead of estimate, and the system prompt tells it so.

After every move, the next observation narrates how much of the motion
played and the readback's largest remaining offset from the requested target
(or `Target reached.`), in every image mode. When the embodiment publishes a
`motion_report` in `observation.extra` (a mapping whose `lines` are
plain-language strings written for the policy, such as the YAM plugin's
per-arm IK diagnosis: whether the target could be posed at all, which joints
sit on a limit, whether the move was still catching up, or how far the arm
sits behind its command), those lines are rendered after the guard line.
Malformed reports are ignored. Together these tell the model *why* a move
fell short instead of leaving it to guess.

When the embodiment publishes operating notes via `EmbodimentInfo.docs`
(joint layout, sign conventions, gripper polarity), the policy appends them
to the system prompt as an `Embodiment notes:` section. The system prompt
also includes an `Embodiment bounds:` section with per-dimension limits and
labels any pinned dimensions (`Pinned dimensions: ... (fixed; do not attempt to move them)`).
When run under `eval()`, the policy receives the trial horizon via `bind_task()` and appends an
`Environment step budget:` section to the system prompt, as well as tracking
remaining environment steps in each observation. The per-step
observation also labels the proprioceptive state vector with the action
dimension names (`left_j0=0.01 ...`) whenever the mapping is unambiguous.

Every action still passes the CLI's default safety guards (bounds clamp plus
per-step delta limit); the plugin contains no safety-critical code path of its
own. An explicit `--max-action-delta` tighter than 5% of range can truncate
absolute interpolants. In displacement modes, a value tighter than the action
box can truncate each `move_by` step. Either setting can make the executed
motion fall short of the tool's requested total.

### Operator feedback

`LLMAgentPolicy` opts into the framework's live operator channel on attended
runs. Feedback typed during a trial is included in the next observation sent
to the model, labeled with the environment step when it was received. The
model treats these lines as trusted guidance from the human supervising the
robot. The framework also saves the feedback in the eval log.

## IR+: the coding agents' own controller as tools (`-P toolset=plus`)

When a coding agent drives robot arms directly (Codex with the arms' Python
driver), it writes itself a small controller before it starts the task. GPT-6.2
Astra did so in almost every one of 159 such trials on Robocurve's YAM rigs, a
little differently each time, and the same few functions recur with settings
that cluster tightly. `toolset=plus` offers their consensus as the agent's
tools, with the same arguments and the same motion, and lets one turn run a
whole routine of them.

| Tool | Arguments | What it does |
|---|---|---|
| `go` | `arm`, `x`, `y`, `z`, `yaw`, `tilt`, `roll` (or `rotation`), `gripper`, `seconds` | IK once for the goal pose, then all the arm's joints eased there together; returns the pose reached |
| `move_joints` | `arm`, `joints`, `gripper`, `seconds` | The same joint move to given angles |
| `grip` | `arm`, `opening` | Ease a gripper to an opening (0 closed .. 1 open) from the arm's last command, at least 0.5 s; returns the reading |
| `park` | `arm` | Back to the joints and gripper the trial started with, at least 2.5 s |
| `state` | `arm` | Joints, grasp-point pose (as `go` takes it), gripper, joint effort |
| `look` | `cameras` | See the cameras now; the frames come with the turn's next observation, labelled with the step they were taken at |
| `wait` | `seconds` | Hold still |
| `sequence` | `steps` | Several of the above in one call (`{"tool": ..., "args": {...}}`, up to 20); one result lists each step's |
| `done`, `give_up` | | End the trial, as in the default toolset |

How the motion works, as the controllers did it:

- **IK once, at the goal:** least squares over the arm's joints on its
  kinematic model, residual = [position error (m), 0.22 x rotation error
  (rad)], within the joint limits, seeded from the measured joints, the
  trial's start pose and the model's own seeds. A solution counts within 6 mm
  and 0.05 rad; otherwise nothing moves and the result says how close the
  best solution came.
- **Joints, eased:** from the measured joints straight to the solution, all
  together, smoothstep (3u² − 2u³) over max(`seconds`, the largest joint
  change / 0.95 rad/s), default 1.3 s, then 0.2 s to settle. The grasp point
  follows whatever path the joints give it, not a straight line.
- **Control rate:** each move is streamed one command per control step, at the
  embodiment's `control_hz`. The controllers streamed at 40 to 55 Hz; run the
  embodiment at 40 Hz to match (`yam_arms -E control_hz=40`), and scale
  `--max-steps` with it to keep the same time budget.
- **Orientation:** degrees. All zero points the tool straight down, turned as
  the arm model's `down` says (for i2rt's YAM model, the controllers'
  `down(π)`), or as the arm faces at the trial's start if the model gives none;
  `yaw` turns it about the vertical, `tilt` leans its tip forward (+x), `roll`
  toward the arm's right (−y): R = Rz(yaw) Ry(−tilt) Rx(−roll) R_down. Or a
  full 3x3 `rotation`.
- **Grippers:** a gripper never changes faster than the action space's
  `max_step` allows.
- **No Cartesian box:** like the controllers, IR+ checks joint limits only,
  not a workspace box; the embodiment's action bounds still clip every
  command.

How a turn runs:

- **Several calls per turn:** the calls run one after another, in order. Each
  move plays out before the next call starts, and its result (the pose reached,
  read back from the measured joints) is written once it has. The model gets
  the next observation, and the next LLM call, only when every call of the
  turn has run.
- **`sequence` is one call holding several steps:** its steps run exactly as
  the same calls made separately would, and their results come back as one
  numbered tool result. Models given several-calls-per-turn kept to one call
  per turn in Isaac Sim (GPT-6.2 Astra, Stack Bowls), even with parallel tool
  calls on: they batch independent calls, not dependent steps. The coding
  agents batched inside one call too, a script running `go`, `grip`, `go` and
  a camera grab. `sequence` offers that shape.
- **A failure skips the rest:** a call or step that fails (an unreachable
  pose, an unknown arm) skips the turn's remaining calls and steps; `done` or
  `give_up` ends the trial after the calls before it. A sequence's steps
  cannot end the trial.
- **Notes are optional:** every tool takes a `note`, none requires one.

Requirements: a joint-position action space whose labels name each arm by
prefix (`left_j0` .. `left_j5`, `left_gripper`), `images=always` (the
default), the `chat`, `responses` or `messages` wire, scipy (the `plus`
extra), and the arms' kinematic model, given as `-P kinematics=module:factory`.
The factory takes the `EmbodimentInfo` and returns one `ArmModel` per arm
prefix: `fk(q) -> (position, rotation)` of the grasp point in that arm's base
frame (+x forward, +y left, +z up, the rotation's third column along the tool),
`joint_low`, `joint_high`, and optionally `ik_seeds(position)` and `down`.
Everything else is the default agent's: the observation after every turn, the
image horizon, the call and step budgets.

On YAM arms, inspect-robots-yam's `i2rt_kinematics` is i2rt's MuJoCo model of
the arm, solved at its `grasp_site`, the model the controllers loaded:

```bash
pip install 'inspect-robots-agent[plus]'
inspect-robots run --embodiment yam_arms -E control_interface=joints -E control_hz=40 \
    --max-steps 3600 --policy agent \
    -P model=openai/gpt-6.2-astra -P wire=responses -P toolset=plus \
    -P kinematics=inspect_robots_yam.ir_plus:i2rt_kinematics \
    --instruction "Stand all three bottles upright."
```

## Motor temperatures, `sleep` and the wall clock

An embodiment may put `extra["motor_temps"]` on its observations, in the
same shape as `motion_report`: a mapping whose `lines` are plain-language
strings for the policy. The agent renders those lines after the motion
report, so a YAM rig with `motor_temp_limit` set shows the model the hottest
motor on each arm against the limit, plus a warning line once a motor is
inside the warning margin (inspect-robots-yam plan 0035). The embodiment's
docs tell the model what to do about it: move that arm back to the start pose
it saw at the first observation, the lowest-load pose, and sleep there.

`sleep(seconds, note)` is that wait (plan 0087). It holds every setpoint
exactly where it is for up to 180 s in one stationary chunk, spending
environment steps and wall-clock time but no LLM call; a gripper squeeze
stays squeezed. The next turn's observation reports the outcome:

```
Slept 30 s holding the setpoint. Hottest motors: left_j1 58 C, right_j2 31 C
before, left_j1 47 C, right_j2 31 C now.
```

The harness adds no parking logic of its own: resting an arm is the model's
own `move_to`, composed with `sleep`.

Every observation also carries `Wall clock: N s since the trial began.` right
after the step budget. The step budget measures robot motion; the wall clock
is real time, so the model can pace its calls and its sleeps.

## Motion pre-check

Python callers can pass `pre_check=` to `LLMAgentPolicy` to inspect one
absolute motion before its chunk is emitted. The callable receives a
read-only float64 array with shape `(steps, dim)`. It contains the exact
already-clipped action waypoints for one move call. The first row is the first
commanded waypoint and the last row is the final target. Return `None` to
allow the motion. Return a nonempty human-readable string to reject it. The
agent receives `pre-check rejected this motion: <reason>` and can choose a
different target on the next turn.

Here is an adapter for the collision checker from
[`inspect-robots-yam`](https://github.com/robocurve/inspect-robots-yam):

```python
import numpy as np
import numpy.typing as npt

from inspect_robots_agent import LLMAgentPolicy
from inspect_robots_yam.collision import CollisionChecker


def make_yam_collision_pre_check(checker: CollisionChecker):
    """Reject the first emitted YAM waypoint whose geometry penetrates."""

    def check_yam_waypoints(
        waypoints: npt.NDArray[np.float64],
    ) -> str | None:
        for index, waypoint in enumerate(waypoints):
            report = checker.check(waypoint)
            if report.collided:
                return f"{report.geom1}:{report.geom2} at waypoint {index}"
        return None

    return check_yam_waypoints


checker = CollisionChecker()
policy = LLMAgentPolicy(pre_check=make_yam_collision_pre_check(checker))
```

This hook is programmatic-only. `-P` CLI flags carry serialized values and
cannot carry callables. Displacement control modes are refused at bind time
when a pre-check is configured because their emitted vectors are per-step
deltas, not absolute configurations.

**Layering:** The pre-check supplies model feedback. The framework guard
chain remains the enforcement backstop. Passing the pre-check does not imply
that a guard will pass the motion. In particular, the YAM collision
guard sweeps interpolated substeps finer than the emitted waypoint spacing
at low control rates. An adapter that needs parity should interpolate and
check between emitted waypoints itself.

**Exceptions:** Exceptions from the callable propagate. The rollout converts
a generic exception into `PolicyError`, so the trial fails and
`fail_on_error` applies. A typed `SafetyAbort` keeps its own meaning and halts
the eval. A crashing or hard-vetoing adapter must fail visibly. Silently
allowing the motion is never acceptable.

**Retry budget:** A rejection is a normal tool error. Three rejected moves in
a row raise a policy error instead of reaching `give_up`. Verify rig
measurements such as `table_height` and base offsets so an over-conservative
checker does not consume the budget.

**Recorded identity:** Eval configuration records only the adapter code
identity as `module.qualname`. Two runs using the same adapter with differently
configured checkers record the same string. When checker configuration must
be distinguishable, encode it in a named factory's qualname, for example
`make_lab_a_table_742mm_pre_check`.

> [!WARNING]
> Guardrails are on by default at the CLI. **Never pass `--disable-guardrails`
> on real hardware** unless you fully trust the policy and the rig.

Configuration knobs (all `-P key=value`): `model`, `base_url`, `api_key_env`,
`wire`, `speed`, `service_tier`, `max_output_tokens`, `max_llm_calls` (default `100`),
`max_retries` (default `3`, counting total attempts), `backoff_s` (default `1.0`),
`timeout_s` (seconds per LLM request; default is the wire's own: 120 for most,
300 for `interactions`),
`temperature`, `effort`, `max_speed_frac`, `transcript_echo`, `images`
(default `always`; use `on_demand` for model-requested frames; `inspect-robots setup` suggests `on_demand`),
`image_horizon`, `depth` (default `render`; use `off` to omit depth
renders), `prior_learnings`, and `eval_notes`.
`speed` and `max_output_tokens` apply to `-P wire=messages` only, and passing
either on another wire is an error. `speed=fast` is meaningful only for Claude
on Anthropic's API; Tinker accepts and silently ignores it.

Transient LLM failures use exponential backoff: `backoff_s * 2**attempt`.
HTTP wires use a valid `Retry-After` header from the provider when one is
present, including both seconds and HTTP-date values. Invalid headers fall
back to exponential backoff. The Live wire has no HTTP response header, so it
always uses the configured exponential delay. For example:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=google/gemini-3.7-flash -P max_retries=8 -P backoff_s=2.0 \
    --embodiment cubepick
```

The effective retry settings are recorded in `EvalSpec.policy_config` so a
run can be reproduced from its log.

`service_tier` applies to `-P wire=responses` only. Accepted values are
`auto`, `default`, `flex`, `priority`, `fast`, and `ultrafast`. Leave it unset (or pass
`-P service_tier=none`) to omit the request field and retain the project's
default. `default` explicitly requests standard processing. For OpenAI Fast
mode, add these options to the existing task/embodiment command:

```bash
-P model=openai/gpt-6-astra -P wire=responses -P effort=medium -P service_tier=fast
```

OpenAI also accepts `priority` for Fast mode. This setting is independent of
reasoning effort and robot speed. Model and project eligibility still apply,
and Fast mode has a per-token premium; see the
[OpenAI Fast mode guide](https://developers.openai.com/api/docs/guides/fast-mode).

For GPT-6 Astra Ultrafast, set `OPENAI_API_KEY` and use
`-P service_tier=ultrafast`. To test with the mock embodiment and no hardware:

```bash
inspect-robots "pick up the cube" --policy agent --embodiment cubepick \
    -P model=openai/gpt-6-astra -P wire=responses -P effort=low \
    -P service_tier=ultrafast
```

Ultrafast uses your API project's access and billing. See the
[OpenAI Ultrafast mode guide](https://developers.openai.com/api/docs/guides/ultrafast-mode)
for current availability, regional restrictions, and pricing.

The requested tier is saved in `policy_config.service_tier`. Wire capture
preserves the request and provider response, including the actual returned
`service_tier`, which can differ from the requested tier.

| Image option | Default | Behavior |
|---|---|---|
| `-P images=` | `always` | Attach every observation's frames; use `on_demand` for model-requested frames |
| `-P image_horizon=` | `2` on the stateless HTTP wires; unset on `gemini-live` and `interactions` | Keep frames from the newest two image-bearing messages in each outgoing request; unset on `gemini-live` and `interactions` |

On the stateless HTTP wires, set `-P image_horizon=none` to send the full image
history. `image_horizon` is unset and rejects an explicit value on
`gemini-live` and `interactions`.
Do not use a bare `-P image_horizon=`: the CLI parses it as an empty string,
which the policy rejects. Full history grows request bodies by about 420 KB
per observation with three cameras and can reach a 413 response around 85
observations. The HTTP default replaces older outgoing camera parts with
deterministic text stubs; the saved conversation, transcript, and separately
stored frames remain complete and unchanged.

Set `-P prior_learnings=path/to/learnings.md` to append a nonempty UTF-8 notes
file to the system prompt after any embodiment notes. The file is read once
when the policy is constructed, and its resolved path and content hash are
recorded in the eval configuration. The `hindsight` answers that `done` and
`give_up` collect into `trial_metadata` are the natural source material for
this file: harvest them across runs, distill, and feed them back here.

Set `-P eval_notes="..."` to append a short benchmark-level brief to the
system prompt as an `Evaluation notes:` section. It lands after the budget
lines and before any prior learnings, and the stripped text is recorded in the
eval configuration. The generic prompt tells the agent to call `give_up` when
the goal cannot be achieved, which is the wrong advice under a rubric that
awards partial credit: it ends trials early that would still have scored.
Pass the scoring regime here instead of editing task instructions, so run
identities stay intact and benchmarks that want early stops (safety refusals)
are unaffected. Keep it to a few sentences (the limit is 8 KiB); for example:

```bash
inspect-robots run --policy agent -P model=anthropic/claude-opus-5-5 \
    -P eval_notes="Scoring: partial credit is awarded for each milestone \
reached, so progress counts even if you cannot finish. give_up only ends the \
trial early and never improves the score; use your whole call and step budget \
before stopping." \
    --instruction "stack the bowls on the table"
```

Set `-P transcript_echo=true` to print live `[agent]` conversation lines to
stderr, including goals, observation summaries, assistant output, tool calls,
and tool results.
Move notes appear inside the echoed tool-call arguments.
The speed fraction defaults to `0.1` and applies only to absolute modes.

`LLMAgentPolicy.transcript()` returns the current conversation as a deep copy with streamed camera frames replaced by omission markers, ready for core eval-log persistence.
Camera labels such as `camera 'top_cam' (step 480):` provide the join key from a transcript observation to its stored frame.
Live Rerun transcript streaming happens automatically when a Rerun sink is attached.

Wire capture is on by default (`-P wire_capture=false` to disable): every
request attempt each wire client sends (tool schemas, evicted view, depth
composites, and cache breakpoints) and every response land in
`wire/<run_id>/<trial_id>/calls.jsonl` under the log directory, with image
payloads deduplicated as `$blob:<sha256>` references into
`wire/<run_id>/blobs/`. The format contract lives in the
`inspect_robots_agent._capture` module docstring; browse captures with
`inspect-robots view` (Wire section) or `inspect-robots inspect --wire`.
Requires a core with the `on_trial_start` policy hook; on older cores the
policy prints one notice and captures nothing.
At trial end, `record.metadata["llm_usage"]` records `llm_calls` and the summed
integer token counters returned by the wire. The Messages wire
includes input, output, cache-creation, and cache-read tokens; other wires
currently record `llm_calls` only. Trials with no LLM calls omit the key.

Like `temperature`, reasoning effort is omitted when `-P effort=` is unset, so
the provider's own default applies. Explicit named levels (`minimal`, `low`,
`medium`, `high`, `xhigh`, and `max`) pass through unchanged. A bare
`-P effort=none` now requests the true minimum on the stateless HTTP wires:

| Wire | Request field |
| --- | --- |
| `chat` | `reasoning_effort: "none"` |
| `responses` | `reasoning: {"effort": "none"}` |
| `messages` | `thinking: {"type": "disabled"}` (no `output_config`) |

On `wire=interactions`, `minimal`, `low`, `medium`, and `high` map to
`generation_config.thinking_level`. Other named levels, `none`, and fractional
effort are rejected because the accepted thinking levels are model-specific.

The older quoted spelling, `-P effort="'none'"`, remains valid but is no longer
needed. In Python, both `effort=None` and `effort="none"` request the `none`
level; omit the argument to inherit the provider default. Gemini Live has no
effort field and rejects any explicit effort, so leave it unset on that wire.
To pin the behavior from before version 0.23, add `-P effort=low`.

Effort also takes a number in `[0.0, 1.0)` for servers that read it as a
fraction instead of a named level (`-P effort=0.7`). The number is sent
unquantized, so an effort sweep keeps whatever resolution the server offers.
Named levels stay the portable choice: every wire and provider accepts some of
them, while fractional effort is accepted today only by Tinker's
OpenAI-compatible endpoint (see below). A server that takes levels only rejects
a fraction with a guided 4xx naming the wire that does accept one.

## Depth rendering

For each camera, the policy looks for metric depth in
`observation.extra[f"{cam}_depth"]`. When present, it renders the depth as a
grayscale image immediately after that camera's RGB image: near is bright,
far is dim, and invalid pixels are black. Depth follows RGB in both
`images=always` observations and `take_pic` reveals under
`images=on_demand`.

Each render is preceded by a metric label:

```text
depth 'left_cam' (step 3): bright 0.09 m -> dim 1.41 m (2nd-98th pctl), 87% valid, center 0.31 m:
```

The bright and dim distances anchor the grayscale window at the 2nd and 98th
percentiles of valid depth. The valid percentage is an integer, and the
center depth appears only when the center pixel is valid. As with RGB camera
labels, the `(step N)` suffix is present only when the observation carries an
integer environment step; otherwise the label starts
`depth 'left_cam': bright ...`.

Depth rendering defaults to `-P depth=render`. Set `-P depth=off` to restore
RGB-only observation payloads. Each rendered depth camera adds another image
to an observation or reveal, so this kill-switch is useful when input payload
cost matters.

A camera with no `{cam}_depth` key is unchanged. If a depth thunk fails, its
value is non-numeric or not two-dimensional, or fewer than 1% of its pixels
are valid, the policy emits a descriptive text line and no depth image.

Saved transcripts retain the metric depth label but replace the depth image
with the standard `[image omitted: streamed camera frame]` placeholder. The
HTML viewer shows that placeholder text verbatim below the depth label because
the frame store has no saved frame for rendered depth. This is a known
cosmetic artifact; the metric label remains available in the report.

## Inkling on Tinker

Tinker serves Inkling and Inkling-Small directly through the Messages API.
Set its key and select the model; the provider prefix infers the wire and keeps
the full model id required by the endpoint:

```bash
export TINKER_API_KEY=tk-...

inspect-robots "pick up the cube" --policy agent \
    -P model=thinkingmachines/Inkling -P effort=low \
    --embodiment cubepick
```

With effort unset, Inkling inherits Tinker's own default, documented as high in
the thinking-effort cookbook. That can increase control latency because the arm
stands still while the model thinks; pass `-P effort=low` for latency-sensitive
runs or to pin the plugin's pre-0.23 behavior. The endpoint accepts `low`,
`medium`, `high`, `xhigh`, and `max`; `minimal` is unsupported. `effort=none`
is sent as disabled thinking, which Tinker's endpoint has not been observed to
accept — expect a wire rejection until confirmed otherwise.

Fractional effort is a Tinker feature, but only on its OpenAI-compatible
endpoint, which reads `reasoning_effort` as a number from `0.0` to `0.99`
(`0.995` and above are a 422). The Messages endpoint that serves Inkling here
takes named levels only, so `-P effort=0.7` needs
`-P wire=chat -P base_url=` pointed at `.../tinker-prod/oai/api/v1`. That
endpoint silently ignores `tools`, so it cannot currently drive a robot episode:
the policy sees no tool call and fails after three turns. Treat fractional
effort on Tinker as usable for prompt-level experiments, and named levels as the
setting for real rollouts until the Messages endpoint accepts a number.

Tinker currently reports `input_tokens: 0` because input usage appears in its
cache-creation and cache-read counters. EvalLog input-token statistics and the
live `in=0` transcript line therefore undercount input even though requests are
processed normally. Tinker is a beta service. `-P speed=fast` is a
Claude-on-Anthropic-API option and Tinker silently ignores it, returning HTTP
200 at normal speed. Extended-context model ids ending in `:peft:262144` have
not been tested with this plugin.

## Fast mode on Claude

`-P wire=messages` drives Claude through the native Messages API instead of
the OpenAI-compat endpoint. That is the only way to reach fast mode, which
serves the same model at up to 2.5x higher output tokens per second:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=anthropic/claude-opus-5 -P wire=messages -P speed=fast \
    --embodiment cubepick
```

Direct-provider model-id handling follows the provider table: Anthropic takes
the bare Claude id, while Tinker keeps `thinkingmachines/`. A Messages run is
refused up front when its model resolves to an endpoint that does not serve
`/v1/messages`, with a fix for a missing prefix, provider key, or an OpenRouter
`:variant` suffix. Pass `-P base_url=...` to point at a compatible Messages
gateway yourself.

> [!NOTE]
> With `-P base_url=...` and no `-P api_key_env=`, the Messages wire sends
> `$ANTHROPIC_API_KEY` to that host. The other wires default to
> `$OPENROUTER_API_KEY` instead. Name the variable explicitly
> (`-P api_key_env=MYGW_KEY`) when the gateway takes its own credential, and
> point it at an unset variable to send no key at all.

Fast mode costs roughly double the standard price on both input and output
(see [Anthropic's pricing](https://www.anthropic.com/pricing)), and it draws on
a rate limit separate from standard capacity, so a fast-mode run can hit a 429
while standard quota sits idle. It is available on Claude Opus 5 and Opus 4.8,
on the Claude API only: not Bedrock, Vertex, Foundry, or Claude Platform on
AWS. A rejection that names fast mode is turned into an error naming the fix.

With effort unset or set to a named level, this wire requests adaptive
thinking. Pre-4.6 models such as Sonnet 4.5 and Haiku 4.5 do not support
adaptive thinking; pass `-P effort=none` to disable thinking and use them on
`wire=messages`, or use `-P wire=chat`.

The Messages API requires an output cap, so `-P max_output_tokens=` defaults to
`16000` here. Thinking bills against that same cap, and a response truncated at
the limit is an error naming the knob rather than a silently missing tool call.
On Anthropic's endpoint, keep `-P effort=` at `high` or below: `xhigh` and
`max` want a cap of 64000 or more, which needs streaming this client does not
implement yet. Tinker accepts `xhigh` and `max` with the plugin's non-streaming
request shape.
The read timeout scales with the cap and tops out at 600 s per attempt, so a
large cap plus retries can sit for several minutes before failing.

Prompt caching is automatic on this wire. Requests use up to three ephemeral
breakpoints: the system prompt, the newest elided-image anchor when one exists,
and the final message. Check
`record.metadata["llm_usage"]["cache_read_input_tokens"]` to verify cache hits;
it should become positive after the first ordinary call.
Anthropic searches only 20 blocks behind a breakpoint, so a cycle with heavy
retry or on-demand rejection churn can cause one silent full-prefix rewrite
and a temporary zero cache-read count. A final nudge also changes wire shape
once it is superseded. Both are cost blips rather than errors, and the anchor
normally restores the hit on the next cycle.

## Prompt caching on the Responses wire

For GPT-5.6 and GPT-6 model families, `wire=responses` uses explicit-only
caching (`prompt_cache_options.mode=explicit`, `ttl=30m`). The harness marks
initial system/developer instructions, the newest elided-image message,
and the current tail with `prompt_cache_breakpoint`. Image-ending content uses
an empty `input_text` block after the final image as the marker location;
tool-result tails are marked on the final result. The empty block stays in
translated history even when unmarked, preserving earlier reusable prefixes.
Original text, images, and their ordering remain unchanged.
Unsupported tail items are left unmarked, preserving raw assistant and
reasoning replay. Other model IDs retain the existing request format.

Responses also marks the longest unchanged historical prefix selected on a
successful request. This supplies an explicit lookup endpoint where the
Messages wire relies on Anthropic's backward lookup. Coincident endpoints
are deduplicated; each request has at most four markers. Fingerprints cover
the full translated prefix and request settings. Failed or incomplete calls
do not add candidates, and trial reset clears local tracking. A candidate
means the prefix was submitted, not that the provider cached it.

Messages behavior and the image horizon are unchanged. This matches intended
reuse, not provider hit rates: retention, cache availability, and minimum
lengths differ. Responses does not emulate Anthropic's 20-block lookback using
OpenAI blocks. Image removal invalidates the changed prefix and every later
endpoint; an earlier unchanged prefix can still be reused.

Check `usage.input_tokens_details.cached_tokens` and `cache_write_tokens`
in captured Responses payloads to measure reuse. See OpenAI's
[prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
for the boundary and retention semantics.

OpenRouter strips `prompt_cache_breakpoint` from `input_image` blocks. The
empty text anchor preserves the boundary after the complete image without
adding prompt text. Live Astra validation through that route on 2026-09-23
confirmed that this representation writes and reuses the image-ending prefix.

## Reasoning effort on OpenAI models

Recent OpenAI reasoning models can reject function tools on the Chat
Completions wire with an error like this:

```text
Function tools with reasoning_effort are not supported. To use function
tools, use /v1/responses or set reasoning_effort to 'none'.
```

This is a Chat Completions API restriction, not an inspect-robots bug. Use a
direct OpenAI endpoint and select the Responses wire to keep reasoning enabled:

```bash
inspect-robots "pick up the cube" --policy agent \
    -P model=openai/gpt-5.6-sol -P wire=responses -P effort=medium \
    --embodiment cubepick
```

To stay on Chat Completions and disable reasoning instead, pass
`-P effort=none`. It sends the literal `reasoning_effort: "none"`; no nested
quoting is required.
