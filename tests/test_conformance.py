"""Adapter conformance checks: declared spaces must be guardrail- and agent-ready."""

from __future__ import annotations

import errno
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from inspect_robots.conformance import (
    DeviceSlot,
    NumberSlot,
    OptionSlot,
    assert_embodiment_conformant,
    assert_plugin_conformant,
    check_device_slots,
    check_embodiment,
    check_plugin,
    device_slots,
    missing_runtime_requirements,
    number_slots,
    option_slots,
)
from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.mock import CubePickEmbodiment
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    ObservationSpace,
    StateField,
    StateSpec,
    reference_state_fields,
)


def _info(
    *,
    space: Box,
    obs: ObservationSpace | None = None,
    control_hz: float | None = 10.0,
) -> EmbodimentInfo:
    return EmbodimentInfo(
        name="fixture",
        action_space=space,
        observation_space=obs or ObservationSpace(),
        control_hz=control_hz,
    )


def _good_absolute() -> EmbodimentInfo:
    return _info(
        space=Box(
            shape=(2,),
            low=np.array([-1.0, 0.0]),
            high=np.array([1.0, 1.0]),
            semantics=ActionSemantics("joint_pos", dim_labels=("j0", "gripper")),
        ),
        obs=ObservationSpace(state=StateSpec(fields=(StateField(key="joint_pos", shape=(2,)),))),
    )


def _codes(info: EmbodimentInfo) -> dict[str, str]:
    return {i.code: i.severity for i in check_embodiment(info).issues}


def test_device_slots_absent_attribute_is_empty() -> None:
    class _Factory:
        pass

    assert device_slots(_Factory) == ()
    assert device_slots(None) == ()


def test_device_slots_valid_tuple_round_trips_in_order() -> None:
    slots = (
        DeviceSlot("left_channel", "can", "left arm CAN channel", "arms"),
        DeviceSlot("camera", "v4l2", "camera"),
        DeviceSlot("tty", "serial", "action_manager serial port"),
    )

    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = slots

    assert device_slots(_Factory) == slots


def test_device_slots_accepts_lists_and_ignores_offending_entries() -> None:
    valid = DeviceSlot("camera", "v4l2", "camera")

    class _Factory:
        DEVICE_SLOTS: ClassVar[list[object]] = [
            "not a slot",
            valid,
            DeviceSlot("mystery", "unknown", "mystery"),
        ]

    assert device_slots(_Factory) == (valid,)


@pytest.mark.parametrize("garbage", [7, None])
def test_device_slots_whole_value_garbage_is_empty(garbage: object) -> None:
    class _Factory:
        DEVICE_SLOTS: ClassVar[object] = garbage

    assert device_slots(_Factory) == ()


def test_device_slots_attribute_or_iteration_failure_is_empty() -> None:
    class _BrokenAttribute:
        @property
        def DEVICE_SLOTS(self) -> object:
            raise RuntimeError("broken descriptor")

    class _BrokenIteration:
        def __iter__(self) -> object:
            raise RuntimeError("broken iterator")

    class _Factory:
        DEVICE_SLOTS: ClassVar[object] = _BrokenIteration()

    assert device_slots(_BrokenAttribute()) == ()
    assert device_slots(_Factory) == ()


def test_option_slots_absent_attribute_is_empty() -> None:
    class _Factory:
        pass

    assert option_slots(_Factory) == ()
    assert option_slots(None) == ()


def test_option_slots_valid_tuple_round_trips_in_order() -> None:
    slots = (
        OptionSlot(
            arg="auto_start",
            label="Skip the operator start prompts (auto_start)",
        ),
        OptionSlot(arg="verbose", label="Verbose", default=True),
    )

    class _Factory:
        OPTION_SLOTS: ClassVar[tuple[OptionSlot, ...]] = slots

    assert option_slots(_Factory) == slots


def test_option_slots_default_is_false() -> None:
    assert OptionSlot(arg="a", label="A").default is False


def test_option_slots_accepts_lists_and_ignores_offending_entries() -> None:
    valid = OptionSlot(arg="auto_start", label="Auto start")
    bad_default_str = OptionSlot(arg="str_def", label="Bad", default="true")  # type: ignore[arg-type]
    bad_default_num = OptionSlot(arg="num_def", label="Bad", default=1)  # type: ignore[arg-type]
    bad_default_none = OptionSlot(arg="none_def", label="Bad", default=None)  # type: ignore[arg-type]

    class _Factory:
        OPTION_SLOTS: ClassVar[list[object]] = [
            "not a slot",
            valid,
            bad_default_str,
            bad_default_num,
            bad_default_none,
            None,
        ]

    assert option_slots(_Factory) == (valid,)


@pytest.mark.parametrize("garbage", [7, None])
def test_option_slots_whole_value_garbage_is_empty(garbage: object) -> None:
    class _Factory:
        OPTION_SLOTS: ClassVar[object] = garbage

    assert option_slots(_Factory) == ()


def test_option_slots_attribute_or_iteration_failure_is_empty() -> None:
    class _BrokenAttribute:
        @property
        def OPTION_SLOTS(self) -> object:
            raise RuntimeError("broken descriptor")

    class _BrokenIteration:
        def __iter__(self) -> object:
            raise RuntimeError("broken iterator")

    class _Factory:
        OPTION_SLOTS: ClassVar[object] = _BrokenIteration()

    assert option_slots(_BrokenAttribute()) == ()
    assert option_slots(_Factory) == ()


def test_number_slots_absent_attribute_is_empty() -> None:
    class _Factory:
        pass

    assert number_slots(_Factory) == ()
    assert number_slots(None) == ()


def test_number_slots_valid_tuple_round_trips_in_order() -> None:
    slots = (
        NumberSlot("temperature", "Motor temperature (C)", 70, 1, 100, True),
        NumberSlot("gain", "Gain", 0.5),
    )

    class _Factory:
        NUMBER_SLOTS: ClassVar[tuple[NumberSlot, ...]] = slots

    assert number_slots(_Factory) == slots


def test_number_slot_field_defaults() -> None:
    slot = NumberSlot(arg="gain", label="Gain")

    assert slot.default is None
    assert slot.minimum is None
    assert slot.maximum is None
    assert slot.allow_none is False


def test_number_slots_accepts_lists_and_ignores_offending_entries() -> None:
    valid = NumberSlot(arg="gain", label="Gain", default=1)

    class _Factory:
        NUMBER_SLOTS: ClassVar[list[object]] = [
            "not a slot",
            valid,
            None,
        ]

    assert number_slots(_Factory) == (valid,)


@pytest.mark.parametrize("garbage", [7, None])
def test_number_slots_whole_value_garbage_is_empty(garbage: object) -> None:
    class _Factory:
        NUMBER_SLOTS: ClassVar[object] = garbage

    assert number_slots(_Factory) == ()


def test_number_slots_attribute_or_iteration_failure_is_empty() -> None:
    class _BrokenAttribute:
        @property
        def NUMBER_SLOTS(self) -> object:
            raise RuntimeError("broken descriptor")

    class _BrokenIteration:
        def __iter__(self) -> object:
            raise RuntimeError("broken iterator")

    class _Factory:
        NUMBER_SLOTS: ClassVar[object] = _BrokenIteration()

    assert number_slots(_BrokenAttribute()) == ()
    assert number_slots(_Factory) == ()


@pytest.mark.parametrize(
    "invalid",
    [
        NumberSlot("bad", "Bad", default=True),
        NumberSlot("bad", "Bad", default=1, minimum=True),
        NumberSlot("bad", "Bad", default=1, maximum=False),
        NumberSlot("bad", "Bad", default=float("nan")),
        NumberSlot("bad", "Bad", default=float("inf")),
        NumberSlot("bad", "Bad", default=1, minimum=float("nan")),
        NumberSlot("bad", "Bad", default=1, maximum=float("inf")),
        NumberSlot("bad", "Bad", default=1, minimum=2, maximum=1),
        NumberSlot("bad", "Bad", default=0, minimum=1),
        NumberSlot("bad", "Bad", default=2, maximum=1),
        NumberSlot("bad", "Bad"),
    ],
)
def test_number_slots_ignore_invalid_declarations_and_keep_valid_siblings(
    invalid: NumberSlot,
) -> None:
    first = NumberSlot("first", "First", default=1)
    last = NumberSlot("last", "Last", allow_none=True)

    class _Factory:
        NUMBER_SLOTS: ClassVar[tuple[NumberSlot, ...]] = (first, invalid, last)

    assert number_slots(_Factory) == (first, last)


def test_runtime_requirements_absent_attribute_is_empty() -> None:
    class _Factory:
        pass

    assert missing_runtime_requirements(_Factory) == {}
    assert missing_runtime_requirements(None) == {}


def test_runtime_requirements_all_present_is_empty() -> None:
    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {"os": "install operating system"}

    assert missing_runtime_requirements(_Factory) == {}


def test_runtime_requirements_return_missing_entries_in_declaration_order() -> None:
    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {
            "definitely_missing_xyz_one": "install one",
            "os": "already present",
            "definitely_missing_xyz_two": "install two",
        }

    assert list(missing_runtime_requirements(_Factory).items()) == [
        ("definitely_missing_xyz_one", "install one"),
        ("definitely_missing_xyz_two", "install two"),
    ]


def test_runtime_requirement_with_missing_parent_is_missing() -> None:
    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {
            "definitely_missing_xyz.sub": "install parent"
        }

    assert missing_runtime_requirements(_Factory) == {
        "definitely_missing_xyz.sub": "install parent"
    }


def test_runtime_requirement_probe_exception_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_oserror(_name: str, _package: str | None = None) -> None:
        raise OSError("broken parent package")

    monkeypatch.setattr("inspect_robots.conformance.importlib.util.find_spec", raise_oserror)

    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[dict[str, str]] = {"broken": "repair it"}

    assert missing_runtime_requirements(_Factory) == {"broken": "repair it"}


def test_non_mapping_runtime_requirements_are_ignored() -> None:
    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[list[str]] = ["definitely_missing_xyz"]

    assert missing_runtime_requirements(_Factory) == {}


def test_non_string_runtime_requirement_entries_are_ignored() -> None:
    class _Factory:
        RUNTIME_REQUIREMENTS: ClassVar[dict[object, object]] = {
            7: "ignored key",
            "os": 9,
            "definitely_missing_xyz": "install valid",
        }

    assert missing_runtime_requirements(_Factory) == {"definitely_missing_xyz": "install valid"}


def test_device_slots_no_declaration_has_no_findings(tmp_path: Path) -> None:
    class _Factory:
        pass

    assert check_device_slots(_Factory, {"cam": "x"}, sysfs_net=tmp_path) == []
    assert check_device_slots(None, {"cam": "x"}, sysfs_net=tmp_path) == []


def test_device_slots_report_missing_path_and_can_in_declaration_order(tmp_path: Path) -> None:
    sysfs_net = tmp_path / "net"
    sysfs_net.mkdir()

    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="left_bus", kind="can", label="left arm CAN"),
            DeviceSlot(arg="wrist_cam", kind="v4l2", label="wrist camera"),
        )

    issues = check_device_slots(
        _Factory,
        {"left_bus": "can_absent", "wrist_cam": str(tmp_path / "missing-cam")},
        sysfs_net=sysfs_net,
    )
    assert [i.code for i in issues] == ["device", "device"]
    assert all(i.severity == "error" for i in issues)
    assert "left arm CAN" in issues[0].message and "can_absent" in issues[0].message
    assert "present: none" in issues[0].message
    assert "wrist camera" in issues[1].message and "missing-cam" in issues[1].message


def test_device_slots_present_can_and_existing_path_pass(tmp_path: Path) -> None:
    sysfs_net = tmp_path / "net"
    (sysfs_net / "can0").mkdir(parents=True)
    (sysfs_net / "can0" / "type").write_text("280", encoding="utf-8")
    port = tmp_path / "ttyUSB0"
    port.write_text("", encoding="utf-8")

    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="bus", kind="can", label="arm CAN"),
            DeviceSlot(arg="serial", kind="serial", label="gripper serial"),
        )

    issues = check_device_slots(_Factory, {"bus": "can0", "serial": str(port)}, sysfs_net=sysfs_net)
    assert issues == []


def test_device_slots_present_can_interfaces_listed_on_miss(tmp_path: Path) -> None:
    sysfs_net = tmp_path / "net"
    (sysfs_net / "can0").mkdir(parents=True)
    (sysfs_net / "can0" / "type").write_text("280", encoding="utf-8")

    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="bus", kind="can", label="arm CAN"),
        )

    issues = check_device_slots(_Factory, {"bus": "can_left"}, sysfs_net=sysfs_net)
    assert len(issues) == 1
    assert "present: can0" in issues[0].message


def test_device_slots_unconfigured_and_disabled_values_are_skipped(tmp_path: Path) -> None:
    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="cam", kind="v4l2", label="camera"),
            DeviceSlot(arg="right_bus", kind="can", label="right arm CAN"),
        )

    issues = check_device_slots(_Factory, {"right_bus": None}, sysfs_net=tmp_path)
    assert issues == []


def test_device_slots_report_unreadable_path_and_keep_checking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = tmp_path / "locked" / "cam0"
    real_exists = Path.exists

    def failing_exists(self: Path, *args: Any, **kwargs: Any) -> bool:
        if self == locked:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", failing_exists)

    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="wrist_cam", kind="v4l2", label="wrist camera"),
            DeviceSlot(arg="gripper", kind="serial", label="gripper serial"),
        )

    issues = check_device_slots(
        _Factory,
        {"wrist_cam": str(locked), "gripper": str(tmp_path / "no-serial")},
        sysfs_net=tmp_path,
    )
    assert [i.code for i in issues] == ["device", "device"]
    assert "wrist camera" in issues[0].message
    assert "could not be checked: Permission denied" in issues[0].message
    assert "gripper serial" in issues[1].message and "does not exist" in issues[1].message


def test_good_absolute_and_displacement_pass() -> None:
    report = check_embodiment(_good_absolute())
    assert report.ok and not report.issues

    displacement = _info(
        space=Box(
            shape=(2,),
            low=np.array([-0.1, -0.1]),
            high=np.array([0.1, 0.1]),
            semantics=ActionSemantics("eef_delta_pos", dim_labels=("dx", "dy")),
        )
    )
    assert check_embodiment(displacement).ok


def test_cubepick_is_conformant() -> None:
    # Dogfood: our own mock world must pass the kit it ships next to.
    assert_embodiment_conformant(CubePickEmbodiment().info)


def test_missing_semantics_is_an_error() -> None:
    info = _info(space=Box(shape=(2,), low=np.zeros(2), high=np.ones(2)))
    assert _codes(info)["semantics"] == "error"


def test_missing_or_nonfinite_bounds_is_an_error() -> None:
    unbounded = _info(space=Box(shape=(2,), semantics=ActionSemantics("joint_pos")))
    assert _codes(unbounded)["bounds"] == "error"
    half = _info(space=Box(shape=(2,), low=np.zeros(2), semantics=ActionSemantics("joint_pos")))
    assert _codes(half)["bounds"] == "error"
    inf = _info(
        space=Box(
            shape=(2,),
            low=np.zeros(2),
            high=np.array([1.0, np.inf]),
            semantics=ActionSemantics("joint_pos"),
        )
    )
    assert _codes(inf)["bounds"] == "error"


def test_missing_or_duplicate_labels_is_an_error() -> None:
    unlabeled = _info(
        space=Box(
            shape=(2,),
            low=np.zeros(2),
            high=np.ones(2),
            semantics=ActionSemantics("eef_delta_pos"),
        )
    )
    assert _codes(unlabeled)["dim_labels"] == "error"
    duplicated = _info(
        space=Box(
            shape=(2,),
            low=np.zeros(2),
            high=np.ones(2),
            semantics=ActionSemantics("eef_delta_pos", dim_labels=("a", "a")),
        )
    )
    assert _codes(duplicated)["dim_labels"] == "error"


def test_absolute_mode_needs_exactly_one_aligned_state_field() -> None:
    space = Box(
        shape=(2,),
        low=np.zeros(2),
        high=np.ones(2),
        semantics=ActionSemantics("joint_pos", dim_labels=("a", "b")),
    )
    no_spec = _info(space=space)
    assert _codes(no_spec)["state_alignment"] == "error"
    two = _info(
        space=space,
        obs=ObservationSpace(
            state=StateSpec(
                fields=(StateField(key="x", shape=(2,)), StateField(key="y", shape=(2,)))
            )
        ),
    )
    assert _codes(two)["state_alignment"] == "error"
    # Displacement modes have no alignment requirement.
    delta = _info(
        space=Box(
            shape=(2,),
            low=np.zeros(2),
            high=np.ones(2),
            semantics=ActionSemantics("joint_delta", dim_labels=("a", "b")),
        )
    )
    assert "state_alignment" not in _codes(delta)


def test_unlimitable_rotation_repr_is_an_error() -> None:
    # Absolute pose modes still reject unclampable rotation reps.
    info = _info(
        space=Box(
            shape=(7,),
            low=np.full(7, -1.0),
            high=np.full(7, 1.0),
            semantics=ActionSemantics(
                "eef_abs_pose",
                rotation_repr="quat_wxyz",
                dim_labels=tuple("abcdefg"),
            ),
        ),
        obs=ObservationSpace(state=StateSpec(fields=(StateField(key="pose", shape=(7,)),))),
    )
    codes = _codes(info)
    assert codes["guardrails"] == "error"


def test_delta_pose_euler_rotation_deltas_are_guardrail_conformant() -> None:
    # eef_delta_pose carries rotation deltas, which clamp per dimension, so a
    # euler-delta embodiment (e.g. BridgeData V2's 7-D xyz+euler deltas) is
    # guardrail-conformant, not rejected (#143).
    info = _info(
        space=Box(
            shape=(7,),
            low=np.full(7, -0.1),
            high=np.full(7, 0.1),
            semantics=ActionSemantics(
                "eef_delta_pose",
                rotation_repr="euler_xyz",
                dim_labels=("dx", "dy", "dz", "droll", "dpitch", "dyaw", "dgrip"),
            ),
        ),
    )
    assert "guardrails" not in _codes(info)


def test_delta_pose_rot6d_rotation_deltas_are_a_guardrail_error() -> None:
    # A rot6d delta's identity is (1, 0, 0, 0, 1, 0), not the zero vector:
    # per-dimension clamping distorts it and post-clamp Gram-Schmidt
    # re-normalization can amplify the rotation instead of limiting it, the
    # same failure class as an absolute quaternion. 3 xyz + 6 rot6d + 1
    # gripper = 10 dims.
    info = _info(
        space=Box(
            shape=(10,),
            low=np.full(10, -0.1),
            high=np.full(10, 0.1),
            semantics=ActionSemantics(
                "eef_delta_pose",
                rotation_repr="rot6d",
                dim_labels=tuple("abcdefghij"),
            ),
        ),
    )
    assert _codes(info)["guardrails"] == "error"


def test_missing_control_hz_is_a_warning() -> None:
    info = _good_absolute()
    silent = EmbodimentInfo(
        name="fixture",
        action_space=info.action_space,
        observation_space=info.observation_space,
        control_hz=None,
    )
    codes = _codes(silent)
    assert codes["control_hz"] == "warning"
    assert check_embodiment(silent).ok  # warnings never fail the check


def test_zero_width_dims_are_a_warning() -> None:
    info = _info(
        space=Box(
            shape=(2,),
            low=np.array([0.0, 0.5]),
            high=np.array([1.0, 0.5]),
            semantics=ActionSemantics("joint_pos", dim_labels=("a", "b")),
        ),
        obs=ObservationSpace(state=StateSpec(fields=(StateField(key="q", shape=(2,)),))),
    )
    assert _codes(info)["zero_width"] == "warning"


def test_assert_helper_raises_with_summary() -> None:
    bad = _info(space=Box(shape=(2,)))
    with pytest.raises(AssertionError, match="semantics"):
        assert_embodiment_conformant(bad)


def test_report_summary_is_readable() -> None:
    report = check_embodiment(_info(space=Box(shape=(2,))))
    text = report.summary()
    assert "error" in text and "semantics" in text


def test_absolute_mode_prefers_the_control_family_like_the_tool_layer() -> None:
    # A bimanual arm exposes joint_pos and eef_state with the same shape; eef control
    # takes eef_state and joint control takes joint_pos, as the agent tools do.
    obs = ObservationSpace(
        state=StateSpec(
            fields=(
                StateField(key="joint_pos", shape=(2,)),
                StateField(key="eef_state", shape=(2,)),
            )
        )
    )
    for mode in ("eef_abs_pose", "joint_pos"):
        space = Box(
            shape=(2,),
            low=np.zeros(2),
            high=np.ones(2),
            semantics=ActionSemantics(mode, dim_labels=("a", "b")),
        )
        assert "state_alignment" not in _codes(_info(space=space, obs=obs))
    assert reference_state_fields(obs.state, 2, "eef_abs_pose") == ["eef_state"]
    assert reference_state_fields(obs.state, 2, "joint_pos") == ["joint_pos"]
    assert reference_state_fields(None, 2, "joint_pos") == []
    two_eef = StateSpec(
        fields=(StateField(key="eef_a", shape=(2,)), StateField(key="eef_b", shape=(2,)))
    )
    assert reference_state_fields(two_eef, 2, "eef_abs_pose") == ["eef_a", "eef_b"]


def test_device_slots_skip_stream_urls_but_check_paths(tmp_path: Path) -> None:
    class _Factory:
        DEVICE_SLOTS: ClassVar[tuple[DeviceSlot, ...]] = (
            DeviceSlot(arg="top", kind="v4l2", label="top camera"),
            DeviceSlot(arg="left", kind="v4l2", label="left camera"),
            DeviceSlot(arg="right", kind="v4l2", label="right camera"),
        )

    configured = {
        "top": "http://camera-hub.example/stream.mjpeg?src=top",
        "left": "rtsp://cam.local/left",
        "right": str(tmp_path / "missing-video0"),
    }
    issues = check_device_slots(_Factory, configured, sysfs_net=tmp_path)
    assert [i.message.split(" (")[0] for i in issues] == ["right camera"]


# --------------------------------------------------------------------------- #
# check_plugin / assert_plugin_conformant
# --------------------------------------------------------------------------- #
def test_check_plugin_builtin_policy_and_embodiment_are_conformant() -> None:
    assert check_plugin("policy", "scripted").ok
    assert check_plugin("embodiment", "cubepick").ok
    assert_plugin_conformant("policy", "scripted")
    assert_plugin_conformant("embodiment", "cubepick")


def test_check_plugin_unsupported_kind_raises() -> None:
    with pytest.raises(ValueError, match="unsupported plugin kind 'scorer'"):
        check_plugin("scorer", "success_at_end")


def test_check_plugin_unregistered_name_lists_alternatives() -> None:
    report = check_plugin("policy", "no-such-plugin")
    assert not report.ok
    (issue,) = report.issues
    assert issue.code == "registration"
    assert "no-such-plugin" in issue.message
    assert "scripted" in issue.message


def test_check_plugin_forwards_kwargs_and_reports_construction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_robots import registry as reg

    seen: dict[str, object] = {}

    def factory(**kwargs: object) -> object:
        seen.update(kwargs)
        from inspect_robots.mock import ScriptedPolicy

        return ScriptedPolicy(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setitem(reg._FACTORIES["policy"], "kwarg-probe", factory)
    assert check_plugin("policy", "kwarg-probe", chunk_size=2).ok
    assert seen == {"chunk_size": 2}

    def broken(**kwargs: object) -> object:
        raise RuntimeError("no hardware")

    monkeypatch.setitem(reg._FACTORIES["policy"], "broken-probe", broken)
    report = check_plugin("policy", "broken-probe")
    assert not report.ok
    (issue,) = report.issues
    assert issue.code == "construction"
    assert "RuntimeError('no hardware')" in issue.message


def test_check_plugin_rejects_non_protocol_and_non_callable_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_robots import registry as reg

    monkeypatch.setitem(reg._FACTORIES["policy"], "not-a-policy", lambda: object())
    report = check_plugin("policy", "not-a-policy")
    assert not report.ok
    assert report.issues[0].code == "interface"

    class _NonCallable:
        info = object()
        reset = None
        act = None

    monkeypatch.setitem(reg._FACTORIES["policy"], "non-callable", _NonCallable)
    report = check_plugin("policy", "non-callable")
    assert not report.ok
    assert report.issues[0].code == "interface"


def test_check_plugin_policy_metadata_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from inspect_robots import registry as reg
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.spaces import Box

    class _Policy:
        def __init__(self, info: object, config: object) -> None:
            self.info = info
            self.config = config

        def reset(self, scene: object) -> None:
            pass

        def act(self, observation: object) -> object:
            return object()

    good_info = PolicyInfo(name="other-name", action_space=Box(shape=(1,)))
    monkeypatch.setitem(
        reg._FACTORIES["policy"], "meta-probe", lambda: _Policy(good_info, PolicyConfig())
    )
    report = check_plugin("policy", "meta-probe")
    assert report.ok
    assert report.issues[0].severity == "warning"  # info.name != registered name
    assert "meta-probe" in report.issues[0].message

    monkeypatch.setitem(
        reg._FACTORIES["policy"], "meta-probe", lambda: _Policy({"name": "x"}, PolicyConfig())
    )
    report = check_plugin("policy", "meta-probe")
    assert not report.ok
    assert [i.code for i in report.issues] == ["metadata"]
    assert "expected PolicyInfo" in report.issues[0].message

    monkeypatch.setitem(
        reg._FACTORIES["policy"], "meta-probe", lambda: _Policy(good_info, {"horizon": 1})
    )
    report = check_plugin("policy", "meta-probe")
    assert not report.ok
    assert any("expected PolicyConfig" in i.message for i in report.issues)

    bad_spaces = PolicyInfo(
        name="meta-probe",
        action_space="not-a-box",  # type: ignore[arg-type]
        observation_space="not-a-space",  # type: ignore[arg-type]
    )
    monkeypatch.setitem(
        reg._FACTORIES["policy"], "meta-probe", lambda: _Policy(bad_spaces, PolicyConfig())
    )
    report = check_plugin("policy", "meta-probe")
    assert not report.ok
    assert len(report.issues) == 2
    assert "expected Box" in report.issues[0].message
    assert "expected ObservationSpace" in report.issues[1].message


def test_check_plugin_embodiment_metadata_and_declarations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_robots import registry as reg

    closed: list[str] = []

    class _Embodiment:
        def __init__(self, info: object) -> None:
            self.info = info

        def reset(self, scene: object, *, seed: int | None = None) -> object:
            return object()

        def step(self, action: object) -> object:
            return object()

        def close(self) -> None:
            closed.append("closed")

    monkeypatch.setitem(
        reg._FACTORIES["embodiment"], "emb-probe", lambda: _Embodiment({"name": "x"})
    )
    report = check_plugin("embodiment", "emb-probe")
    assert not report.ok
    assert report.issues[0].code == "metadata"
    assert "expected EmbodimentInfo" in report.issues[0].message
    assert closed == ["closed"]  # close runs even when metadata is malformed

    # A declaratively broken embodiment surfaces the check_embodiment findings.
    bad = CubePickEmbodiment()
    object.__setattr__(
        bad.info,
        "action_space",
        Box(shape=(2,)),  # no semantics, no bounds
    )
    monkeypatch.setitem(reg._FACTORIES["embodiment"], "emb-probe", lambda: bad)
    report = check_plugin("embodiment", "emb-probe")
    assert not report.ok
    codes = {i.code for i in report.issues}
    assert {"semantics", "bounds"} <= codes

    # Evaluation-interface findings are included too.
    bad2 = CubePickEmbodiment()
    bad2.health = "not callable"  # type: ignore[attr-defined]
    monkeypatch.setitem(reg._FACTORIES["embodiment"], "emb-probe", lambda: bad2)
    report = check_plugin("embodiment", "emb-probe")
    assert not report.ok
    assert any(i.code == "evaluation_interface" for i in report.issues)


def test_check_plugin_embodiment_close_failure_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_robots import registry as reg

    class _BadClose(CubePickEmbodiment):
        def close(self) -> None:
            raise RuntimeError("transport stuck")

    monkeypatch.setitem(reg._FACTORIES["embodiment"], "bad-close", _BadClose)
    report = check_plugin("embodiment", "bad-close")
    assert not report.ok
    close_issues = [i for i in report.issues if i.code == "close"]
    assert len(close_issues) == 1
    assert "transport stuck" in close_issues[0].message


def test_assert_plugin_conformant_raises_with_summary() -> None:
    with pytest.raises(AssertionError, match="registration"):
        assert_plugin_conformant("policy", "no-such-plugin")
