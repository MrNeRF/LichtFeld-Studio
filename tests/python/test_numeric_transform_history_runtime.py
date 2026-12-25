# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native history coverage for numeric transform preview gestures."""

import os
import struct
from pathlib import Path

import pytest

from runtime_test_app import isolated_app
from test_render_capture_camera import _capture
from test_render_on_demand_idle import _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("space", [0, 1])
@pytest.mark.parametrize("tool,group", [("translate", "pos"), ("rotate", "rot"), ("scale", "scale")])
def test_numeric_transform_native_history(count, space, tool, group):
    endpoint = os.environ.get("LFS_TEST_MCP_ENDPOINT")
    if not endpoint:
        pytest.skip("requires an isolated running app at LFS_TEST_MCP_ENDPOINT")
    setup_code = f'''
import lichtfeld as lf
scene = lf.get_scene()
names = ["numeric_history_probe_" + str(i) for i in range({count})]
for name in names:
    if scene.get_node(name) is None:
        scene.add_group(name)
    lf.set_node_transform(name, [1,0,0,0,0,1,0,0,0,0,1,0,.1,0,0,1])
lf.select_nodes(names)
'''
    setup = _tool(endpoint, "editor_run", {
        "code": setup_code, "show_console": False,
        "wait_for_completion": True, "timeout_ms": 10000,
    })
    assert setup["completed"] and setup["success"], setup
    assert "Traceback" not in setup["output"]["text"], setup
    # Let the app publish selection before the panel checks editability.
    code = f'''
import lichtfeld as lf
from lfs_plugins.transform_controls import TransformControlsController
from types import SimpleNamespace
names = ["numeric_history_probe_" + str(i) for i in range({count})]
assert lf.can_transform_selection(), lf.get_selected_node_names()
lf.undo.clear()
before = [lf.get_node_transform(name) for name in names]
panel = TransformControlsController()
panel._selected = names
panel._active_tool = "builtin.{tool}"
panel._transform_space = {space}
if len(names) == 1:
    panel._update_single_node()
event = SimpleNamespace(current_target=lambda: None)
panel._on_input_focus(event, "transform_{group}_x_str")
for text in ("0", "0.", "0.2", "0.25", "0.250"):
    panel._set_value("{group}", 0, text)
after = [lf.get_node_transform(name) for name in names]
panel._on_input_blur(event, "transform_{group}_x_str")
assert before != after
assert len(lf.undo.undo_names()) == 1, lf.undo.undo_names()
assert lf.undo.undo()
assert [lf.get_node_transform(name) for name in names] == before
assert lf.undo.redo()
assert [lf.get_node_transform(name) for name in names] == after
print("NUMERIC_HISTORY_PASS")
'''
    result = _tool(endpoint, "editor_run", {
        "code": code,
        "show_console": False,
        "wait_for_completion": True,
        "wait_for_output": True,
        "timeout_ms": 10000,
        "output_max_chars": 5000,
    })
    assert result["completed"] and result["success"], result
    assert "NUMERIC_HISTORY_PASS" in str(result), result


def _write_temporal_fixture(path):
    properties = (
        "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        "time_seconds", "log_duration", "is_static", "anchor_x", "anchor_y", "anchor_z",
        *(f"zeta_{term}_{component}_{axis}"
          for term in ("base", "c0", "c1", "c2") for component in ("r", "t") for axis in "xyz"),
    )
    header = ["ply", "format binary_little_endian 1.0", "comment lichtfeld_time_range 0 2", "element vertex 25"]
    header += [f"property float {name}" for name in properties]
    header += ["end_header", ""]
    row = struct.Struct(f"<{len(properties)}f")
    with path.open("wb") as file:
        file.write("\n".join(header).encode("ascii"))
        for y in range(-2, 3):
            for x in range(-2, 3):
                file.write(row.pack(
                    .25 * x, .19 * y, .06 * x, 1.5, .6, -.5, 2.,
                    -2.2, -2.6, -2.8, 1., 0., 0., 0.,
                    .25, 0., 0., 0., 0., 0.,
                    0., 0., 0., .3, .7, .1,
                    *([0.] * 18),
                ))


@pytest.fixture
def temporal_apply_input(tmp_path):
    endpoint = os.environ.get("LFS_TEST_MCP_ENDPOINT")
    asset = os.environ.get("LFS_TEST_TEMPORAL_TRANSFORM_ASSET")
    path = Path(asset).resolve(strict=True) if asset else tmp_path / "animated.ply"
    if not asset:
        _write_temporal_fixture(path)
    if endpoint:
        yield endpoint, path
        return
    if not os.environ.get("LFS_EXECUTABLE"):
        pytest.skip("requires a built GUI or an isolated MCP endpoint")
    with isolated_app(tmp_path) as isolated_endpoint:
        yield isolated_endpoint, path


@pytest.mark.parametrize("space", [0, 1], ids=["local", "world"])
@pytest.mark.parametrize(
    "tool,group,values,retains_node_transform",
    [
        ("translate", "pos", ("0.2",), False),
        ("rotate", "rot", ("90",), False),
        ("scale", "scale", ("1.5", "1.5", "1.5"), False),
        ("scale", "scale", ("1.5",), True),
    ],
    ids=["translate-x", "rotate-x-90", "uniform-scale", "scale-x"],
)
def test_apply_numeric_transform_to_temporal_splat(
    temporal_apply_input, space, tool, group, values, retains_node_transform,
):
    from PIL import ImageChops, ImageStat

    endpoint, path = temporal_apply_input
    # The runner owns one empty application per case and disposes it on exit.
    existing = _tool(endpoint, "scene.list_nodes")["nodes"]
    assert not any(node["gaussian_count"] for node in existing), "use a fresh app for each case"
    parent = "numeric_temporal_test_parent"
    loaded = _tool(endpoint, "scene.load_ply", {"path": str(path)})
    assert loaded.get("success"), loaded
    job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
    assert job.get("success"), job

    def editor(code):
        result = _tool(endpoint, "editor_run", {
            "code": code,
            "show_console": False,
            "wait_for_completion": True,
            "wait_for_output": True,
            "timeout_ms": 10000,
            "output_max_chars": 5000,
        })
        assert result["completed"] and result["success"], result
        assert "Traceback" not in result["output"]["text"], result
        return result

    nodes = _tool(endpoint, "scene.list_nodes")["nodes"]
    node, = [node for node in nodes if node["gaussian_count"] > 0]
    name, uuid = node["name"], node["uuid"]

    def capture_frames():
        images = []
        for frame in (0, 8):
            state = _tool(endpoint, "sequencer.set_ply_source_playback", {
                "uuid": uuid, "frame": frame, "playing": False,
            })
            assert "error" not in state, state
            result, image = _capture(endpoint, {})
            assert image is not None, result
            images.append(image)
        return images

    _tool(endpoint, "render_settings_set", {
        "show_grid": False, "show_coord_axes": False, "show_pivot": False,
    })
    editor(f"""
import lichtfeld as lf
identity = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
lf.get_scene().add_group({parent!r})
lf.set_node_transform({parent!r}, lf.compose_transform([0,0,0], [0,20,30], [1,1,1]))
lf.reparent_node({name!r}, {parent!r})
lf.set_node_transform({name!r}, identity)
lf.select_nodes([{name!r}])
""")
    baseline = capture_frames()
    editor(f"""
import lichtfeld as lf
from lfs_plugins.transform_controls import TransformControlsController
from types import SimpleNamespace
name = {name!r}
identity = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
assert lf.get_selected_node_names() == [name]
assert lf.can_transform_selection()
panel = TransformControlsController()
panel._selected = [name]
panel._active_tool = "builtin.{tool}"
panel._transform_space = {space}
panel._update_single_node()
event = SimpleNamespace(current_target=lambda: None)
for axis, value in enumerate({values!r}):
    prop = "transform_{group}_" + "xyz"[axis] + "_str"
    panel._on_input_focus(event, prop)
    panel._set_value("{group}", axis, value)
    panel._on_input_blur(event, prop)
preview = lf.get_node_transform(name)
assert preview != identity
""")
    before = capture_frames()
    editor(f"""
panel._on_action(None, None, ["bake"])
expected = preview if {retains_node_transform!r} else identity
assert lf.get_node_transform(name) == expected
""")
    after = capture_frames()
    assert ImageChops.difference(before[0], before[1]).getbbox(), "fixture did not animate"
    for unchanged, preview, applied in zip(baseline, before, after):
        effect = max(ImageStat.Stat(ImageChops.difference(unchanged, preview)).mean)
        error = max(ImageStat.Stat(ImageChops.difference(preview, applied)).mean)
        assert effect > 0.01, "numeric edit did not visibly change the fixture"
        assert error < min(0.30, effect / 2), f"Apply changed the rendered pose by {error:.3f}/255"
