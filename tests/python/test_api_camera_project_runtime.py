# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cameras created through the editor must survive native project persistence."""

import importlib.util
import json
import os
import urllib.request
from pathlib import Path
import sys

import pytest

from test_render_on_demand_idle import _call, _initialize, _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.fixture
def camera_runtime(tmp_path, monkeypatch, request):
    executable = os.environ.get("LFS_EXECUTABLE")
    if not executable:
        pytest.skip("requires LFS_EXECUTABLE and a display")
    port = os.environ.get("LFS_MCP_PORT", "45841")
    endpoint = f"http://127.0.0.1:{port}/mcp"
    home = tmp_path / "home"
    home.mkdir()
    preferences = dict(getattr(request, "param", {}).get("preferences", {}))
    requested_backend = os.environ.get("LFS_TEST_TENSOR_BACKEND")
    if requested_backend:
        preferences["tensor_backend"] = {"backend": requested_backend}
    if preferences:
        preferences.setdefault("schema_version", 2)
        config = home / ".lichtfeld" / "config"
        config.mkdir(parents=True)
        (config / "preferences.json").write_text(json.dumps(preferences), encoding="utf-8")
    # urllib caches proxy configuration in its process-global opener.
    monkeypatch.setattr(urllib.request, "_opener", None)
    for name, value in {
        "HOME": str(home),
        "LFS_HOME": str(home / ".lichtfeld"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_DATA_HOME": str(home / ".local/share"),
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "http_proxy": "http://127.0.0.1:9",
        "https_proxy": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "UV_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "LFS_MCP_ENDPOINT": endpoint,
        "LFS_MCP_BRIDGE_LOG": str(tmp_path / "app.log"),
        "LFS_MCP_BRIDGE_LOCK": str(tmp_path / "bridge.lock"),
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("PYTHONHOME", "PYTHONPATH"):
        monkeypatch.delenv(name, raising=False)
    path = Path(__file__).resolve().parents[2] / "scripts/lichtfeld_mcp_bridge.py"
    spec = importlib.util.spec_from_file_location("camera_test_bridge", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    assert not bridge.endpoint_ready(), "test port is already in use"
    monkeypatch.setattr(bridge, "pick_launch_command", lambda: [
        executable, "--no-splash", "--mcp-port", port,
    ])
    try:
        bridge.ensure_server_ready()
        request.node.camera_process = bridge._spawned_processes[-1][0]
        _initialize(endpoint)
        tools = _call(endpoint, "tools/list")["tools"]
        (tmp_path / "tools.json").write_text(json.dumps(tools, indent=2))
        assert {"editor_run", "project_save_as", "project_open"} <= {t["name"] for t in tools}
        _call(endpoint, "resources/list")
        for uri in ("runtime/catalog", "runtime/state", "ui/state", "scene/state", "selection/current"):
            _call(endpoint, "resources/read", {"uri": "lichtfeld://" + uri})
        yield endpoint
    finally:
        bridge.cleanup_spawned_processes()


def _editor(endpoint, code):
    result = _tool(endpoint, "editor_run", {
        "code": code, "show_console": False, "timeout_ms": 10000,
    })
    if result.get("running"):
        result = _tool(endpoint, "editor_wait", {"timeout_ms": 10000})
    assert result.get("completed") and result.get("success"), result
    assert "Traceback" not in result.get("output", {}).get("text", ""), result
    return result.get("output", {}).get("text", "")


@pytest.fixture
def camera_runtime_with_numpy(camera_runtime, numpy):
    # The test requirements provide NumPy. Share that explicit dependency with
    # the matching embedded interpreter, without depending on a user's uv cache.
    site = str(Path(numpy.__file__).resolve().parent.parent)
    _editor(camera_runtime, f'''
import sys
assert sys.version_info[:2] == {sys.version_info[:2]!r}, "Run runtime tests with the build's Python interpreter"
sys.path.insert(0, {site!r})
import numpy
assert numpy.__version__ == {numpy.__version__!r}
''')
    return camera_runtime


def _ui_editor(endpoint, code):
    return _editor(endpoint, '''
import threading, traceback, lichtfeld as lf
_test_ui_done, _test_ui_errors = threading.Event(), []
def _test_ui_run():
    try:
        exec(UI_SOURCE, globals())
    except Exception:
        _test_ui_errors.append(traceback.format_exc())
    finally:
        _test_ui_done.set()
lf.ui.schedule_on_ui_thread(_test_ui_run)
assert _test_ui_done.wait(5), "UI did not process the test action"
assert not _test_ui_errors, _test_ui_errors
'''.replace("UI_SOURCE", repr(code)))


def test_api_camera_save_reopen_exact(camera_runtime, tmp_path):
    endpoint = camera_runtime
    _editor(endpoint, '''
import lichtfeld as lf, json
scene = lf.get_scene()
parent = scene.add_group("API cameras")
for index, translation in enumerate(([0., 0., 0.], [1.25, -2.5, 3.75])):
    r = lf.Tensor.eye(3, device="cpu", dtype="float32")
    t = lf.Tensor.zeros([3, 1], device="cpu", dtype="float32")
    for row, value in enumerate(translation):
        t[row, 0] = value
    scene.add_camera(f"API camera {index}", parent, r, t, 50., 55., 100, 120, uid=index)
def camera_state():
    return {n.name: {"R": n.camera_R.cpu().tolist(),
                     "T": n.camera_T.cpu().reshape([3]).tolist(),
                     "fx": n.camera_focal_x, "fy": n.camera_focal_y,
                     "width": n.camera_width, "height": n.camera_height,
                     "uid": n.camera_uid, "uuid": n.uuid}
            for n in lf.get_scene().get_nodes() if n.has_camera}
''')
    snapshot = tmp_path / "camera-state.json"
    capture = f"open({str(snapshot)!r}, 'w').write(json.dumps(camera_state(), sort_keys=True))"
    _editor(endpoint, capture)
    before = json.loads(snapshot.read_text())
    assert len(before) == 2
    assert before["API camera 1"]["T"] == [1.25, -2.5, 3.75]
    project = tmp_path / "api-cameras.licht"
    saved = _tool(endpoint, "project_save_as", {"path": str(project)})
    assert saved.get("success", True), saved
    assert project.is_file()
    opened = _tool(endpoint, "project_open", {"path": str(project), "discard_changes": True})
    assert opened.get("success", True), opened
    _editor(endpoint, capture)
    after = json.loads(snapshot.read_text())
    assert after == before
    # Re-saving exercises the restored distortion tensors too.
    saved = _tool(endpoint, "project_save_as", {"path": str(tmp_path / "reopened.licht")})
    assert saved.get("success", True), saved

    _editor(endpoint, '''
scene = lf.get_scene()
count = len(scene.get_nodes())
r = lf.Tensor.eye(3, device="cpu")
t = lf.Tensor.zeros([3], device="cpu")
cases = [
    (lf.Tensor(), t, 50., 50., 100, 100, "R"),
    (r, lf.Tensor(), 50., 50., 100, 100, "T"),
    (lf.Tensor.zeros([9], device="cpu"), t, 50., 50., 100, 100, "R"),
    (lf.Tensor.eye(3, device="cpu", dtype="int32"), t, 50., 50., 100, 100, "R"),
    (r, lf.Tensor.zeros([1, 3], device="cpu"), 50., 50., 100, 100, "T"),
    (r, lf.Tensor.zeros([3], device="cpu", dtype="int32"), 50., 50., 100, 100, "T"),
    (r, t, 0., 50., 100, 100, "focal"),
    (r, t, 50., -1., 100, 100, "focal"),
    (r, t, float("nan"), 50., 100, 100, "focal"),
    (r, t, 50., float("inf"), 100, 100, "focal"),
    (r, t, 50., 50., 0, 100, "width"),
    (r, t, 50., 50., 100, -1, "height"),
    (lf.Tensor.full([3, 3], float("nan"), device="cpu"), t, 50., 50., 100, 100, "R"),
    (r, lf.Tensor.full([3], float("inf"), device="cpu"), 50., 50., 100, 100, "T"),
]
for rotation, translation, fx, fy, width, height, field in cases:
    try:
        scene.add_camera("invalid", -1, rotation, translation, fx, fy, width, height)
    except ValueError as error:
        assert field in str(error), str(error)
    else:
        raise AssertionError(f"accepted invalid {field}")
    assert len(scene.get_nodes()) == count
print("rejected all invalid cameras without inserting nodes")
''')


def test_api_camera_without_uid_gets_the_next_free_one(camera_runtime):
    output = _editor(camera_runtime, '''
import lichtfeld as lf
scene = lf.get_scene()
parent = scene.add_group("Auto uid cameras")
r = lf.Tensor.eye(3, device="cpu")
t = lf.Tensor.zeros([3], device="cpu")
scene.add_camera("given uid", parent, r, t, 50., 50., 100, 100, uid=7)
scene.add_camera("auto uid a", parent, r, t, 50., 50., 100, 100)
scene.add_camera("auto uid b", parent, r, t, 50., 50., 100, 100)
uids = {n.name: n.camera_uid for n in scene.get_nodes() if n.has_camera}
print(uids["given uid"], uids["auto uid a"], uids["auto uid b"])
''')
    assert output.split()[-3:] == ["7", "8", "9"], output


def test_viewport_focus_round_trip_and_missing_fields(camera_runtime, tmp_path):
    import shutil
    from test_render_capture_environment import _splat_fixture

    model = tmp_path / "focus-grid.ply"
    _splat_fixture(model)
    _tool(camera_runtime, "scene_load_ply", {"path": str(model)})
    job = _tool(camera_runtime, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
    assert job["success"], job
    _editor(camera_runtime, """import lichtfeld as lf
s = lf.get_render_settings()
s.raster_backend = "3dgut"
s.depth_of_field = True
s.focus_distance = 3.25
""")
    project = tmp_path / "focus.licht"
    saved = _tool(camera_runtime, "project_save_as", {"path": str(project)})
    assert saved.get("success", True) and project.is_file(), saved
    earlier = tmp_path / "earlier.licht"
    shutil.copyfile(Path(__file__).parents[1] / "data" / "portable-ply.licht", earlier)
    for path, enabled in ((earlier, False), (project, True)):
        result = _tool(camera_runtime, "project_open", {"path": str(path), "discard_changes": True})
        assert result.get("success", True), result
        _editor(camera_runtime, f"""s = lf.get_render_settings()
assert s.depth_of_field == {enabled!r}
assert not lf.viewport_focus_state()[0]
""")
    _editor(camera_runtime, "assert abs(s.focus_distance - 3.25) < 0.001")
    from test_portable_project import rewrite_chapter
    picked = tmp_path / "picked.licht"
    picked.write_bytes(rewrite_chapter(earlier.read_bytes(), b"VIEW", lambda view:
        view["render_settings"].update(focus_point_locked=True, focus_point=[0, 0, 0], depth_of_field=True)))
    assert _tool(camera_runtime, "project_open", {"path": str(picked), "discard_changes": True}).get("success", True)
    _editor(camera_runtime, """lf.set_camera((0, 0, 2), (0, 0, 0))
locked, pending, distance = lf.viewport_focus_state()
assert locked and not pending and abs(distance - 2) < 0.01
""")
    _editor(camera_runtime, """from lfs_plugins.ui.store import RuntimeState
generation = RuntimeState.viewport_focus_generation.value
assert lf.begin_viewport_focus_pick()
assert lf.viewport_focus_state()[1]
assert RuntimeState.viewport_focus_generation.value > generation
generation = RuntimeState.viewport_focus_generation.value
lf.get_render_settings().point_cloud_mode = True
""")
    _editor(camera_runtime, """assert not lf.viewport_focus_state()[1]
assert RuntimeState.viewport_focus_generation.value > generation
lf.get_render_settings().point_cloud_mode = False
generation = RuntimeState.viewport_focus_generation.value
lf.set_camera((0, 0, 3), (0, 0, 0))
""")
    _editor(camera_runtime, """assert abs(lf.viewport_focus_state()[2] - 3) < 0.01
assert RuntimeState.viewport_focus_generation.value > generation
lf.set_camera((0, 0, 2), (0, 0, 0))
""")
    round_trip = tmp_path / "picked-round-trip.licht"
    assert _tool(camera_runtime, "project_save_as", {"path": str(round_trip)}).get("success", True)
    _editor(camera_runtime, "assert lf.release_viewport_focus_point()")
    assert _tool(camera_runtime, "project_open", {"path": str(round_trip), "discard_changes": True}).get("success", True)
    _editor(camera_runtime, """locked, pending, distance = lf.viewport_focus_state()
assert locked and not pending and abs(distance - 2) < 0.01
""")
    assert _tool(camera_runtime, "project_open", {"path": str(earlier), "discard_changes": True}).get("success", True)
    _editor(camera_runtime, """assert not lf.viewport_focus_state()[0]
assert lf.get_render_settings().focus_distance == 5.0
""")


def test_chromatic_project_defaults_and_round_trip(camera_runtime, tmp_path):
    from test_render_capture_environment import _splat_fixture

    model = tmp_path / "chromatic-grid.ply"
    _splat_fixture(model)
    _tool(camera_runtime, "scene_load_ply", {"path": str(model)})
    job = _tool(camera_runtime, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
    assert job["success"], job
    _editor(camera_runtime, """import lichtfeld as lf
s = lf.get_render_settings()
s.chromatic_aberration_enabled = True
s.chromatic_shift = 0.125
s.chromatic_edge_bias = 35
s.chromatic_reverse = True
""")
    project = tmp_path / "chromatic.licht"
    saved = _tool(camera_runtime, "project_save_as", {"path": str(project)})
    assert saved.get("success", True) and project.is_file(), saved
    fixture = (Path(__file__).parents[1] / "data" / "portable-ply.licht").read_bytes()
    earlier = tmp_path / "no-chromatic.licht"
    earlier.write_bytes(fixture)

    def open_project(path):
        result = _tool(camera_runtime, "project_open", {"path": str(path), "discard_changes": True})
        assert result.get("success", True), result

    open_project(earlier)
    _editor(camera_runtime, "s = lf.get_render_settings(); assert not s.chromatic_aberration_enabled")
    open_project(project)
    _editor(camera_runtime, """s = lf.get_render_settings()
assert s.chromatic_aberration_enabled
assert s.chromatic_reverse
assert abs(s.chromatic_shift - 0.125) < 0.001 and abs(s.chromatic_edge_bias - 35) < 0.001
""")

def test_atmosphere_project_defaults(camera_runtime, tmp_path):
    import shutil
    import time

    from PIL import Image

    from test_render_capture_environment import _difference, _splat_fixture

    def open_project(path):
        result = _tool(camera_runtime, "project_open", {"path": str(path), "discard_changes": True})
        assert result.get("success", True), result
        deadline = time.monotonic() + 20
        while True:
            info = _tool(camera_runtime, "project_get_info")
            if info.get("hydration_state") == "complete":
                return
            assert info.get("hydration_state") != "failed" and time.monotonic() < deadline, info
            time.sleep(0.05)

    model = tmp_path / "atmosphere-grid.ply"
    _splat_fixture(model)
    _tool(camera_runtime, "scene_load_ply", {"path": str(model)})
    job = _tool(camera_runtime, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
    assert job["success"], job
    _editor(camera_runtime, """import lichtfeld as lf
s = lf.get_render_settings()
s.haze_enabled = True
s.haze_visibility = 6.25
s.haze_color = (0.25, 0.55, 0.8)
s.haze_speed = 0
""")
    project = tmp_path / "atmosphere.licht"
    saved = _tool(camera_runtime, "project_save_as", {"path": str(project)})
    assert saved.get("success", True) and project.is_file(), saved
    earlier = tmp_path / "no-atmosphere.licht"
    shutil.copyfile(Path(__file__).parents[1] / "data" / "portable-ply.licht", earlier)
    for path, enabled in ((earlier, False), (project, True)):
        open_project(path)
        _editor(camera_runtime, f"""s = lf.get_render_settings()
assert s.haze_enabled == {enabled!r}
assert abs(s.haze_visibility - {6.25 if enabled else 20.0}) < 0.001
assert abs(s.haze_color[1] - {0.55 if enabled else 0.8}) < 0.001
assert s.haze_speed == 0
""")

    def render(name, script=""):
        path = tmp_path / f"{name}.png"
        _editor(camera_runtime, script + f"\nlf.export_viewport_image({str(path)!r}, "
                "width=512, height=512, include_provenance=False)")
        with Image.open(path) as image:
            return image.convert("RGB")

    initial = render("initial", """lf.set_camera((0, 0, 4), (0, 0, 0))
s = lf.get_render_settings()
s.haze_mode = "fog"
s.haze_variation = 100
s.haze_strength = 65
s.haze_scale = 45
""")
    _editor(camera_runtime, "s.haze_speed = 100")
    deadline = time.monotonic() + 4
    while True:
        moved = render("moving")
        if _difference(initial, moved) > 0.1:
            break
        assert time.monotonic() < deadline, "Fog did not develop a measurable phase"
    stopped = render("stopped", "s.haze_speed = 0")
    assert _difference(initial, stopped) > 0.1
    before = tmp_path / "stopped.licht"
    saved = _tool(camera_runtime, "project_save_as", {"path": str(before)})
    assert saved.get("success", True) and before.is_file(), saved
    resized = render("resized", "s.haze_visibility = 12.5")
    assert _difference(stopped, resized) > 0.1
    target = tmp_path / "resized.licht"
    saved = _tool(camera_runtime, "project_save_as", {"path": str(target)})
    assert saved.get("success", True) and target.is_file(), saved
    open_project(target)
    assert _difference(resized, render("reopened")) <= 0.1
    restored = render("restored", "lf.get_render_settings().haze_visibility = 6.25")
    assert _difference(stopped, restored) <= 0.1
