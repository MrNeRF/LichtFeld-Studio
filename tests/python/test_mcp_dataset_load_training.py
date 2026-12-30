# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dataset replacement must not stop an unconfirmed training run."""

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import zlib

import pytest

from test_render_on_demand_idle import _call, _initialize, _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def _wait(predicate, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.05)
    raise AssertionError("training state did not settle")


def _stop_training(tool):
    def job():
        return tool("runtime_job_describe", job_id="training.main")

    if job()["actions"]["cancel"]:
        tool("runtime_job_control", job_id="training.main", action="cancel")
    # Stopping is already inactive in the job API, but the worker still owns the scene.
    _wait(lambda: job()["status"] in {"finished", "failed"})


def _dataset(root, color, camera_count=2):
    images = root / "images"
    sparse = root / "sparse" / "0"
    images.mkdir(parents=True)
    sparse.mkdir(parents=True)

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    for index in range(camera_count):
        pixels = b"".join(b"\0" + bytes(
            component for x in range(64)
            for component in ((color + x + index * 20) % 256, y * 3, 70)
        ) for y in range(64))
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">2I5B", 64, 64, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
        (images / f"{index}.png").write_bytes(png)
    (sparse / "cameras.txt").write_text("1 PINHOLE 64 64 50 50 32 32\n")
    (sparse / "images.txt").write_text(
        "".join(f"{i + 1} 1 0 0 0 {i * .3:g} 0 4 1 {i}.png\n\n" for i in range(camera_count))
    )
    (sparse / "points3D.txt").write_text("".join(
        f"{y * 20 + x + 1} {(x - 9.5) * .1} {(y - 9.5) * .1} 0 200 100 50 0\n"
        for y in range(20) for x in range(20)))
    return str(root)


@pytest.fixture
def endpoint(tmp_path):
    configured = os.environ.get("LFS_TEST_MCP_ENDPOINT")
    if configured:
        _initialize(configured)
        yield configured
        return

    root = Path(__file__).resolve().parents[2]
    build = Path(os.environ.get("LFS_TEST_BUILD_DIR", root / "build"))
    executable = Path(os.environ.get(
        "LFS_EXECUTABLE", build / ("LichtFeld-Studio.exe" if os.name == "nt" else "LichtFeld-Studio")))
    assert executable.is_file(), f"Build the GUI executable first: {executable}"
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", int(os.environ.get("LFS_MCP_PORT", "0"))))
        port = sock.getsockname()[1]
    address = f"http://127.0.0.1:{port}/mcp"
    home = tmp_path / "home"
    for directory in (home, home / ".config", home / ".cache", home / ".local/share", home / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LFS_HOME=str(home), HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
               XDG_CACHE_HOME=str(home / ".cache"), XDG_DATA_HOME=str(home / ".local/share"),
               TMPDIR=str(home / "tmp"), NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    for name in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env[name] = "http://127.0.0.1:9"
    with (tmp_path / "app.log").open("w") as log:
        app = subprocess.Popen([str(executable), "--no-splash", "--no-download", "--mcp-port", str(port)],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            def ready():
                assert app.poll() is None, f"GUI exited; see {tmp_path / 'app.log'}"
                try:
                    _initialize(address)
                    return True
                except OSError:
                    return False
            _wait(ready)
            discovery = {method: _call(address, method) for method in ("tools/list", "resources/list")}
            for name in ("runtime/catalog", "runtime/state", "ui/state", "scene/state", "selection/current"):
                discovery[name] = _call(address, "resources/read", {"uri": "lichtfeld://" + name})
            (tmp_path / "discovery.json").write_text(json.dumps(discovery))
            yield address
        finally:
            app.terminate()
            try:
                app.wait(timeout=20)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait(timeout=20)


@pytest.mark.parametrize("paused", [False, True], ids=["running", "paused"])
def test_dataset_load_preserves_active_training(tmp_path, paused, endpoint):
    dataset = _dataset(tmp_path / "source", 60)
    replacement = _dataset(tmp_path / "replacement-source", 150)

    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def load(path, output):
        return tool("scene_load_dataset", path=path, images_folder="images", min_track_length=0,
                    output_path=str(output))

    def state():
        return tool("training_get_state")

    # Idle admission and normal dataset loading must keep working.
    assert load(dataset, tmp_path / "initial")["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1000000,
                                       "max_cap": 2000})
    tool("training_start")
    try:
        _wait(lambda: state()["iteration"] > 10)
        if paused:
            tool("runtime_job_control", job_id="training.main", action="pause")
            _wait(lambda: (snapshot := state())["is_paused"] and not snapshot["is_running"])
        before = state()
        params = tool("training_params_get")
        modal = tool("ui_modal_get")
        nodes = [(n["name"], n["type"])
                 for n in tool("scene_list_nodes")["nodes"]]
        response = _call(endpoint, "tools/call", {
            "name": "scene_load_dataset", "arguments": {
                "path": replacement, "images_folder": "images", "min_track_length": 0,
                "output_path": str(tmp_path / "replacement"),
                "strategy": "mcmc", "max_iterations": 12345,
            },
        })
        assert response["isError"], response
        time.sleep(0.2)  # Allow any wrongly requested asynchronous stop to complete.
        after = state()
        assert after["is_running"] or after["is_paused"], "rejected dataset load stopped the training run"
        assert after["is_paused"] == paused
        assert tool("training_params_get") == params, "rejected load changed parameters"
        assert [(n["name"], n["type"])
                for n in tool("scene_list_nodes")["nodes"]] == nodes
        assert tool("ui_modal_get") == modal
        if paused:
            assert after["iteration"] == before["iteration"]
            assert after["num_gaussians"] == before["num_gaussians"]
            tool("runtime_job_control", job_id="training.main", action="resume")
        _wait(lambda: state()["iteration"] > before["iteration"])
    finally:
        _stop_training(tool)

    # Explicit stop still permits replacement with the requested settings.
    assert load(replacement, tmp_path / "after-stop")["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    assert not state()["is_running"]


def test_sparse_visibility_respects_training_lifetime(tmp_path, endpoint):
    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def splats():
        return [n["name"] for n in tool("scene_list_nodes")["nodes"] if n["type"] == "splat"]

    def simplify(method):
        job = tool("scene_simplify_splats", source_name="Model", method=method, ratio=0.1)
        response = _call(endpoint, "tools/call", {
            "name": "runtime_job_wait",
            "arguments": {"job_id": job["job_id"], "until": "inactive", "timeout_ms": 10000},
        })
        return response["structuredContent"]

    dataset = _dataset(tmp_path / "source", 60, camera_count=4)
    assert tool("scene_load_dataset", path=dataset, min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 10000, "max_cap": 2000})
    tool("training_start")
    try:
        _wait(lambda: tool("training_get_state")["iteration"] > 10)
        for paused in (False, True):
            if paused:
                tool("runtime_job_control", job_id="training.main", action="pause")
                _wait(lambda: tool("training_get_state")["is_paused"])
            before = tool("training_get_state")
            original = splats()
            result = simplify("sparse")
            assert result["status"] == "failed", result
            assert "SPARSE" in result["error"]["message"], result
            assert splats() == original
            merged = simplify("sparse-merge")
            assert merged["status"] == "finished", merged
            copies = splats()
            assert len(copies) == len(original) + 1 and set(original) <= set(copies)
            after = tool("training_get_state")
            assert after["is_paused"] == paused
            if paused:
                assert after["iteration"] == before["iteration"]
            else:
                _wait(lambda: tool("training_get_state")["iteration"] > before["iteration"])
        tool("runtime_job_control", job_id="training.main", action="resume")
        _wait(lambda: tool("training_get_state")["iteration"] > before["iteration"])
    finally:
        _stop_training(tool)


@pytest.mark.parametrize("state", ["stopped", "running", "paused", "stopping"])
def test_reset_training_preserves_dataset_edits(tmp_path, state, endpoint):
    dataset = Path(_dataset(tmp_path / "source", 60, camera_count=4))

    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def edit(code):
        result = tool("editor_run", code="import lichtfeld as lf\n" + code,
                      wait_for_completion=True, show_console=False)
        assert result["success"] and "Traceback" not in result["output"]["text"], result
        return result["output"]["text"].strip()

    def nodes():
        return {node["name"]: node for node in tool("scene_list_nodes")["nodes"]}

    def start(*, optimize_poses=False):
        tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200 if optimize_poses else 1000000,
                                           "max_cap": 2000, "pose_opt": optimize_poses})
        tool("training_start")
        _wait(lambda: tool("training_get_state")["iteration"] > (200 if optimize_poses else 10))

    def poses():
        return edit("s=lf.get_scene(); print([(s.get_node(n).camera_R.tolist(), "
                    "s.get_node(n).camera_T.tolist()) for n in ('0.png', '2.png', '3.png')])")

    assert tool("scene_load_dataset", path=str(dataset), min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    _wait(lambda: "PointCloud" in nodes())
    modal = tool("ui_modal_get")
    if modal["open"] and modal["title"] == "Set as Default Application":
        tool("ui_modal_press", label="Don't Ask Again")

    def activate(role):
        edit("lf.select_node('PointCloud')")
        _wait(lambda: edit(f"print(lf.ui.activate_crop_tool({role!r}))") == "True")

    if state == "stopped":
        edit("s=lf.get_scene(); p=s.get_node('PointCloud'); "
             "group=s.add_group('Training seed group', p.parent_id); assert s.reparent(p.id, group)")

    activate("roi")
    roi = edit("print(lf.get_scene().get_node('PointCloud_ROI').uuid)")
    activate("crop")
    edit("s=lf.get_scene(); s.get_node('PointCloud_Crop').cropbox().max=(0, 2, 2); "
         "lf.ui.apply_crop_tool(); s.remove_node('1.png', False)")
    def seed_contents():
        return edit("import hashlib; p=lf.get_scene().get_node('PointCloud').point_cloud(); "
                    "print(hashlib.sha256(repr((p.means.tolist(), p.colors.tolist())).encode()).hexdigest())")

    assert nodes()["PointCloud"]["gaussian_count"] == 200
    original_seed = seed_contents()
    seed_parent = edit("s=lf.get_scene(); print(s.get_node_by_id(s.get_node('PointCloud').parent_id).uuid)")
    if state == "stopped":
        edit("lf.reset_training()")
        assert nodes()["PointCloud"]["gaussian_count"] == 200
        assert "1.png" not in nodes()
    original_poses = poses()
    start(optimize_poses=state == "stopped")
    if state == "stopped":
        _stop_training(tool)
        assert poses() != original_poses
        # Rehome to the current model parent if the original seed group was removed.
        seed_parent = edit("s=lf.get_scene(); group=s.get_node('Training seed group'); "
                           "parent=group.parent_id; assert s.reparent(s.get_node('Model').id, parent); "
                           "s.remove_node(group.name, False); print(s.get_node_by_id(parent).uuid)")
        edit("s=lf.get_scene(); roi=s.get_node('PointCloud_ROI'); roi.locked=True; "
             "assert not s.reparent(roi.id, -1)")
    elif state == "paused":
        tool("runtime_job_control", job_id="training.main", action="pause")
        _wait(lambda: tool("training_get_state")["is_paused"])
    edit("lf.get_scene().set_camera_training_enabled('0.png', False)")
    # A reset must use the exact cropped seed even when the source has changed.
    points = dataset / "sparse" / "0" / "points3D.txt"
    points.rename(points.with_suffix(".original"))
    if state == "stopped":
        # A singular model frame makes the staged seed unsuitable as a parent for the ROI.
        edit("lf.set_node_transform('Model', lf.compose_transform([1, 2, 3], [0, 0, 0], [0, 1, 1]))")
        tool("project_save_as", path=str(tmp_path / "before-rejected-reset.licht"))
        _wait(lambda: not tool("project_get_info")["dirty"])
        before_failed_reset = nodes()
        before_poses = poses()
        before_history = tool("history_get")["undo_names"]
        assert before_history
        before_iteration = tool("training_get_state")["iteration"]
        edit("lf.reset_training()")
        assert nodes() == before_failed_reset
        assert poses() == before_poses
        assert tool("history_get")["undo_names"] == before_history
        assert not tool("project_get_info")["dirty"]
        assert tool("training_get_state")["iteration"] == before_iteration
        edit("lf.set_node_transform('Model', lf.compose_transform([1, 2, 3], [0, 0, 0], [1, 1, 1]))")
        expected_model_pose = edit("print(lf.get_scene().get_node('Model').world_transform)")
        expected_roi_pose = edit("print(lf.get_scene().get_node('PointCloud_ROI').world_transform)")
    if state == "stopping":
        tool("runtime_job_control", job_id="training.main", action="cancel")
        tool("runtime_job_wait", job_id="training.main", until="inactive", timeout_ms=90000)
    edit("lf.reset_training()")
    _wait(lambda: tool("training_get_state")["iteration"] == 0)
    restored = nodes()
    assert not tool("history_get")["can_undo"]
    assert not tool("history_get")["can_redo"]
    assert "1.png" not in restored and "Model" not in restored
    assert restored["PointCloud"]["gaussian_count"] == 200
    assert seed_contents() == original_seed
    assert edit("s=lf.get_scene(); print(s.get_node_by_id(s.get_node('PointCloud').parent_id).uuid)") == seed_parent
    if state == "stopped":
        assert poses() == original_poses
        assert tool("project_get_info")["dirty"]
        assert edit("print(lf.get_scene().get_node('PointCloud_ROI').locked)") == "True"
        assert edit("print(lf.get_scene().get_node('PointCloud').world_transform)") == expected_model_pose
        assert edit("print(lf.get_scene().get_node('PointCloud_ROI').world_transform)") == expected_roi_pose
    assert edit("s=lf.get_scene(); print(s.get_node('PointCloud_ROI').uuid)") == roi
    assert edit("print(lf.get_scene().get_node('0.png').get('training_enabled'))") == "False"
    if state == "stopped":
        edit("lf.get_scene().add_group('After reset')")
        assert "After reset" in nodes()
        assert tool("history_undo")["success"]
        assert nodes() == restored
    start()
    _stop_training(tool)


def test_reset_reloads_changed_colmap_track_filter(tmp_path, endpoint):
    dataset = Path(_dataset(tmp_path / "source", 60))
    points = dataset / "sparse" / "0" / "points3D.txt"
    points.write_text("".join(
        f"{line}{' 1 0 2 0' if index % 2 == 0 else ' 1 0'}\n"
        for index, line in enumerate(points.read_text().splitlines())
    ))

    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def point_count():
        return next((n["gaussian_count"] for n in tool("scene_list_nodes")["nodes"]
                     if n["name"] == "PointCloud"), None)

    assert tool("scene_load_dataset", path=str(dataset), min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    assert point_count() == 400
    result = tool("editor_run", code="import lichtfeld as lf\n"
                  "lf.dataset_params().min_track_length = 2\nlf.reset_training()",
                  wait_for_completion=True, show_console=False)
    assert result["success"] and "Traceback" not in result["output"]["text"], result
    assert point_count() == 200

def test_reset_reloads_original_calibration_after_undistorted_training(tmp_path, endpoint):
    dataset = Path(_dataset(tmp_path / "source", 60))
    (dataset / "sparse" / "0" / "cameras.txt").write_text(
        "1 SIMPLE_RADIAL 64 64 50 32 32 0.2\n", encoding="ascii"
    )

    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def edit(code):
        response = tool("editor_run", code="import lichtfeld as lf\n" + code,
                        wait_for_completion=True, show_console=False)
        assert response["success"] and "Traceback" not in response["output"]["text"], response
        return response["output"]["text"].strip()

    def intrinsics():
        return edit("c=lf.get_scene().get_node('0.png'); "
                    "print(c.camera_focal_x, c.camera_focal_y, c.camera_center_x, "
                    "c.camera_center_y, c.camera_width, c.camera_height)")

    assert tool("scene_load_dataset", path=str(dataset), min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    original = intrinsics()
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200, "max_cap": 2000,
                                       "undistort": True})
    tool("training_start")
    _wait(lambda: tool("training_get_state")["iteration"] > 3)
    _stop_training(tool)
    assert intrinsics() != original

    edit("lf.reset_training()")
    _wait(lambda: tool("training_get_state")["iteration"] == 0)
    assert intrinsics() == original
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200, "max_cap": 2000,
                                       "undistort": False, "gut": True})
    tool("training_start")
    try:
        _wait(lambda: tool("training_get_state")["iteration"] > 3)
        assert intrinsics() == original
    finally:
        _stop_training(tool)


def test_reset_preserves_seed_identity_when_name_is_taken(tmp_path, endpoint):
    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def edit(code):
        response = tool("editor_run", code="import lichtfeld as lf\n" + code,
                        wait_for_completion=True, show_console=False)
        assert response["success"] and "Traceback" not in response["output"]["text"], response

    def nodes():
        return tool("scene_list_nodes")["nodes"]

    assert tool("scene_load_dataset", path=_dataset(tmp_path / "source", 60), min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    seed = next(node for node in nodes() if node["name"] == "PointCloud")
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200, "max_cap": 2000})
    tool("training_start")
    _wait(lambda: tool("training_get_state")["iteration"] > 3)
    _stop_training(tool)
    edit("s=lf.get_scene(); s.add_group('PointCloud'); s.add_group('PointCloud_2')")
    occupied = {node["name"]: node["uuid"] for node in nodes() if node["name"].startswith("PointCloud")}

    edit("lf.reset_training()")
    _wait(lambda: tool("training_get_state")["iteration"] == 0)
    restored = nodes()
    assert {node["name"]: node["uuid"] for node in restored
            if node["name"] in occupied} == occupied
    assert len({node["name"] for node in restored}) == len(restored)
    point_cloud = next(node for node in restored if node["uuid"] == seed["uuid"])
    assert point_cloud["name"] == "PointCloud_3"
    assert point_cloud["gaussian_count"] == seed["gaussian_count"]

def test_reset_refreshes_evaluation_split_before_start(tmp_path, endpoint):
    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    def edit(code):
        response = tool("editor_run", code="import lichtfeld as lf\n" + code,
                        wait_for_completion=True, show_console=False)
        assert response["success"] and "Traceback" not in response["output"]["text"], response

    def reset():
        edit("lf.reset_training()")
        _wait(lambda: tool("training_get_state")["iteration"] == 0)

    def run(step, expected_eval, width):
        edit(f"p=lf.optimization_params(); p.clear_eval_steps(); p.add_eval_step({step})")
        directory = tmp_path / "output" / f"eval_step_{step}"
        tool("training_start")
        try:
            def saved_eval():
                return {image.stem for image in directory.glob("*.png")
                        if not image.stem.endswith("_normals")}

            _wait(lambda: len(saved_eval()) >= len(expected_eval), timeout=45)
        finally:
            _stop_training(tool)
        assert saved_eval() == expected_eval
        cameras = tool("camera_list")["cameras"]
        assert {(c["image_width"], c["image_height"]) for c in cameras
                if c["training_enabled"] and Path(c["image_name"]).stem not in expected_eval} == {(width, width)}

    source = _dataset(tmp_path / "source", 60, camera_count=6)
    assert tool("scene_load_dataset", path=source, min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200, "max_cap": 2000,
                                       "enable_eval": True})
    edit("d=lf.dataset_params(); d.test_every=3; d.resize_factor=4")
    reset()
    run(8, {"0", "3"}, 16)

    reset()
    edit("d=lf.dataset_params(); d.test_every=2; d.resize_factor=1")
    reset()
    run(9, {"0", "2", "4"}, 64)

    edit("s=lf.get_scene(); s.set_camera_training_flags([(name, False) for name in ('0.png', '2.png', '4.png')])")
    reset()
    run(10, {"1", "5"}, 64)

    reset()
    edit("lf.dataset_params().test_every=3")
    run(11, {"1"}, 64)

@pytest.mark.parametrize("option", ["images", "centralize_dataset"])
def test_reset_reloads_dataset_after_config_import(tmp_path, endpoint, option):
    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    source = Path(_dataset(tmp_path / "source", 60))
    alternate = source / "alternate"
    alternate.mkdir()
    for image in (source / "images").glob("*.png"):
        (alternate / image.name).write_bytes(image.read_bytes())
    assert tool("scene_load_dataset", path=str(source), min_track_length=0,
                output_path=str(tmp_path / "output"))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    before = {c["name"]: c for c in tool("camera_list")["cameras"]}
    config = tmp_path / "training.json"
    changed = "alternate" if option == "images" else "by_cameras"
    config.write_text(json.dumps({"dataset": {option: changed}}), encoding="utf-8")
    response = tool("editor_run", code="import lichtfeld as lf\n"
                    f"lf.load_config_file({str(config)!r})\nlf.reset_training()",
                    wait_for_completion=True, show_console=False)
    assert response["success"] and "Traceback" not in response["output"]["text"], response
    after = {c["name"]: c for c in tool("camera_list")["cameras"]}
    assert after.keys() == before.keys()
    assert all(c["uuid"] != before[name]["uuid"] for name, c in after.items())
    if option == "images":
        assert all(Path(c["image_path"]).parent == alternate for c in after.values())
    else:
        assert any(c["position"] != before[name]["position"] for name, c in after.items())

def test_large_dataset_start_honors_interactive_eval_stride(tmp_path, endpoint):
    def tool(name, **arguments):
        return _tool(endpoint, name, arguments)

    source = _dataset(tmp_path / "source", 60, camera_count=513)
    output = tmp_path / "output"
    assert tool("scene_load_dataset", path=source, min_track_length=0,
                output_path=str(output))["success"]
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=90000)
    tool("training_params_set", values={"strategy": "mrnf", "iterations": 1200, "max_cap": 2000,
                                       "enable_eval": True})
    response = tool("editor_run", code="import lichtfeld as lf\n"
                    "lf.dataset_params().test_every = 4",
                    wait_for_completion=True, show_console=False)
    assert response["success"] and "Traceback" not in response["output"]["text"], response
    tool("training_start")
    try:
        _wait(lambda: tool("training_get_state")["iteration"] > 8, timeout=60)
    finally:
        _stop_training(tool)
    log = (tmp_path / "app.log").read_text(encoding="utf-8", errors="replace")
    assert "Refreshed camera evaluation split: 384 train, 129 val images" in log
    assert "for 513 camera slots (384 train images)" in log
