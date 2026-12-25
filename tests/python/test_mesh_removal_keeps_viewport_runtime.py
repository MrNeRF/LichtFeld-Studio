# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Removing a mesh or splat leaves the other visible in the viewport."""

import pytest

from runtime_test_app import isolated_app
from test_api_camera_project_runtime import _editor
from test_render_on_demand_idle import _tool
from viewer_mesh_test_support import MESH_CODE, background_splats, viewport_image

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.mark.parametrize("duplicate", [False, True])
def test_removing_only_mesh_keeps_splats_visible(tmp_path, duplicate):
    model = tmp_path / "generated.ply"
    background_splats(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, "import lichtfeld as lf\n"
                          "lf.set_node_visualizer_world_transform('generated', "
                          "[1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.], "
                          "record_history=False)")
        # Mesh preparation may run on the editor worker, but the live scene
        # and its undo history must not change during a viewer callback.
        _editor(endpoint, """import threading
busy = threading.Event()
finished = threading.Event()
observed = []
def inspect_nodes():
    busy.set()
    finished.wait(.25)
    observed.append(any(n.name == 'QA_mesh' for n in lf.get_scene().get_nodes()))

lf.ui.schedule_on_ui_thread(inspect_nodes)
assert busy.wait(5)
""" + MESH_CODE + """
finished.set()
assert observed == [False], "Mesh was inserted while the viewer was busy"
assert lf.get_scene().get_node("QA_mesh").id == node
""")
        _tool(endpoint, "render_settings_set", {
            "show_grid": False, "show_coord_axes": False, "show_pivot": False,
            "render_scale": 1., "raster_backend": "3dgs",
        })
        _tool(endpoint, "camera_set_view", {
            "eye": [0., 0., 6.], "target": [0., 0., 0.], "up": [0., 1., 0.],
        })
        if duplicate:
            _editor(endpoint, """scene = lf.get_scene()
src = next(node.splat_data() for node in scene.get_nodes() if node.name == 'generated')
added = scene.add_splat('copy', src.means_raw, src.sh0_raw, src.shN_raw,
                        src.scaling_raw, src.rotation_raw, src.opacity_raw,
                        sh_degree=src.max_sh_degree, scene_scale=src.scene_scale)
assert added >= 0""")
        before = viewport_image(endpoint, tmp_path, "before-removal", require_green=False)
        _editor(endpoint, "lf.get_scene().remove_node('QA_mesh')")
        after = viewport_image(endpoint, tmp_path, "after-removal", require_green=False)

    before_core = before.crop((80, 160, before.width - 35, before.height - 50))
    after_core = after.crop((80, 160, after.width - 35, after.height - 50))
    assert max(before_core.getextrema()[channel][1] for channel in range(3)) > 50
    assert max(after_core.getextrema()[channel][1] for channel in range(3)) > 50


@pytest.mark.parametrize("module_api", [False, True], ids=["scene", "module"])
def test_removing_last_splat_after_capture_keeps_mesh_visible(tmp_path, module_api):
    from test_mesh_split_depth_runtime import MESH, _front_splats, _green, _red

    model = tmp_path / "front.ply"
    _front_splats(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, MESH)
        _editor(endpoint, f"""import threading
lf.set_camera((0., 0., 6.), (0., 0., 0.))
s = lf.get_render_settings()
s.raster_backend = "3dgs"
s.show_grid = False
scene = lf.get_scene()
module_api = {module_api}
remove = lf.remove_node if module_api else scene.remove_node
front = scene.get_node("front")
original = front.uuid
front.locked = True

# Hold a viewer callback open while the editor requests removal. Even a
# rejected removal must wait for the viewer to finish using the scene.
busy = threading.Event()
returned = threading.Event()
overlap = []
def use_scene():
    busy.set()
    overlap.append(returned.wait(0.25))

lf.ui.schedule_on_ui_thread(use_scene)
assert busy.wait(5)
try:
    remove("front")
except RuntimeError as error:
    assert not module_api and "locked" in str(error), error
else:
    assert module_api, "Scene.remove_node did not report the locked splat"
finally:
    returned.set()
assert overlap == [False], "Removal ran concurrently with the viewer"
assert scene.get_node("front").uuid == original
front.locked = False""")

        def center(name):
            image = viewport_image(endpoint, tmp_path, name, require_green=False)
            return image.getpixel((image.width // 2, image.height // 2))

        assert _red(center("occluded"))
        # An export can leave a viewport redraw pending when the script resumes.
        path = tmp_path / "mixed.png"
        _editor(endpoint, f"""lf.export_viewport_image({str(path)!r}, width=600, height=720)
remove("front")
assert [n.name for n in scene.get_nodes()] == ["QA_occlusion_mesh"]""")
        assert _green(center("uncovered"))
        _editor(endpoint, """assert lf.undo.undo()
assert scene.get_node("front").uuid == original""")
        assert _red(center("restored"))
