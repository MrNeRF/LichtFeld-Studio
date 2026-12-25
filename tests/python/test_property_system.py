# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the RNA-style property system (optimization_params, panel prefix, etc.)."""

import pytest


@pytest.fixture(autouse=True)
def clear_property_callbacks(lf):
    """Keep process-global property subscriptions isolated per test."""
    yield
    lf._clear_property_callbacks()


class TestOptimizationParams:
    """Tests for lf.optimization_params() and property introspection."""

    def test_training_backend_alias_and_capabilities(self, lf):
        params = lf.optimization_params()
        original = params.gut
        try:
            params.raster_backend = "3dgut"
            assert params.gut is True
            assert params.get("raster_backend") == "3dgut"
            assert params.backend_capabilities == {
                "mcmc": "supported",
                "mrnf": "supported",
                "igs_plus": "unsupported",
                "undistort": "supported",
                "mip_filter": "unsupported",
                "depth_supervision": "supported",
                "normal_supervision": "supported",
                "masking": "supported",
                "segmentation": "supported",
                "background_modes": "supported",
                "exposure_correction": "supported",
                "bilateral_grid": "supported",
                "ppisp": "supported",
                "sparsity": "supported",
            }
            params.gut = False
            assert params.raster_backend == "3dgs"
            assert set(params.backend_capabilities.values()) == {"supported"}
            params.raster_backend = "3dgs"
            assert params.gut is False
            params.set("raster_backend", "3dgut")
            assert params.gut is True
            with pytest.raises(ValueError, match="Unknown training raster_backend"):
                params.raster_backend = "unknown"
            assert params.raster_backend == "3dgut"
            descriptors = {item["id"]: item for item in lf.training_backends()}
            assert set(descriptors) == {"3dgs", "3dgut"}
            assert descriptors["3dgs"]["label"] == "3DGS"
            assert descriptors["3dgs"]["viewer_backend"] == "3dgs"
            assert "EWA projection" in descriptors["3dgs"]["description"]
            assert descriptors["3dgut"]["viewer_backend"] == "3dgut"
            assert "Unscented Transform" in descriptors["3dgut"]["description"]
            assert "distorted camera models" in descriptors["3dgut"]["description"]
            assert descriptors["3dgut"]["capabilities"] == params.backend_capabilities
        finally:
            params.gut = original

    @pytest.mark.parametrize("value", [5, 1.5, True, None, [], {}, b"3dgs", "unknown"])
    def test_invalid_backend_set_preserves_selection(self, lf, value):
        params = lf.optimization_params()
        original = params.gut
        try:
            for backend in ("3dgs", "3dgut"):
                params.set("raster_backend", backend)
                # None is rejected by the existing binding before setter dispatch.
                error_type = TypeError if value is None else ValueError
                error_match = "incompatible function arguments" if value is None else "raster_backend"
                with pytest.raises(error_type, match=error_match):
                    params.set("raster_backend", value)
                assert params.raster_backend == backend
                assert params.gut is (backend == "3dgut")
        finally:
            params.gut = original

    def test_optimization_params_exists(self, lf):
        """optimization_params() function should be available."""
        assert hasattr(lf, "optimization_params")
        params = lf.optimization_params()
        assert params is not None

    def test_get_iterations(self, lf):
        """Should be able to read iterations property."""
        params = lf.optimization_params()
        iterations = params.iterations
        assert isinstance(iterations, int)
        assert iterations >= 0

    def test_get_learning_rates(self, lf):
        """Should be able to read learning rate properties."""
        params = lf.optimization_params()

        # All learning rates should be positive floats
        assert isinstance(params.means_lr, float)
        assert params.means_lr >= 0

        assert isinstance(params.shs_lr, float)
        assert params.shs_lr >= 0 or (
            params.strategy in {"mrnf", "mnrf", "lfs"} and params.shs_lr == -1.0
        )

        assert isinstance(params.opacity_lr, float)
        assert params.opacity_lr >= 0

        assert isinstance(params.scaling_lr, float)
        assert params.scaling_lr >= 0

        assert isinstance(params.rotation_lr, float)
        assert params.rotation_lr >= 0

    def test_get_boolean_properties(self, lf):
        """Should be able to read boolean properties."""
        params = lf.optimization_params()

        assert isinstance(params.headless, bool)
        assert isinstance(params.use_bilateral_grid, bool)
        assert isinstance(params.invert_masks, bool)
        assert isinstance(params.use_depth_loss, bool)
        assert isinstance(params.use_normal_loss, bool)
        assert isinstance(params.normal_auto_generate, bool)
        assert isinstance(params.random, bool)
        assert isinstance(params.enable_sparsity, bool)

    def test_eval_mask_properties_are_editable_and_absolute(
        self, lf, tmp_path, monkeypatch
    ):
        """Catches a missing binding or a relative path escaping into saved params."""
        mesh = tmp_path / "mask.obj"
        mesh.write_text("v 0 0 1\n", encoding="utf-8")
        params = lf.optimization_params()
        original_path = params.eval_mask
        original_report = params.eval_mask_report
        original_eval = params.enable_eval
        try:
            monkeypatch.chdir(tmp_path)
            # A mask is only valid with evaluation on.
            params.enable_eval = True
            params.eval_mask = "mask.obj"
            params.eval_mask_report = "inverted,mask"
            assert params.eval_mask == str(mesh.resolve())
            assert params.eval_mask_report == "inverted,mask"
            with pytest.raises(ValueError):
                params.eval_mask_report = "inverted,background"
            assert params.eval_mask_report == "inverted,mask"
        finally:
            params.eval_mask = original_path
            params.eval_mask_report = original_report
            params.enable_eval = original_eval

    def test_depth_loss_properties_are_editable(self, lf):
        """Depth loading/loss controls should be exposed through Python params."""
        params = lf.optimization_params()

        original_enabled = params.use_depth_loss
        original_mode = params.depth_loss_mode
        original_weight = params.depth_loss_weight

        try:
            params.use_depth_loss = True
            params.depth_loss_mode = "ssi-depth"
            params.depth_loss_weight = 3.25

            assert params.use_depth_loss is True
            assert params.depth_loss_mode == "ssi-depth"
            assert params.depth_loss_weight == pytest.approx(3.25)
        finally:
            params.use_depth_loss = original_enabled
            params.depth_loss_mode = original_mode
            params.depth_loss_weight = original_weight

    def test_normal_loss_properties_are_editable(self, lf):
        """Normal loading/loss controls should be exposed through Python params."""
        params = lf.optimization_params()

        original_enabled = params.use_normal_loss
        original_auto = params.normal_auto_generate
        original_weight = params.normal_loss_weight
        original_consistency = params.normal_consistency_weight
        original_flatten = params.normal_flatten_weight
        original_start = params.normal_start_fraction
        original_end = params.normal_end_fraction
        original_space = params.normal_loss_space

        try:
            params.use_normal_loss = True
            params.normal_auto_generate = False
            params.normal_loss_weight = 0.75
            params.normal_consistency_weight = 0.25
            params.normal_flatten_weight = 5.0
            params.normal_start_fraction = 0.3
            params.normal_end_fraction = 0.9
            params.normal_loss_space = "world"

            assert params.use_normal_loss is True
            assert params.normal_auto_generate is False
            assert params.normal_loss_weight == pytest.approx(0.75)
            assert params.normal_consistency_weight == pytest.approx(0.25)
            assert params.normal_flatten_weight == pytest.approx(5.0)
            assert params.normal_start_fraction == pytest.approx(0.3)
            assert params.normal_end_fraction == pytest.approx(0.9)
            assert params.normal_loss_space == "world"
        finally:
            params.use_normal_loss = original_enabled
            params.normal_auto_generate = original_auto
            params.normal_loss_weight = original_weight
            params.normal_consistency_weight = original_consistency
            params.normal_flatten_weight = original_flatten
            params.normal_start_fraction = original_start
            params.normal_end_fraction = original_end
            params.normal_loss_space = original_space

    def test_get_string_property(self, lf):
        """Should be able to read strategy string property."""
        params = lf.optimization_params()

        strategy = params.strategy
        assert isinstance(strategy, str)
        assert strategy in ("mcmc", "mrnf", "igs+")

    def test_registry_strategy_setter_switches_the_strategy_defaults(self, lf):
        """Generic registry writes must preserve strategy-slot semantics."""
        params = lf.optimization_params()

        try:
            params.set_strategy("mrnf")
            params.set("strategy", "igs+")

            assert params.strategy == "igs+"
            assert params.max_cap == 4_000_000
            assert params.means_lr == pytest.approx(1.6e-5)
            assert params.scaling_lr == pytest.approx(0.02)
        finally:
            params.set_strategy("mrnf")

    def test_exposure_correction_default_follows_strategy_switch(self, lf):
        params = lf.optimization_params()
        original_strategy = params.strategy
        original_values = {}
        try:
            for strategy in ("mcmc", "mrnf"):
                params.set_strategy(strategy)
                original_values[strategy] = params.use_exposure_correction

            params.set_strategy("mcmc")
            assert params.use_exposure_correction is False
            params.set_strategy("mrnf")
            assert params.use_exposure_correction is True
        finally:
            for strategy, value in original_values.items():
                params.set_strategy(strategy)
                params.use_exposure_correction = value
            params.set_strategy(original_strategy)

    def test_switching_to_igs_clears_stale_gut_from_its_preset(self, lf):
        """A hidden GUT value must not survive re-entering the IGS+ preset."""
        params = lf.optimization_params()
        original_strategy = params.strategy
        params.set_strategy("igs+")
        original_igs_gut = params.gut
        params.set_strategy("mrnf")
        original_mrnf_gut = params.gut

        try:
            params.set_strategy("igs+")
            params.gut = True
            params.set_strategy("mrnf")
            params.gut = False

            params.set_strategy("igs+")

            assert params.strategy == "igs+"
            assert params.gut is False
            assert params.validate() == ""
        finally:
            params.gut = original_igs_gut
            params.set_strategy("mrnf")
            params.gut = original_mrnf_gut
            params.set_strategy(original_strategy)

    def test_properties_list(self, lf):
        """properties() should return list of property info dicts."""
        params = lf.optimization_params()

        props = params.properties()
        assert isinstance(props, list)
        assert len(props) > 0

        # Each property is a dict with id, name, group, value
        prop_ids = [p["id"] for p in props]
        assert "iterations" in prop_ids
        assert "means_lr" in prop_ids
        assert "strategy" in prop_ids

    def test_prop_info_returns_dict(self, lf):
        """prop_info() should return metadata dict."""
        params = lf.optimization_params()

        info = params.prop_info("iterations")
        assert isinstance(info, dict)
        assert "id" in info
        assert "name" in info
        assert "type" in info
        assert "min" in info
        assert "max" in info
        assert "default" in info

    def test_prop_info_float(self, lf):
        """prop_info for float property should have correct metadata."""
        params = lf.optimization_params()

        info = params.prop_info("means_lr")
        assert info["type"] == "float"
        assert isinstance(info["min"], float)
        assert isinstance(info["max"], float)
        assert info["min"] <= info["max"]

    def test_prop_info_int(self, lf):
        """prop_info for int property should have correct metadata."""
        params = lf.optimization_params()

        info = params.prop_info("sh_degree")
        assert info["type"] == "int"
        assert isinstance(info["min"], int)
        assert isinstance(info["max"], int)

    def test_prop_info_readonly(self, lf):
        """prop_info should indicate readonly status."""
        params = lf.optimization_params()

        headless_info = params.prop_info("headless")
        assert "readonly" in headless_info
        assert headless_info["readonly"] is True

        means_lr_info = params.prop_info("means_lr")
        assert means_lr_info["readonly"] is False

    def test_prop_info_live_update(self, lf):
        """prop_info should indicate live_update status for learning rates."""
        params = lf.optimization_params()

        info = params.prop_info("means_lr")
        assert "live_update" in info
        assert info["live_update"] is True

    def test_cropbox_lr_scale_property(self, lf):
        """Crop-box damping should be exposed as a live bounded float."""
        params = lf.optimization_params()
        info = params.prop_info("cropbox_lr_scale")

        assert info["name"] == "Rejected splat LR scale"
        assert info["type"] == "float"
        assert info["min"] == pytest.approx(0.0)
        assert info["max"] == pytest.approx(1.0)
        assert info["default"] == pytest.approx(0.1)
        assert info["live_update"] is True

        original = params.cropbox_lr_scale
        try:
            params.cropbox_lr_scale = 0.25
            assert params.cropbox_lr_scale == pytest.approx(0.25)
        finally:
            params.cropbox_lr_scale = original

    def test_cropbox_loss_weight_property(self, lf):
        """Crop-box loss weighting should be exposed as a live bounded float."""
        params = lf.optimization_params()
        info = params.prop_info("cropbox_loss_weight")

        assert info["name"] == "Outside ROI loss weight"
        assert info["type"] == "float"
        assert info["min"] == pytest.approx(0.0)
        assert info["max"] == pytest.approx(1.0)
        assert info["default"] == pytest.approx(0.1)
        assert info["live_update"] is True

        original = params.cropbox_loss_weight
        try:
            params.cropbox_loss_weight = 0.4
            assert params.cropbox_loss_weight == pytest.approx(0.4)
        finally:
            params.cropbox_loss_weight = original

    def test_prop_info_needs_restart(self, lf):
        """prop_info should indicate needs_restart for certain properties."""
        params = lf.optimization_params()

        info = params.prop_info("use_bilateral_grid")
        assert "needs_restart" in info
        assert info["needs_restart"] is True

        strategy_info = params.prop_info("strategy")
        assert strategy_info["needs_restart"] is True

    def test_mask_preprocessing_properties_need_restart(self, lf):
        """Mask preprocessing is frozen while a loader runs; direct setters share set()."""
        params = lf.optimization_params()
        for prop in ("mask_mode", "invert_masks", "mask_threshold", "use_alpha_as_mask"):
            assert params.prop_info(prop)["needs_restart"] is True

        original = params.invert_masks
        try:
            params.invert_masks = not original
            assert params.invert_masks is (not original)
        finally:
            params.invert_masks = original

    def test_unknown_property_raises(self, lf):
        """Accessing unknown property should raise RuntimeError."""
        params = lf.optimization_params()

        with pytest.raises(RuntimeError, match="Unknown property"):
            params.prop_info("nonexistent_property_xyz")

    def test_set_and_get_property(self, lf):
        """Should be able to set and get property values."""
        params = lf.optimization_params()

        # Save original
        original = params.means_lr

        # Modify
        params.means_lr = 0.0001
        assert abs(params.means_lr - 0.0001) < 1e-7

        # Restore (optional, since params is not persisted)
        params.means_lr = original

    def test_set_readonly_raises(self, lf):
        """Setting readonly property should raise."""
        params = lf.optimization_params()

        with pytest.raises(AttributeError):
            params.headless = True

    def test_reset_readonly_raises(self, lf):
        """Resetting readonly property should match set() semantics."""
        params = lf.optimization_params()

        with pytest.raises(RuntimeError, match="read-only"):
            params.reset("headless")

    def test_apply_step_scaling_updates_mrnf_growth_horizon(self, lf):
        """apply_step_scaling() should scale MRNF's grow_until_iter alongside stop_refine."""
        params = lf.optimization_params()

        original = {
            "steps_scaler": params.steps_scaler,
            "iterations": params.iterations,
            "start_refine": params.start_refine,
            "stop_refine": params.stop_refine,
            "reset_every": params.reset_every,
            "refine_every": params.refine_every,
            "sh_degree_interval": params.sh_degree_interval,
            "grow_until_iter": params.grow_until_iter,
        }

        try:
            params.steps_scaler = 1.0
            params.iterations = 30_000
            params.set("start_refine", 500)
            params.set("stop_refine", 15_000)
            params.set("reset_every", 3_000)
            params.set("refine_every", 100)
            params.set("sh_degree_interval", 1_000)
            params.set("grow_until_iter", 15_000)

            params.apply_step_scaling(2.0)

            assert params.steps_scaler == pytest.approx(2.0)
            assert params.iterations == 60_000
            assert params.stop_refine == 30_000
            assert params.grow_until_iter == 30_000
        finally:
            params.steps_scaler = original["steps_scaler"]
            params.iterations = original["iterations"]
            params.set("start_refine", original["start_refine"])
            params.set("stop_refine", original["stop_refine"])
            params.set("reset_every", original["reset_every"])
            params.set("refine_every", original["refine_every"])
            params.set("sh_degree_interval", original["sh_degree_interval"])
            params.set("grow_until_iter", original["grow_until_iter"])


class TestPanelRegistry:
    """Tests for panel registration and lifecycle."""

    def test_register_unregister(self, lf):
        """Basic register/unregister cycle."""

        class SimplePanel(lf.ui.Panel):
            id = "tests.simple_panel"
            label = "Simple"
            space = lf.ui.PanelSpace.MAIN_PANEL_TAB

            def draw(self, layout):
                pass

        lf.register_class(SimplePanel)
        info = lf.ui.get_panel("tests.simple_panel")
        assert info is not None
        assert info.label == "Simple"
        lf.unregister_class(SimplePanel)
        assert lf.ui.get_panel("tests.simple_panel") is None
        lf.unregister_class(SimplePanel)

    def test_duplicate_register_updates(self, lf):
        """Re-registering a panel with same label should update it."""

        class UpdatePanel(lf.ui.Panel):
            id = "tests.update_panel"
            label = "Updatable"
            space = lf.ui.PanelSpace.SIDE_PANEL

            def draw(self, layout):
                layout.label("Version 1")

        lf.register_class(UpdatePanel)

        # Re-register with updated draw
        class UpdatePanel(lf.ui.Panel):
            id = "tests.update_panel"
            label = "Updatable"
            space = lf.ui.PanelSpace.SIDE_PANEL

            def draw(self, layout):
                layout.label("Version 2")

        lf.register_class(UpdatePanel)
        try:
            info = lf.ui.get_panel("tests.update_panel")
            assert info is not None
            assert info.label == "Updatable"
        finally:
            lf.unregister_class(UpdatePanel)

    def test_typed_panel_attributes_register(self, lf):
        class TypedPanel(lf.ui.Panel):
            id = "tests.typed_panel"
            label = "Typed"
            space = lf.ui.PanelSpace.MAIN_PANEL_TAB
            options = {lf.ui.PanelOption.HIDE_HEADER}
            poll_dependencies = {
                lf.ui.PollDependency.SCENE,
                lf.ui.PollDependency.SELECTION,
            }

            def draw(self, layout):
                del layout

        lf.register_class(TypedPanel)
        try:
            info = lf.ui.get_panel("tests.typed_panel")
            assert info is not None
            assert info.id == "tests.typed_panel"
            assert info.label == "Typed"
            assert info.space == lf.ui.PanelSpace.MAIN_PANEL_TAB
            assert info.options == {lf.ui.PanelOption.HIDE_HEADER}
            assert info.poll_dependencies == {
                lf.ui.PollDependency.SCENE,
                lf.ui.PollDependency.SELECTION,
            }
            tabs = lf.ui.get_main_panel_tabs()
            assert any(tab.id == "tests.typed_panel" for tab in tabs)
        finally:
            lf.unregister_class(TypedPanel)

    def test_missing_label_falls_back_to_panel_id(self, lf):
        class NoLabelPanel(lf.ui.Panel):
            id = "tests.no_label_panel"
            space = lf.ui.PanelSpace.MAIN_PANEL_TAB

            def draw(self, layout):
                del layout

        lf.register_class(NoLabelPanel)
        try:
            info = lf.ui.get_panel("tests.no_label_panel")
            assert info is not None
            assert info.id == "tests.no_label_panel"
            assert info.label == "tests.no_label_panel"
        finally:
            lf.unregister_class(NoLabelPanel)

    def test_invalid_panel_space_raises(self, lf):
        class InvalidSpacePanel(lf.ui.Panel):
            label = "Bad"
            space = "FLOATING"

            def draw(self, layout):
                del layout

        with pytest.raises(TypeError, match="space"):
            lf.register_class(InvalidSpacePanel)

    def test_string_height_mode_is_rejected(self, lf):
        class InvalidHeightModePanel(lf.ui.Panel):
            label = "Bad Height"
            height_mode = "content"

            def draw(self, layout):
                del layout

        with pytest.raises(TypeError, match="height_mode"):
            lf.register_class(InvalidHeightModePanel)

    def test_parent_space_conflict_raises(self, lf):
        class EmbeddedPanel(lf.ui.Panel):
            label = "Embedded"
            parent = "lfs.rendering"
            space = lf.ui.PanelSpace.FLOATING

            def draw(self, layout):
                del layout

        with pytest.raises(ValueError, match="parent"):
            lf.register_class(EmbeddedPanel)

    def test_removed_legacy_panel_fields_raise(self, lf):
        class LegacyIdPanel(lf.ui.Panel):
            idname = "tests.legacy"
            label = "Legacy"

            def draw(self, layout):
                del layout

        with pytest.raises(AttributeError, match="idname"):
            lf.register_class(LegacyIdPanel)

        class LegacyDepsPanel(lf.ui.Panel):
            label = "Legacy Deps"
            poll_deps = {lf.ui.PollDependency.SCENE}

            def draw(self, layout):
                del layout

        with pytest.raises(AttributeError, match="poll_deps"):
            lf.register_class(LegacyDepsPanel)


class TestPropertyCallbacks:
    """Tests for property change callbacks."""

    def test_on_property_change_function(self, lf):
        """on_property_change() should register a callback."""
        callback_called = []

        def on_lr_change(old_val, new_val):
            callback_called.append((old_val, new_val))

        # Register callback - returns subscription ID
        sub_id = lf.on_property_change("optimization.means_lr", on_lr_change)
        assert isinstance(sub_id, int)
        assert sub_id > 0

        # Trigger change
        params = lf.optimization_params()
        old = params.means_lr
        new = old * 0.5 if old else 0.00001
        params.means_lr = new

        assert callback_called
        assert callback_called[0][0] == pytest.approx(old)
        assert callback_called[0][1] == pytest.approx(new)

        params.means_lr = old

        # Cleanup
        lf.unsubscribe_property_change(sub_id)

    def test_property_callback_decorator(self, lf):
        """@property_callback decorator should work."""
        callback_called = []

        @lf.property_callback("optimization.means_lr")
        def on_lr_change(old_val, new_val):
            callback_called.append((old_val, new_val))

        # The decorator registers the callback
        # Trigger change
        params = lf.optimization_params()
        old = params.means_lr
        new = old * 0.5 if old else 0.00001
        params.means_lr = new

        assert callback_called
        assert callback_called[0][0] == pytest.approx(old)
        assert callback_called[0][1] == pytest.approx(new)

        params.means_lr = old

        # Note: decorator doesn't provide a way to unsubscribe
        # The callback will be cleaned up when the module is unloaded
        # This is a known limitation of the decorator pattern

    def test_unsubscribe_by_id(self, lf):
        """Unsubscribe by subscription ID should work."""

        def callback(old_val, new_val):
            pass

        # Subscribe
        sub_id = lf.on_property_change("optimization.means_lr", callback)
        assert isinstance(sub_id, int)

        # Unsubscribe by ID
        lf.unsubscribe_property_change(sub_id)

    def test_every_attribute_write_notifies_subscribers(self, lf):
        """The training panel follows script writes such as params.pose_opt = True only
        through on_property_change, so every writable attribute must notify."""
        params = lf.optimization_params()
        cls = type(params)
        checked = []
        silent = []
        for prop in params.properties():
            prop_id = prop["id"]
            attr = getattr(cls, prop_id, None)
            info = params.prop_info(prop_id)
            if not isinstance(attr, property) or attr.fset is None or info["readonly"]:
                continue
            old = getattr(params, prop_id)
            if info["type"] == "bool":
                new = not old
            elif info["type"] == "enum" and not isinstance(old, str):
                values = [item["value"] for item in info["items"] if item["value"] != old.value]
                new = type(old)(values[0])
            elif info["type"] in {"int", "size_t", "float"}:
                step = info.get("step") or 1
                new = old + step if old + step <= info.get("max", old + step) else old - step
                new = type(old)(new)
            else:
                continue
            seen = []
            sub_id = lf.on_property_change(
                f"optimization.{prop_id}", lambda old_val, new_val: seen.append(new_val)
            )
            try:
                setattr(params, prop_id, new)
            except (ValueError, RuntimeError):
                continue  # rejected by validation: nothing changed
            finally:
                lf.unsubscribe_property_change(sub_id)
            if getattr(params, prop_id) != old:
                checked.append(prop_id)
                if not seen:
                    silent.append(prop_id)
            setattr(params, prop_id, old)

        assert "pose_opt" in checked
        assert not silent, f"attribute writes without a change notification: {silent}"


class TestUILayout:
    """Tests for PyUILayout methods (without an active panel draw context)."""

    # Note: These tests cannot actually call layout methods since they
    # require an active im-mode / panel draw context. We can only test that
    # the bindings exist.

    def test_layout_class_exists(self, lf):
        """UILayout class should exist in ui submodule."""
        assert hasattr(lf.ui, "UILayout")
        # Can't instantiate directly without an active panel draw context


@pytest.mark.parametrize("prop, expected", [
    ("raster_backend", "3dgs"),
    ("mesh_shadow_resolution", "2048"),
    ("grid_plane", "1"),
])
def test_render_label_defaults_match_native_enum_descriptors(lf, prop, expected):
    settings = lf.get_render_settings()
    if settings is None:
        pytest.skip("Requires a rendering context")
    info = settings.prop_info(prop)
    descriptor = settings.get_all_properties()[prop]
    assert info["default_identifier"] == info["builtin_default"] == descriptor.default == expected
