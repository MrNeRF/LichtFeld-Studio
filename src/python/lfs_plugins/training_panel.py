# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Training Panel - RmlUI with native data binding."""

import html as html_lib
import os
import threading
import time

import lichtfeld as lf

from . import rml_widgets as w
from .default_reset import LabelDefaultReset, values_match
from . import property_view
from .panels import panel_class
from .property_view import parse_number as _parse_num
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .training_confirm import (
    _invoke_project_save_as,
    _project_has_path,
    _save_titled_project,
    _schedule_once_project_bound,
    confirm_discard_work_then,
)
from .types import Panel
from .ui import RuntimeState, PanelStateBinding
from .utils import refresh_scene_sidecars

__lfs_panel_classes__ = ["TrainingPanel"]
__lfs_panel_ids__ = ["lfs.training"]

def tr(key):
    result = lf.ui.tr(key)
    return result if result else key


def tr_fallback(key, fallback):
    result = lf.ui.tr(key)
    return result if result and result != key else fallback


def _green_infill_mesh_available(params):
    """Whether a mesh exists for the green infill of an evaluation."""
    if params.noise_infill_mesh:
        return True
    return bool(params.eval_mask) and not params.eval_mask.startswith(
        ("bbox:", "masks:", "depth:", "points", "splat:", "cropbox")
    )


def _green_infill_option_visible(params):
    """An enabled option stays visible so it can be turned off once its mesh is gone."""
    return params.enable_eval and (params.eval_green_infill or _green_infill_mesh_available(params))


def _eval_mask_display(params):
    if not (params and params.has_params() and params.eval_mask):
        return tr("training.value.none")
    if params.eval_mask == "cropbox":
        return tr("training.value.crop_box")
    if params.eval_mask.startswith("bbox:"):
        return params.eval_mask
    if params.eval_mask.startswith("masks:"):
        return tr("training.value.mask_folder").format(os.path.basename(params.eval_mask[len("masks:"):].rstrip("/\\")))
    return os.path.basename(params.eval_mask)


EVAL_PIXEL_SETS = ("mask", "unmasked", "inverted")


def _eval_report_sets(params):
    """The pixel sets eval_mask_report lists, headline first; the mask alone for an empty list."""
    if not (params and params.has_params() and params.eval_mask_report):
        return ["mask"]
    return [entry.strip() for entry in params.eval_mask_report.split(",")]


def _eval_report_value(headline, also_scored):
    sets = [headline] + [s for s in EVAL_PIXEL_SETS if s != headline and s in also_scored]
    return "" if sets == ["mask"] else ",".join(sets)


class IterationRateTracker:
    WINDOW_SECONDS = 5.0

    def __init__(self):
        self.samples = []

    def add_sample(self, iteration):
        now = time.monotonic()
        self.samples.append((iteration, now))
        self.samples = [
            (i, t) for i, t in self.samples if now - t <= self.WINDOW_SECONDS
        ]

    def get_rate(self):
        if len(self.samples) < 2:
            return 0.0
        oldest = self.samples[0]
        newest = self.samples[-1]
        iter_diff = newest[0] - oldest[0]
        time_diff = newest[1] - oldest[1]
        return iter_diff / time_diff if time_diff > 0 else 0.0

    def clear(self):
        self.samples = []


_rate_tracker = IterationRateTracker()


def _compact_count(count):
    for limit, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if count >= limit:
            return f"{count / limit:.1f}{suffix}"
    return str(count)


def _is_mrnf_strategy(strategy):
    return property_view.canonical_strategy_name(strategy) == "mrnf"


def _trainer_run_is_finished():
    return RuntimeState.trainer_state.value in ("completed", "stopped", "error")


def _training_session_state():
    getter = getattr(lf, "project_training_session_state", None)
    if getter is None:
        return {}
    try:
        state = getter()
    except Exception:
        return {}
    return state if isinstance(state, dict) else {}


def _restore_stored_session_then_start():
    session = _training_session_state()
    if session.get("restoring"):
        return True
    if not session.get("available") or session.get("hydrated"):
        return False
    restore = getattr(lf, "restore_training_session", None)
    if not callable(restore):
        return False
    restore(True)
    return True


def _presents_stored_session(session):
    """Without a live trainer, an un-hydrated stored session owns the counters."""
    return bool(
        not RuntimeState.has_trainer.value
        and session.get("available")
        and not session.get("hydrated")
    )


def _display_iteration(session):
    """One owner supplies the counters: a live trainer, including zero after Reset,
    or else the stored session, without runtime fallback."""
    if _presents_stored_session(session):
        return int(session.get("iteration") or 0)
    return RuntimeState.iteration.value


def _display_max_iterations(session):
    if _presents_stored_session(session):
        return int(session.get("max_iterations") or 0)
    return RuntimeState.max_iterations.value


DEPTH_LOSS_MODE_VALUES = ("ssi", "ssi-disparity", "ssi-depth", "metric")
DEFAULT_DEPTH_LOSS_MODE = "ssi"
TRAINING_PROFILE_VALUES = ("sfm", "lidar")
DEFAULT_TRAINING_PROFILE = "sfm"
DEFAULT_TRAINING_SCHEDULE = "fast"


def _training_profile_or_default(profile):
    value = str(profile or "").strip().lower()
    if value in ("lidar", "lidar-flat", "lidar_flat", "tersus"):
        return "lidar"
    if value in ("sfm", "default", "standard", ""):
        return "sfm"
    return DEFAULT_TRAINING_PROFILE


def _supports_training_schedule(params):
    """Whether these settings can train on either schedule."""
    return bool(params is not None and params.has_params() and params.supports_training_schedule)


def _depth_loss_mode_or_default(mode):
    mode = str(mode or "")
    return mode if mode in DEPTH_LOSS_MODE_VALUES else DEFAULT_DEPTH_LOSS_MODE


STRATEGY_LABEL_KEYS = {
    "mcmc": "training.options.strategy.mcmc",
    "mrnf": "training.options.strategy.mrnf",
    "mnrf": "training.options.strategy.mrnf",
    "lfs": "training.options.strategy.mrnf",
    "igs+": "training.options.strategy.igs_plus",
}

BACKEND_CONFLICT_FEATURE_LABEL_KEYS = {
    "igs_plus": "training.options.strategy.igs_plus",
    "mip_filter": "training_params.mip_filter",
    "depth_supervision": "training_params.use_depth_loss",
    "normal_supervision": "training_params.use_normal_loss",
}


def _localized_backend_conflict_message(
    conflict,
    *,
    backend="3DGUT",
    fallback_backend="3DGS",
    feature_fallback="",
):
    label_key = BACKEND_CONFLICT_FEATURE_LABEL_KEYS.get(str(conflict), "")
    feature = (
        tr(label_key).rstrip(" \t\r\n:：")
        if label_key
        else str(feature_fallback or conflict)
    )
    return (
        tr("training.backend_conflict.message")
        .replace("{backend}", str(backend))
        .replace("{feature}", feature)
        .replace("{fallback_backend}", str(fallback_backend))
    )

DATASET_BOOL_PROPS = ["use_cpu_cache", "use_16bit_color"]
DATASET_SLIDER_PROPS = ["sharpen_amount", "sharpen_radius", "sharpen_threshold"]
SHARPEN_KERNELS = ("usm", "laplacian4", "laplacian8")

def _display_ppisp_activation_step(params):
    if params is None or not params.has_params():
        return 0
    return int(params.resolved_ppisp_activation_step)


SLIDER_PROPS = ["lambda_dssim", "init_opacity"]

SCRUB_FIELD_DEFS = {
    "lambda_dssim": ScrubFieldSpec(0.0, 1.0, 0.01, "%.3f"),
    "init_opacity": ScrubFieldSpec(0.01, 1.0, 0.01, "%.3f"),
    "sharpen_amount": ScrubFieldSpec(0.0, 5.0, 0.05, "%.2f"),
    "sharpen_radius": ScrubFieldSpec(0.3, 10.0, 0.1, "%.1f"),
    "sharpen_threshold": ScrubFieldSpec(0.0, 1.0, 0.005, "%.3f"),
}

RENDER_SYNC = {
    "gut": "gut",
    "mip_filter": "mip_filter",
    "ppisp": "apply_appearance_correction",
}

SECTIONS = [
    "basic_params",
    "advanced_params",
    "dataset",
    "appearance",
    "refinement",
    "learning_rates",
    "losses",
    "init",
    "evaluation",
    "save_steps",
    "advanced_registry",
]

INITIALLY_COLLAPSED = {
    "advanced_params",
    "advanced_registry",
    "dataset",
    "appearance",
    "refinement",
    "learning_rates",
    "losses",
    "init",
    "evaluation",
    "save_steps",
}


BG_COLOR_CHANNELS = (
    ("bg_color_r", 0),
    ("bg_color_g", 1),
    ("bg_color_b", 2),
)
BG_COLOR_CHANNEL_INDEX = dict(BG_COLOR_CHANNELS)
BG_COLOR_HEX_KEY = "bg_color_hex"
BG_COLOR_TEXT_KEYS = tuple(key for key, _index in BG_COLOR_CHANNELS) + (
    BG_COLOR_HEX_KEY,
)


@panel_class("training")
class TrainingPanel(Panel):
    id = "lfs.training"
    label = "window.training"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 20
    template = "rmlui/training.rml"
    height_mode = lf.ui.PanelHeightMode.FILL
    update_policy = "dirty"

    def __init__(self):
        self._pv_bindings = ()
        self._pv_binding_by_prop = {}
        self._pv_search_query = ""
        self._pv_publish_pending = []
        self._pv_publish_pending_ids = set()
        self._pv_publish_scheduled = False
        self._handle = None
        self._project_saved_time = 0.0
        self._new_save_step = 7000
        self._last_state = ""
        self._last_session = None
        self._last_save_steps = None
        self._color_edit_prop = None
        self._picker_click_handled = False
        self._init_mesh_checked_path = ""
        self._init_is_mesh = False
        self._collapsed = set(INITIALLY_COLLAPSED)
        self._last_iteration = -1
        self._last_num_gaussians = -1
        self._densify_vram = None
        self._densify_vram_key = None
        self._last_progress_frac = -1.0
        self._last_bg_color = None
        self._doc = None
        self._popup_el = None
        self._loss_graph_el = None
        self._step_repeat_prop = None
        self._step_repeat_dir = 0
        self._step_repeat_start = 0.0
        self._step_repeat_last = 0.0
        self._text_bufs = {}
        self._ppisp_activation_step_edited = False
        self._ppisp_activation_step_focus_text = None
        self._last_project_saved_visible = False
        self._last_loss_signature = None
        self._psnr_graph_el = None
        self._last_psnr_signature = None
        self._progress_value = "0"
        self._loss_label = ""
        self._loss_tick_max = ""
        self._loss_tick_mid = ""
        self._loss_tick_min = ""
        self._psnr_label = ""
        self._psnr_tick_max = ""
        self._psnr_tick_mid = ""
        self._psnr_tick_min = ""
        self._last_language_generation = -1
        self._last_toolbar_fit_key = None
        self._last_saving_model = False
        self._last_scene_generation = -1
        self._last_camera_masks_sig = None
        self._last_camera_masks_gate = None
        self._camera_masks_revision = 0
        self._cached_camera_groups_key = None
        self._cached_camera_groups = []
        self._camera_masks_error = ""
        self._reactive_binding = PanelStateBinding()
        self._param_subscriptions = []
        self._params_subscription_generation = 0
        self._params_changed = set()
        self._params_refresh_pending = False
        self._deferred_update_pending = False
        self._deferred_update_deadline = None
        self._deferred_update_generation = 0
        self._escape_revert = w.EscapeRevertController()
        self._default_reset = LabelDefaultReset(self._reset_default, self._apply_reset)
        self._scrub_fields = ScrubFieldController(
            SCRUB_FIELD_DEFS,
            self._get_scrub_value,
            self._set_scrub_value,
        )

    def capture_chrome(self):
        params = lf.optimization_params()
        auto_locked = bool(
            params.auto_schedule_locked
            if params and params.has_params()
            else True
        )
        return {
            "expanded": sorted(set(SECTIONS) - self._collapsed),
            "property_search": self._pv_search_query,
            "steps_scaling_lock": auto_locked,
        }

    def apply_chrome(self, payload):
        self._collapsed = set(INITIALLY_COLLAPSED)
        self._pv_search_query = ""
        auto_locked = True
        if not isinstance(payload, dict):
            self._restore_auto_scale_steps_locked(auto_locked)
            if self._handle:
                self._handle.dirty_all()
            return
        expanded = payload.get("expanded")
        if isinstance(expanded, (list, tuple)):
            self._collapsed = set(INITIALLY_COLLAPSED) - {str(name) for name in expanded}
        search = payload.get("property_search")
        if isinstance(search, str):
            self._pv_search_query = search
        if "steps_scaling_lock" in payload:
            auto_locked = bool(payload.get("steps_scaling_lock"))
        self._restore_auto_scale_steps_locked(auto_locked)
        if self._handle:
            self._handle.dirty_all()

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("training")
        if model is None:
            return

        p = lf.optimization_params
        d = lf.dataset_params

        self._bind_labels(model)
        self._bind_property_search(model)
        self._bind_visibility(model, p, d)
        self._bind_disabled(model, p)
        self._bind_dataset_bools(model, d)
        self._bind_backend_and_appearance(model)
        self._bind_select_props(model, p, d)
        self._bind_text_props(model, p)
        self._bind_bespoke_num_props(model, p, d)
        self._bind_slider_props(model, p, d)
        self._bind_color(model, p)
        self._bind_status(model, p)
        self._bind_display(model, p, d)
        self._pv_bindings = property_view.bind_sections(
            model,
            p,
            self._text_bufs,
            publisher=self._queue_pv_publish,
            value_setter=self._set_property_view_value,
            search_accessor=lambda: self._pv_search_query,
            visibility_predicate=self._property_view_condition_visible,
            bespoke_predicate=self._bespoke_section_visible,
        )
        self._pv_binding_by_prop = {
            row["id"]: binding
            for binding in self._pv_bindings
            for row in binding.rows
        }
        self._bind_events(model)
        self._handle = model.get_handle()
        self._handle.update_record_list("training_backend_options", [
            {"id": item["id"], "label": item["label"]}
            for item in lf.training_backends()
        ])
        for binding in self._pv_bindings:
            binding.attach_handle(self._handle)

        params = lf.optimization_params()
        if params and params.has_params() and params.enable_eval:
            self._add_save_steps_to_eval_steps(params)

    def _bind_labels(self, model):
        model.bind_func(
            "label_no_trainer", lambda: tr("training_panel.no_trainer_loaded")
        )
        model.bind_func(
            "label_no_params", lambda: tr("training_panel.parameters_unavailable")
        )
        model.bind_func("label_reset", lambda: tr("training_panel.reset"))
        model.bind_func("label_open_capture_frame", lambda: tr("training_panel.open_capture_frame"))
        model.bind_func(
            "label_start_training", lambda: tr("training_panel.start_training")
        )
        model.bind_func("label_clear", lambda: tr("training_panel.clear"))
        model.bind_func("label_pause", lambda: tr("training_panel.pause"))
        model.bind_func("label_resume", lambda: tr("training_panel.resume"))
        model.bind_func("label_toolbar_start", lambda: tr("training.action_start"))
        model.bind_func("label_toolbar_edit", lambda: tr("common.edit"))
        model.bind_func("label_toolbar_reset", lambda: tr("common.reset"))
        model.bind_func("label_toolbar_stop", lambda: tr("training.action_stop"))
        model.bind_func("label_toolbar_save", lambda: tr("training.action_save"))
        model.bind_func("label_stop", lambda: tr("training_panel.stop"))
        model.bind_func("label_temporal_edit_unavailable", lambda: tr("training_panel.temporal_edit_unavailable"))
        model.bind_func("label_cancel_preparation", lambda: tr("common.cancel"))
        model.bind_func(
            "label_project_saved", lambda: tr("training_panel.project_saved")
        )
        model.bind_func(
            "label_training_profile",
            lambda: tr_fallback("training_params.training_profile", "Profile:"),
        )
        model.bind_func(
            "label_training_profile_sfm",
            lambda: tr_fallback("training.options.training_profile.sfm", "SfM"),
        )
        model.bind_func(
            "label_training_profile_lidar",
            lambda: tr_fallback("training.options.training_profile.lidar", "LiDAR"),
        )
        model.bind_func(
            "label_training_schedule",
            lambda: tr_fallback("training_params.training_schedule", "Schedule:"),
        )
        model.bind_func(
            "label_training_schedule_fast",
            lambda: tr_fallback("training.options.training_schedule.fast", "Fast"),
        )
        model.bind_func(
            "label_training_schedule_linear",
            lambda: tr_fallback("training.options.training_schedule.linear", "Linear"),
        )
        model.bind_func("label_strategy", lambda: tr("training_params.strategy"))
        model.bind_func(
            "label_strategy_mrnf", lambda: tr("training.options.strategy.mrnf")
        )
        model.bind_func(
            "label_strategy_igs_plus",
            lambda: tr("training.options.strategy.igs_plus"),
        )
        model.bind_func(
            "label_strategy_mcmc", lambda: tr("training.options.strategy.mcmc")
        )
        model.bind_func("label_sh_degree", lambda: tr("training_params.sh_degree"))
        model.bind_func(
            "label_depth_loss_mode", lambda: tr("training_params.depth_loss_mode")
        )
        model.bind_func(
            "label_depth_loss_ssi", lambda: tr("training.options.depth_loss.ssi")
        )
        model.bind_func(
            "label_depth_loss_ssi_disparity",
            lambda: tr("training.options.depth_loss.ssi_disparity"),
        )
        model.bind_func(
            "label_depth_loss_ssi_depth",
            lambda: tr("training.options.depth_loss.ssi_depth"),
        )
        model.bind_func(
            "label_depth_loss_metric",
            lambda: tr_fallback("training.options.depth_loss.metric", "Metric (meters)"),
        )
        model.bind_func(
            "label_ppisp_sidecar_path",
            lambda: tr("training_params.ppisp_sidecar_path"),
        )
        model.bind_func(
            "label_ppisp_activation_step",
            lambda: tr("training_params.ppisp_activation_step"),
        )
        model.bind_func("label_ppisp_sidecar_clear", lambda: tr("training_panel.clear"))
        model.bind_func("label_bg_color", lambda: tr("training_params.bg_color"))
        model.bind_func("label_bg_image", lambda: tr("training_params.bg_image"))
        model.bind_func("label_camera_masks", lambda: tr("training_params.camera_masks"))
        model.bind_func("label_eval_mask", lambda: tr("training_params.eval_mask"))
        model.bind_func("label_noise_infill_mesh", lambda: tr("training.init.noise_infill_mesh"))
        model.bind_func("label_use_cropbox", lambda: tr("training_params.eval_mask_use_cropbox"))
        model.bind_func("label_mask_folder", lambda: tr("training_params.eval_mask_folder"))
        model.bind_func("label_eval_mask_spec", lambda: tr("training_params.eval_mask_spec"))
        model.bind_func("label_eval_mask_headline", lambda: tr("training_params.eval_mask_report"))
        for pixel_set in EVAL_PIXEL_SETS:
            model.bind_func(
                f"label_eval_set_{pixel_set}",
                lambda pixel_set=pixel_set: tr(f"training.options.eval_mask_set.{pixel_set}"),
            )
            model.bind_func(
                f"label_eval_also_{pixel_set}",
                lambda pixel_set=pixel_set: tr(f"training_params.eval_mask_report_{pixel_set}"),
            )
        model.bind_func(
            "label_bg_browse", lambda: tr("training_params.bg_image_browse")
        )
        model.bind_func(
            "label_bg_clear", lambda: tr("training_params.bg_image_clear")
        )
        model.bind_func("label_dataset_path", lambda: tr("training.dataset.path"))
        model.bind_func(
            "label_dataset_images", lambda: tr("training.dataset.images")
        )
        model.bind_func(
            "label_resize_factor", lambda: tr("training.dataset.resize_factor")
        )
        model.bind_func("label_max_width", lambda: tr("training.dataset.max_width"))
        model.bind_func(
            "label_dataloader_seed", lambda: tr("training.dataset.dataloader_seed")
        )
        model.bind_func("label_cpu_cache", lambda: tr("training.dataset.cpu_cache"))
        model.bind_func(
            "label_use_16bit_color", lambda: tr("training.dataset.use_16bit_color")
        )
        model.bind_func("label_sharpen", lambda: tr("training.dataset.sharpen"))
        for setting in ("amount", "radius", "threshold"):
            model.bind_func(
                f"label_sharpen_{setting}",
                lambda setting=setting: tr(f"training.dataset.sharpen_{setting}"),
            )
        for kernel in SHARPEN_KERNELS:
            model.bind_func(
                f"label_sharpen_{kernel}",
                lambda kernel=kernel: tr(f"training.options.sharpen_kernel.{kernel}"),
            )
        model.bind_func(
            "label_dataset_output", lambda: tr("training.dataset.output")
        )
        model.bind_func("label_browse", lambda: tr("common.browse"))
        model.bind_func("label_auto", lambda: tr("common.auto"))
        model.bind_func(
            "label_no_dataset", lambda: tr("training_panel.no_dataset_loaded")
        )
        model.bind_func("label_opt_strategy", lambda: tr("training_params.strategy"))
        model.bind_func(
            "label_test_every", lambda: tr("training.dataset.test_every")
        )
        model.bind_func(
            "label_lambda_dssim", lambda: tr("training.losses.lambda_dssim")
        )
        model.bind_func(
            "label_init_opacity", lambda: tr("training.init.init_opacity")
        )
        model.bind_func(
            "label_no_save_steps", lambda: tr("training_panel.no_save_steps")
        )
        model.bind_func("label_add", lambda: tr("common.add"))
        model.bind_func("label_remove", lambda: tr("common.remove"))
        model.bind_func(
            "steps_scaling_lock_tooltip", self._step_scaling_lock_tooltip
        )
        model.bind_func("steps_scaling_lock_icon", self._step_scaling_lock_icon)
        model.bind_func(
            "steps_scaling_lock_selected", self._step_scaling_auto_effective
        )

        def _btn_start():
            session = _training_session_state()
            if session.get("restoring"):
                n = int(session.get("iteration") or 0)
                return tr("training_panel.loading_session").replace("{n}", f"{n:,}")
            return (
                tr("training_panel.resume")
                if _display_iteration(session) > 0
                else tr("training.action_start")
            )

        model.bind_func("btn_start", _btn_start)

    def _bind_property_search(self, model):
        for name in self._BESPOKE_SEARCH:
            model.bind_func("pv_show_" + name, lambda n=name: self._bespoke_matches(n))
        model.bind(
            "pv_search_query",
            lambda: self._pv_search_query,
            self._set_property_search_query,
        )
        model.bind_func(
            "pv_search_active", lambda: bool(self._pv_search_query.strip())
        )

    _BESPOKE_SEARCH = {
        "strategy": ("basic_params", "strategy mrnf igs+ mcmc", ("training_params.strategy",)),
        "training_profile": ("basic_params", "training_profile sfm lidar", ("training_params.training_profile",)),
        "training_schedule": ("basic_params", "training_schedule fast linear", ("training_params.training_schedule",)),
        "backend": ("basic_params", "raster backend 3dgs 3dgut gut", ("training.backend",)),
        "sh_degree": ("basic_params", "sh_degree spherical harmonics", ("training_params.sh_degree",)),
        "depth_loss_mode": ("basic_params", "depth_loss_mode ssi disparity", ("training.tooltip.depth_loss_mode",)),
        "background_fields": ("basic_params", "bg_color bg_image background color image", ("training.tooltip.bg_color", "training.tooltip.bg_image_path")),
        "camera_masks": ("basic_params", "camera_masks mask", ("training_params.camera_masks",)),
        "appearance": ("appearance", "ppisp", ("training.section.appearance",)),
        "appearance_fields": ("appearance", "ppisp sidecar path controller activation step", ("training.tooltip.ppisp_sidecar_path", "training.tooltip.ppisp_activation_step")),
        "dataset_fields": ("dataset", "dataset path images output resize_factor max_width dataloader_seed cpu_cache use_16bit_color", ("training.tooltip.dataset_path", "training.tooltip.dataset_images", "training.tooltip.resize_factor", "training.tooltip.max_width", "training.tooltip.dataloader_seed", "training.tooltip.cpu_cache", "training.tooltip.use_16bit_color", "training.tooltip.dataset_output")),
        "evaluation_fields": ("evaluation", "test_every evaluation", ("training.tooltip.test_every",)),
        "lambda_dssim": ("losses", "lambda_dssim ssim", ("training.tooltip.lambda_dssim",)),
        "init_opacity": ("init", "init_opacity", ("training.tooltip.init_opacity",)),
        "save_steps": ("save_steps", "save_steps eval_steps", ("training_panel.save_eval_steps",)),
    }

    def _bespoke_matches(self, name):
        _section, tokens, keys = self._BESPOKE_SEARCH[name]
        return property_view.row_matches_query(
            tokens, " ".join(tr(key) for key in keys), self._pv_search_query
        )

    def _bespoke_section_visible(self, section):
        if not self._pv_search_query.strip():
            return True
        if section == "advanced_params":
            return any(owner in property_view.ADVANCED_SECTIONS and self._bespoke_matches(name)
                       for name, (owner, _tokens, _keys) in self._BESPOKE_SEARCH.items())
        return any(
            owner == section and self._bespoke_matches(name)
            for name, (owner, _tokens, _keys) in self._BESPOKE_SEARCH.items()
        )

    def _bind_backend_and_appearance(self, model):
        model.bind_record_list("training_backend_options")
        model.bind("training_backend", self._training_backend, self._set_training_backend)
        model.bind_func("backend_notice", self._backend_notice)
        model.bind_func("start_error", self._start_error)
        model.bind_func("start_fix_hint", lambda: tr("training.start_fix_settings"))
        model.bind_func("start_blocked", lambda: bool(self._start_error()))
        model.bind_func("start_conflicts", lambda: self._backend_notice(selected_only=True))

    @staticmethod
    def _can_edit_configuration():
        return RuntimeState.trainer_state.value == "ready" and RuntimeState.iteration.value == 0

    @staticmethod
    def _training_backend():
        params = lf.optimization_params()
        return params.raster_backend if params and params.has_params() else "3dgs"

    def _set_training_backend(self, name):
        params = lf.optimization_params()
        if not params or not params.has_params() or not self._can_edit_configuration():
            return
        backend = next((item for item in lf.training_backends() if item["id"] == name), None)
        if backend is None:
            return
        params.set("raster_backend", name)
        settings = lf.get_render_settings()
        if settings:
            settings.set("raster_backend", backend["viewer_backend"])
        self._refresh_strategy_values()

    @staticmethod
    def _validation_error():
        params = lf.optimization_params()
        return params.validate() if params and params.has_params() else ""

    def _start_error(self):
        # Next-run settings must not gate Resume of an initialized/stored trainer.
        if RuntimeState.trainer_state.value != "ready":
            return ""
        return self._validation_error()

    def _sync_start_feedback(self):
        error = self._start_error()
        feedback = (error, self._backend_notice(selected_only=True) if error else "")
        if feedback == getattr(self, "_last_start_feedback", None):
            return False
        self._last_start_feedback = feedback
        for name in ("start_error", "start_blocked", "start_conflicts"):
            self._handle.dirty(name)
        return True

    def _backend_notice(self, selected_only=False):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return ""
        labels = {
            "igs_plus": "IGS+",
            "undistort": tr("training_params.undistort"),
            "mip_filter": tr("training_params.mip_filter"),
            "depth_supervision": tr("training_params.use_depth_loss"),
            "normal_supervision": tr("training_params.use_normal_loss"),
        }
        selected = {
            "igs_plus": getattr(params, "strategy", "").lower() in ("igs+", "igs_plus"),
            "undistort": getattr(params, "undistort", False),
            "mip_filter": getattr(params, "mip_filter", False),
            "depth_supervision": getattr(params, "use_depth_loss", False),
            "normal_supervision": getattr(params, "use_normal_loss", False),
        } if selected_only else None
        unsupported = [label.rstrip(":") for key, label in labels.items()
                       if params.backend_capabilities.get(key) == "unsupported"
                       and (selected is None or selected[key])]
        if not unsupported:
            return ""
        backend_id = params.raster_backend
        backend_label = next((item["label"] for item in lf.training_backends()
                              if item["id"] == backend_id), backend_id)
        return tr_fallback("training.backend_unsupported", "Not available with {backend}: {features}").format(
            backend=backend_label, features=", ".join(unsupported))

    def _set_property_search_query(self, value):
        query = str(value or "")
        if query == self._pv_search_query:
            return
        self._pv_search_query = query
        for binding in self._pv_bindings:
            self._queue_pv_publish(binding)

    def _init_file_is_mesh(self):
        dataset = lf.dataset_params()
        path = dataset.init_path if dataset and dataset.has_params() else ""
        if path != self._init_mesh_checked_path:
            self._init_mesh_checked_path = path
            self._init_is_mesh = bool(path) and lf.io.is_mesh_file(path)
        return self._init_is_mesh

    def _property_view_condition_visible(self, condition_id):
        if str(condition_id) == "has_dataset":
            dataset = lf.dataset_params()
            return bool(dataset and dataset.has_params())
        if str(condition_id) == "dep_init_mesh":
            return self._init_file_is_mesh()

        params = lf.optimization_params()
        if not params or not params.has_params():
            return False

        mask_mode = params.mask_mode.value
        bg_mode = getattr(params, "bg_mode", None)
        bg_mode_value = getattr(bg_mode, "value", bg_mode)
        conditions = {
            "dep_mask_mode": mask_mode != 0,
            "dep_mask_segment": mask_mode in (1, 3),
            "dep_mask_threshold": mask_mode not in (0, 3),
            "dep_depth_loss": params.use_depth_loss,
            "dep_normal_loss": params.use_normal_loss,
            "dep_ppisp": params.ppisp,
            "dep_ppisp_params": params.ppisp or params.use_exposure_correction,
            "dep_show_ppisp_reg_weight": params.ppisp and not params.use_exposure_correction,
            "dep_ppisp_controller": params.ppisp and params.ppisp_use_controller,
            "dep_bilateral": params.use_bilateral_grid or params.use_exposure_correction,
            "dep_exposure_correction": params.use_exposure_correction,
            "dep_mrnf": _is_mrnf_strategy(params.strategy),
            "dep_igs": params.strategy == "igs+",
            "dep_sparsity": params.enable_sparsity,
            "dep_random": params.random,
            "dep_eval": params.enable_eval,
            "dep_undistort": params.undistort,
            "dep_eval_mask": params.enable_eval and bool(params.eval_mask),
            "dep_eval_mask_splat": params.enable_eval and params.eval_mask.startswith("splat:"),
            "dep_eval_green_infill": _green_infill_option_visible(params),
            "dep_bg_skysphere": bg_mode_value == 4,
        }
        return bool(conditions.get(str(condition_id), True))

    def _bind_visibility(self, model, p, d):
        def _state():
            value = RuntimeState.trainer_state.value
            session = _training_session_state()
            if session.get("restoring"):
                return "restoring"
            if (
                session.get("error")
                and not session.get("hydrated")
                and (session.get("available") or not RuntimeState.has_trainer.value)
            ):
                return "error"
            if _presents_stored_session(session) and value in ("idle", "ready", "", None):
                return "completed" if session.get("completed") else "paused"
            if value == "stopping" and lf.trainer_saving_model():
                return "saving"
            return value

        def _iteration():
            return RuntimeState.iteration.value

        def _save_steps_editable():
            return _state() in ("ready", "running", "paused")

        def _has_stored_session():
            session = _training_session_state()
            return bool(
                session.get("available")
                or session.get("hydrated")
                or session.get("restoring")
            )

        model.bind_func(
            "show_no_trainer",
            lambda: not RuntimeState.has_trainer.value and not _has_stored_session(),
        )
        model.bind_func(
            "show_no_params",
            lambda: RuntimeState.has_trainer.value and not (p() and p().has_params()),
        )
        model.bind_func(
            "show_main",
            lambda: (
                (RuntimeState.has_trainer.value or _has_stored_session())
                and p() is not None
                and p().has_params()
            ),
        )

        model.bind_func(
            "can_detach_motion",
            lambda: _state() not in ("completed", "stopped") or lf._can_detach_training_motion(),
        )

        def _show_ctrl_ready():
            if _training_session_state().get("restoring"):
                return False
            return _state() == "ready"

        model.bind_func(
            "show_open_capture_frame",
            lambda: _show_ctrl_ready() and lf._can_open_capture_frame_as_dataset(),
        )

        for state_name in [
            "ready",
            "preparing",
            "starting",
            "running",
            "paused",
            "completed",
            "stopped",
            "error",
            "stopping",
            "restoring",
            "saving",
        ]:
            if state_name == "ready":
                model.bind_func("show_ctrl_ready", _show_ctrl_ready)
            else:
                model.bind_func(
                    f"show_ctrl_{state_name}", lambda s=state_name: _state() == s
                )

        model.bind_func(
            "show_reset_ready", lambda: _state() == "ready" and _iteration() > 0
        )
        model.bind_func("show_project_save", lambda: _state() in ("running", "paused"))
        model.bind_func(
            "show_project_saved",
            lambda: (
                _state() in ("running", "paused")
                and time.time() - self._project_saved_time < 2.0
            ),
        )

        model.bind_func(
            "show_training_schedule", lambda: _supports_training_schedule(p())
        )
        model.bind_func(
            "dep_mask_mode",
            lambda: p() is not None and p().has_params() and p().mask_mode.value != 0,
        )
        model.bind_func(
            "dep_mask_segment",
            lambda: p() is not None and p().has_params() and (p().mask_mode.value == 1 or p().mask_mode.value == 3),
        )
        model.bind_func(
            "dep_mask_threshold",
            lambda: p() is not None and p().has_params() and p().mask_mode.value != 3,
        )
        model.bind_func(
            "dep_depth_loss",
            lambda: p() is not None and p().has_params() and p().use_depth_loss,
        )
        model.bind_func(
            "dep_normal_loss",
            lambda: p() is not None and p().has_params() and p().use_normal_loss,
        )
        model.bind_func(
            "dep_ppisp", lambda: p() is not None and p().has_params() and p().ppisp
        )
        model.bind_func(
            "dep_ppisp_params",
            lambda: (
                p() is not None
                and p().has_params()
                and (p().ppisp or p().use_exposure_correction)
            ),
        )
        model.bind_func(
            "dep_show_ppisp_reg_weight",
            lambda: (
                p() is not None
                and p().has_params()
                and p().ppisp
                and not p().use_exposure_correction
            ),
        )
        model.bind_func(
            "dep_ppisp_frozen_sidecar",
            lambda: (
                p() is not None
                and p().has_params()
                and p().ppisp
                and p().ppisp_freeze_from_sidecar
            ),
        )
        model.bind_func(
            "dep_ppisp_controller",
            lambda: p() is not None and p().has_params() and p().ppisp_use_controller,
        )
        model.bind_func(
            "has_ppisp_sidecar_clear",
            lambda: (
                p() is not None and p().has_params() and bool(p().ppisp_sidecar_path)
            ),
        )
        model.bind_func(
            "dep_bg_color",
            lambda: (
                p() is not None and p().has_params() and p().bg_mode.value in (0, 1)
            ),
        )
        model.bind_func(
            "dep_bg_image",
            lambda: p() is not None and p().has_params() and p().bg_mode.value == 2,
        )
        model.bind_func(
            "dep_bg_skysphere",
            lambda: p() is not None and p().has_params() and p().bg_mode.value == 4,
        )
        model.bind_func(
            "has_bg_clear",
            lambda: p() is not None and p().has_params() and bool(p().bg_image_path),
        )
        model.bind_func(
            "dep_bilateral",
            lambda: (
                p() is not None
                and p().has_params()
                and (p().use_bilateral_grid or p().use_exposure_correction)
            ),
        )
        model.bind_func(
            "dep_exposure_correction",
            lambda: p() is not None and p().has_params() and p().use_exposure_correction,
        )
        model.bind_func(
            "dep_mrnf",
            lambda: (
                p() is not None and p().has_params() and _is_mrnf_strategy(p().strategy)
            ),
        )
        model.bind_func(
            "dep_igs",
            lambda: p() is not None and p().has_params() and p().strategy == "igs+",
        )
        model.bind_func(
            "dep_sparsity",
            lambda: p() is not None and p().has_params() and p().enable_sparsity,
        )
        model.bind_func(
            "dep_random", lambda: p() is not None and p().has_params() and p().random
        )
        model.bind_func(
            "dep_eval", lambda: p() is not None and p().has_params() and p().enable_eval
        )
        model.bind_func(
            "dep_undistort",
            lambda: p() is not None and p().has_params() and p().undistort,
        )
        model.bind_func(
            "dep_eval_mask",
            lambda: p() is not None
            and p().has_params()
            and p().enable_eval
            and bool(p().eval_mask),
        )
        model.bind_func(
            "dep_eval_mask_splat",
            lambda: p() is not None
            and p().has_params()
            and p().enable_eval
            and p().eval_mask.startswith("splat:"),
        )
        model.bind_func(
            "has_eval_mask_clear",
            lambda: p() is not None and p().has_params() and bool(p().eval_mask),
        )
        model.bind_func(
            "dep_noise_infill",
            lambda: p() is not None and p().has_params() and bool(p().noise_infill_mesh),
        )
        model.bind_func(
            "dep_eval_green_infill",
            lambda: p() is not None and p().has_params() and _green_infill_option_visible(p()),
        )
        model.bind_func(
            "dep_eval_holdout",
            lambda: p() is not None
            and p().has_params()
            and p().enable_eval
            and not p().eval_all,
        )
        model.bind_func(
            "show_training_telemetry",
            lambda: (
                _state() in ("running", "paused", "stopping", "completed", "stopped")
                or _iteration() > 0
                or _has_stored_session()
            ),
        )
        model.bind_func("has_dataset", lambda: d() is not None and d().has_params())
        model.bind_func(
            "sharpen_uses_radius",
            lambda: d() is not None and d().has_params() and d().sharpen_kernel == "usm",
        )
        model.bind_func("dep_init_mesh", self._init_file_is_mesh)
        model.bind_func(
            "show_dataset_no_data", lambda: d() is None or not d().has_params()
        )

        model.bind_func("save_edit_mode", lambda: _save_steps_editable())
        model.bind_func("save_readonly_mode", lambda: not _save_steps_editable())
        model.bind_func(
            "no_save_steps",
            lambda: (
                _save_steps_editable()
                and p() is not None
                and p().has_params()
                and not list(p().save_steps)
            ),
        )
        model.bind_func(
            "no_save_steps_ro",
            lambda: (
                not _save_steps_editable()
                and p() is not None
                and p().has_params()
                and not list(p().save_steps)
            ),
        )
        model.bind_func(
            "has_save_steps",
            lambda: p() is not None and p().has_params() and bool(list(p().save_steps)),
        )
        model.bind_string_list("save_steps_list")

    def _bind_disabled(self, model, p):
        def _params_edit_locked():
            return not self._can_edit_parameters()

        model.bind_func("struct_disabled", _params_edit_locked)
        model.bind_func("live_disabled", _params_edit_locked)
        model.bind_func("adv_disabled", _params_edit_locked)
        model.bind_func(
            "step_scaling_params_locked",
            self._step_scaling_auto_effective,
        )

        def _params():
            params = p()
            return params if params is not None and params.has_params() else None

        def _gut_feature_enable_disabled(prop):
            params = _params()
            return bool(
                params is not None
                and params.gut
                and not bool(getattr(params, prop, False))
            )

        model.bind_func(
            "gut_mip_filter_disabled",
            lambda: _gut_feature_enable_disabled("mip_filter"),
        )
        model.bind_func(
            "dataset_disabled",
            lambda: (
                not (
                    lf.dataset_params() is not None
                    and lf.dataset_params().has_params()
                    and lf.dataset_params().can_edit()
                )
            ),
        )

    def _bind_dataset_bools(self, model, d):
        def _set_dataset_bool(v, pr):
            dp = d()
            if dp and dp.has_params():
                try:
                    setattr(dp, pr, v)
                except RuntimeError:
                    pass

        for prop in DATASET_BOOL_PROPS:
            model.bind(
                prop,
                lambda pr=prop: (
                    getattr(d(), pr, False) if d() and d().has_params() else False
                ),
                lambda v, pr=prop: _set_dataset_bool(v, pr),
            )

    def _bind_select_props(self, model, p, d):
        model.bind(
            "training_profile",
            lambda: (
                _training_profile_or_default(getattr(p(), "training_profile", DEFAULT_TRAINING_PROFILE))
                if p() and p().has_params()
                else DEFAULT_TRAINING_PROFILE
            ),
            lambda v: self._set_training_profile(v),
        )
        model.bind(
            "training_schedule",
            lambda: (
                p().training_schedule
                if p() and p().has_params()
                else DEFAULT_TRAINING_SCHEDULE
            ),
            lambda v: self._set_training_schedule(v),
        )
        model.bind(
            "strategy",
            lambda: p().strategy if p() and p().has_params() else "mcmc",
            lambda v: self._set_strategy(v),
        )
        model.bind(
            "sh_degree_str",
            lambda: str(p().sh_degree) if p() and p().has_params() else "0",
            lambda v: self._set_int_param("sh_degree", v),
        )
        model.bind(
            "depth_loss_mode_str",
            lambda: (
                _depth_loss_mode_or_default(p().depth_loss_mode)
                if p() and p().has_params()
                else DEFAULT_DEPTH_LOSS_MODE
            ),
            lambda v: self._set_depth_loss_mode(v),
        )
        model.bind(
            "resize_factor_str",
            lambda: str(d().resize_factor) if d() and d().has_params() else "-1",
            lambda v: self._set_resize_factor(v),
        )
        model.bind(
            "sharpen_kernel",
            lambda: d().sharpen_kernel if d() and d().has_params() else "usm",
            lambda v: self._set_sharpen_kernel(v),
        )

    def _bind_text_props(self, model, p):
        model.bind(
            "ppisp_sidecar_path",
            lambda: p().ppisp_sidecar_path if p() and p().has_params() else "",
            lambda v: self._set_ppisp_sidecar_path(v),
        )

    def _bind_bespoke_num_props(self, model, p, d):
        self._text_bufs["ppisp_activation_step_str"] = None
        self._ppisp_activation_step_edited = False
        self._ppisp_activation_step_focus_text = None

        def ppisp_activation_step_getter():
            if self._text_bufs["ppisp_activation_step_str"] is None:
                self._text_bufs["ppisp_activation_step_str"] = (
                    f"{_display_ppisp_activation_step(p()):,}"
                    if p() and p().has_params()
                    else ""
                )
                self._ppisp_activation_step_edited = False
            return self._text_bufs["ppisp_activation_step_str"]

        def ppisp_activation_step_setter(v):
            text = str(v)
            if text != self._text_bufs.get("ppisp_activation_step_str"):
                self._text_bufs["ppisp_activation_step_str"] = text
                self._ppisp_activation_step_edited = True

        model.bind(
            "ppisp_activation_step_str",
            ppisp_activation_step_getter,
            ppisp_activation_step_setter,
        )

        self._text_bufs["eval_mask_spec_str"] = None

        def eval_mask_spec_getter():
            if self._text_bufs["eval_mask_spec_str"] is None:
                self._text_bufs["eval_mask_spec_str"] = (
                    p().eval_mask if p() and p().has_params() else ""
                )
            return self._text_bufs["eval_mask_spec_str"]

        def eval_mask_spec_setter(v):
            self._text_bufs["eval_mask_spec_str"] = str(v)

        model.bind("eval_mask_spec_str", eval_mask_spec_getter, eval_mask_spec_setter)
        model.bind(
            "eval_mask_headline_str",
            lambda: _eval_report_sets(p())[0],
            lambda v: self._set_eval_report(str(v), _eval_report_sets(p())[1:]),
        )
        for pixel_set in EVAL_PIXEL_SETS:
            model.bind(
                f"eval_also_{pixel_set}",
                lambda pixel_set=pixel_set: pixel_set in _eval_report_sets(p())[1:],
                lambda v, pixel_set=pixel_set: self._set_eval_also_scored(pixel_set, bool(v)),
            )
            model.bind_func(
                f"show_eval_also_{pixel_set}",
                lambda pixel_set=pixel_set: p() is not None
                and p().has_params()
                and p().enable_eval
                and bool(p().eval_mask)
                and _eval_report_sets(p())[0] != pixel_set,
            )

        self._text_bufs["max_width_str"] = None

        def max_width_getter():
            if self._text_bufs["max_width_str"] is None:
                self._text_bufs["max_width_str"] = (
                    f"{d().max_width:,}" if d() and d().has_params() else ""
                )
            return self._text_bufs["max_width_str"]

        def max_width_setter(v):
            self._text_bufs["max_width_str"] = str(v)

        model.bind("max_width_str", max_width_getter, max_width_setter)

        self._text_bufs["dataloader_seed_str"] = None

        def dataloader_seed_getter():
            if self._text_bufs["dataloader_seed_str"] is None:
                self._text_bufs["dataloader_seed_str"] = (
                    str(getattr(d(), "dataloader_seed", 42))
                    if d() and d().has_params()
                    else "42"
                )
            return self._text_bufs["dataloader_seed_str"]

        def dataloader_seed_setter(v):
            self._text_bufs["dataloader_seed_str"] = str(v)

        model.bind("dataloader_seed_str", dataloader_seed_getter, dataloader_seed_setter)

        self._text_bufs["test_every_str"] = None

        def test_every_getter():
            if self._text_bufs["test_every_str"] is None:
                self._text_bufs["test_every_str"] = (
                    f"{d().test_every:,}" if d() and d().has_params() else "8"
                )
            return self._text_bufs["test_every_str"]

        def test_every_setter(v):
            self._text_bufs["test_every_str"] = str(v)

        model.bind("test_every_str", test_every_getter, test_every_setter)

        self._text_bufs["new_step_str"] = None

        def new_step_getter():
            if self._text_bufs["new_step_str"] is None:
                self._text_bufs["new_step_str"] = f"{self._new_save_step:,}"
            return self._text_bufs["new_step_str"]

        def new_step_setter(v):
            self._text_bufs["new_step_str"] = str(v)

        model.bind("new_step_str", new_step_getter, new_step_setter)

    def _mark_text_buf_dirty(self, key):
        if self._handle:
            self._handle.dirty(key)

    def _capture_number_input_snapshot(self, key):
        canonical = self._canonical_text_buf_value(key)
        snapshot = canonical if canonical is not None else str(self._text_bufs.get(key, "") or "")
        if key == "ppisp_activation_step_str":
            self._ppisp_activation_step_focus_text = (
                self._text_bufs.get(key)
                if self._text_bufs.get(key) is not None
                else snapshot
            )
            self._ppisp_activation_step_edited = False
        return snapshot

    def _restore_number_input_snapshot(self, key, snapshot):
        self._text_bufs[key] = str(snapshot or "")
        if key == "ppisp_activation_step_str":
            self._ppisp_activation_step_edited = False
            self._ppisp_activation_step_focus_text = None
        self._mark_text_buf_dirty(key)

    def _capture_ppisp_sidecar_path_snapshot(self):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return ""
        return str(params.ppisp_sidecar_path or "")

    def _restore_ppisp_sidecar_path_snapshot(self, snapshot):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        params.ppisp_sidecar_path = str(snapshot or "")
        if self._handle:
            self._handle.dirty_all()

    def _capture_bg_color_snapshot(self):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return (0.0, 0.0, 0.0)
        return tuple(params.bg_color)

    def _restore_bg_color_snapshot(self, snapshot):
        color = tuple(snapshot or (0.0, 0.0, 0.0))
        if not self._set_training_bg_color(color):
            return
        self._sync_bg_color_text_bufs()
        if self._handle:
            self._handle.dirty_all()

    def _canonical_text_buf_value(self, key):
        p = lf.optimization_params()
        d = lf.dataset_params()

        if key == "ppisp_activation_step_str":
            if p and p.has_params():
                return f"{_display_ppisp_activation_step(p):,}"
            return ""

        if key == "max_width_str":
            return f"{d.max_width:,}" if d and d.has_params() else ""

        if key == "dataloader_seed_str":
            return (
                str(getattr(d, "dataloader_seed", 42))
                if d and d.has_params()
                else "42"
            )

        if key == "eval_mask_spec_str":
            return getattr(p, "eval_mask", "") if p and p.has_params() else ""

        if key == "test_every_str":
            return f"{d.test_every:,}" if d and d.has_params() else "8"

        if key == "new_step_str":
            return f"{self._new_save_step:,}"

        if key == BG_COLOR_HEX_KEY:
            if p and p.has_params():
                return w.color_to_hex(p.bg_color)
            return "#000000"

        for channel_key, channel_index in BG_COLOR_CHANNELS:
            if key == channel_key:
                if p and p.has_params():
                    return w.color_channel_text(p.bg_color, channel_index)
                return "0"

        return None

    def _commit_number_input_key(self, key):
        original = self._text_bufs.get(key)
        buf_val = self._text_bufs.get(key)
        if key == "ppisp_activation_step_str":
            canonical_before = self._canonical_text_buf_value(key)
            focus_text = self._ppisp_activation_step_focus_text
            edited = self._ppisp_activation_step_edited
            self._ppisp_activation_step_edited = False
            self._ppisp_activation_step_focus_text = None
            unchanged_from_focus = (
                not edited and focus_text is not None and buf_val == focus_text
            )
            if (
                buf_val is not None
                and buf_val.strip()
                and not unchanged_from_focus
                and (edited or buf_val != canonical_before)
            ):
                self._set_ppisp_activation_step(buf_val)
        elif buf_val is not None and buf_val.strip() and key.endswith("_str"):
            prop = key[:-4]
            if prop == "max_width":
                self._set_max_width(buf_val)
            elif prop == "dataloader_seed":
                self._set_dataloader_seed(buf_val)
            elif prop == "eval_mask_spec":
                self._set_eval_mask_spec(buf_val)
            elif prop == "test_every":
                self._set_test_every(buf_val)
            elif prop == "new_step":
                self._set_new_step_val(buf_val)

        canonical = self._canonical_text_buf_value(key)
        if canonical is None:
            return
        if original != canonical:
            self._text_bufs[key] = canonical
            self._mark_text_buf_dirty(key)

    def _commit_bg_color_text_key(self, key):
        buf_val = self._text_bufs.get(key)
        updated = False
        if buf_val is not None and str(buf_val).strip():
            if key == BG_COLOR_HEX_KEY:
                updated = self._set_bg_color_hex(buf_val)
            elif key in BG_COLOR_CHANNEL_INDEX:
                updated = self._set_bg_color_channel(key, buf_val)

        canonical = self._canonical_text_buf_value(key)
        if canonical is None:
            return
        self._text_bufs[key] = canonical
        if updated:
            self._sync_bg_color_text_bufs()
            self._dirty_bg_color_bindings()
        else:
            self._mark_text_buf_dirty(key)

    def _sync_text_bufs(self, changed=None, preserve_active=None, *, publish=True):
        if preserve_active is None:
            preserve_active = changed is not None
        strategy_changed = changed is not None and "optimization.strategy" in changed
        manual_fields = {
            "ppisp_activation_step_str": "optimization.ppisp_controller_activation_step",
            "max_width_str": "dataset.max_width",
            "dataloader_seed_str": "dataset.dataloader_seed",
            "test_every_str": "dataset.test_every",
            "eval_mask_spec_str": "optimization.eval_mask",
            "new_step_str": None,
        }
        for key, path in manual_fields.items():
            affected = changed is None or path in changed or (
                strategy_changed and path and path.startswith("optimization.")
            )
            if key == "ppisp_activation_step_str" and changed is not None:
                affected |= bool(changed & {
                    "optimization.iterations",
                    "optimization.steps_scaler",
                    "optimization.enable_sparsity",
                    "optimization.popspa_sparsify_steps",
                    "optimization.popspa_refine_steps",
                })
            if affected and not (preserve_active and self._escape_revert.is_editing(key)):
                self._text_bufs[key] = self._canonical_text_buf_value(key)
                if key == "ppisp_activation_step_str":
                    self._ppisp_activation_step_edited = False
        if changed is None or strategy_changed or "optimization.bg_color" in changed:
            self._sync_bg_color_text_bufs(preserve_active=preserve_active)
        properties = None if changed is None or strategy_changed else {
            path.removeprefix("optimization.") for path in changed
            if path.startswith("optimization.")
        }
        for binding in self._pv_bindings:
            binding.sync_text_bufs(publish=publish, properties=properties, preserve_active=preserve_active)

    def _sync_bg_color_text_bufs(self, params=None, *, preserve_active=False):
        if params is None:
            params = lf.optimization_params()
        color = (
            params.bg_color
            if params and params.has_params()
            else (0.0, 0.0, 0.0)
        )
        for key, channel_index in BG_COLOR_CHANNELS:
            if not (preserve_active and self._escape_revert.is_editing(key)):
                self._text_bufs[key] = w.color_channel_text(color, channel_index)
        if not (preserve_active and self._escape_revert.is_editing(BG_COLOR_HEX_KEY)):
            self._text_bufs[BG_COLOR_HEX_KEY] = w.color_to_hex(color)

    def _dirty_bg_color_bindings(self):
        if not self._handle:
            return
        for key in BG_COLOR_TEXT_KEYS:
            self._handle.dirty(key)

    def _bind_slider_props(self, model, p, d):
        for source, props in ((p, SLIDER_PROPS), (d, DATASET_SLIDER_PROPS)):
            for prop in props:
                model.bind(
                    prop,
                    lambda pr=prop, src=source: (
                        float(getattr(src(), pr, 0.0)) if src() and src().has_params() else 0.0
                    ),
                    lambda v, pr=prop: self._set_slider_prop(pr, v),
                )

    def _bind_color(self, model, p):
        def _bg():
            return (
                getattr(p(), "bg_color", (0, 0, 0))
                if p() and p().has_params()
                else (0, 0, 0)
            )

        for key, channel_index in BG_COLOR_CHANNELS:
            self._text_bufs[key] = None

            def getter(k=key, idx=channel_index):
                if self._text_bufs[k] is None:
                    self._text_bufs[k] = w.color_channel_text(_bg(), idx)
                return self._text_bufs[k]

            def setter(v, k=key):
                self._text_bufs[k] = str(v)

            model.bind(key, getter, setter)

        self._text_bufs[BG_COLOR_HEX_KEY] = None

        def hex_getter():
            if self._text_bufs[BG_COLOR_HEX_KEY] is None:
                self._text_bufs[BG_COLOR_HEX_KEY] = w.color_to_hex(_bg())
            return self._text_bufs[BG_COLOR_HEX_KEY]

        def hex_setter(v):
            self._text_bufs[BG_COLOR_HEX_KEY] = str(v)

        model.bind(
            BG_COLOR_HEX_KEY,
            hex_getter,
            hex_setter,
        )

        model.bind_func(
            "picker_r", lambda: float(_bg()[0]) if self._color_edit_prop else 0.0
        )
        model.bind_func(
            "picker_g", lambda: float(_bg()[1]) if self._color_edit_prop else 0.0
        )
        model.bind_func(
            "picker_b", lambda: float(_bg()[2]) if self._color_edit_prop else 0.0
        )

    def _bind_status(self, model, p):
        def _status_iteration():
            session = {} if RuntimeState.has_trainer.value else _training_session_state()
            it = _display_iteration(session)
            if _presents_stored_session(session):
                # Restored counters are not iterations performed in this sampling window.
                _rate_tracker.clear()
                return f"{tr('status.iteration')} {it:,}"
            _rate_tracker.add_sample(it)
            rate = _rate_tracker.get_rate()
            return f"{tr('status.iteration')} {it:,} ({rate:.1f} {tr('training_panel.iters_per_sec')})"

        def _status_gaussians():
            return tr("progress.num_splats") % f"{RuntimeState.num_gaussians.value:,}"

        # Used share and Gaussians left of the capacity the last refine measured.
        def _densify_vram():
            capacity = self._densify_vram["capacity"] if self._densify_vram else 0
            left = max(0, capacity - RuntimeState.num_gaussians.value)
            return (1.0 - left / capacity if capacity else 1.0), left

        def _densify_vram_text():
            if not self._densify_vram:
                return ""
            _, left = _densify_vram()
            if left == 0:
                return tr("training_panel.densify_vram_full") % f"{RuntimeState.num_gaussians.value:,}"
            gib = left * self._densify_vram["bytes_per_gaussian"] / 2**30
            return tr("training_panel.densify_vram_left") % (_compact_count(left), f"{gib:.2f}")

        def _densify_vram_class():
            used, _ = _densify_vram()
            level = sum(used >= step for step in (0.5, 0.7, 0.85, 0.95))
            return f"training-progress-wrap densify-vram--level-{level}"

        def _progress_text():
            session = _training_session_state()
            it = _display_iteration(session)
            mx = _display_max_iterations(session)
            return f"{it:,}/{mx:,}" if mx > 0 else ""

        def _error_message():
            session = _training_session_state()
            session_error = str(session.get("error") or "")
            if session_error and not session.get("hydrated") and not RuntimeState.has_trainer.value:
                return f"{tr('training_panel.session_restore_failed')}: {session_error}"
            message = lf.trainer_error() or ""
            if not message:
                return ""
            key = lf.trainer_error_key()
            if key == "messages.err_distorted_images":
                return lf.ui.tr("messages.err_distorted_images")
            if key == "messages.err_non_pinhole":
                return lf.ui.tr("messages.err_non_pinhole")
            return message

        model.bind_func("status_iteration", _status_iteration)
        model.bind_func("status_gaussians", _status_gaussians)
        model.bind_func("progress_text", _progress_text)
        model.bind_func("progress_value", lambda: self._progress_value)
        model.bind_func("show_densify_vram", lambda: self._densify_vram is not None)
        model.bind_func("densify_vram_label", lambda: tr("training_panel.densify_vram"))
        model.bind_func("densify_vram_value", lambda: str(_densify_vram()[0]))
        model.bind_func("densify_vram_text", _densify_vram_text)
        model.bind_func("densify_vram_class", _densify_vram_class)
        model.bind_func("loss_label", lambda: self._loss_label)
        model.bind_func("loss_tick_max", lambda: self._loss_tick_max)
        model.bind_func("loss_tick_mid", lambda: self._loss_tick_mid)
        model.bind_func("loss_tick_min", lambda: self._loss_tick_min)
        model.bind_func("psnr_label", lambda: self._psnr_label)
        model.bind_func("psnr_tick_max", lambda: self._psnr_tick_max)
        model.bind_func("psnr_tick_mid", lambda: self._psnr_tick_mid)
        model.bind_func("psnr_tick_min", lambda: self._psnr_tick_min)
        model.bind_func("error_message", _error_message)

        model.bind_func(
            "save_steps_display",
            lambda: (
                ", ".join(f"{s:,}" for s in p().save_steps)
                if p() and p().has_params()
                else ""
            ),
        )

    def _bind_display(self, model, p, d):
        model.bind_func(
            "opt_strategy_display",
            lambda: (
                tr(STRATEGY_LABEL_KEYS.get(p().strategy, ""))
                if p() and p().has_params() and p().strategy in STRATEGY_LABEL_KEYS
                else (p().strategy if p() and p().has_params() else "")
            ),
        )

        model.bind_func(
            "dataset_path_display",
            lambda: (
                os.path.basename(d().data_path)
                if d() and d().has_params() and d().data_path
                else tr("training.value.none")
            ),
        )
        model.bind_func(
            "dataset_images_display",
            lambda: (
                d().images
                if d() and d().has_params() and d().images
                else tr("training.value.default")
            ),
        )
        model.bind_func(
            "dataset_output_display",
            lambda: (
                os.path.basename(d().output_path)
                if d() and d().has_params() and d().output_path
                else tr("training.value.not_set")
            ),
        )
        model.bind_func(
            "bg_image_path_display",
            lambda: (
                os.path.basename(p().bg_image_path)
                if p() and p().has_params() and p().bg_image_path
                else tr("training.value.none")
            ),
        )
        model.bind_func("eval_mask_path_display", lambda: _eval_mask_display(p()))
        model.bind_func("show_camera_masks", lambda: bool(self._dataset_camera_groups(d()) or self._dataset_camera_masks(d())))
        model.bind_func("camera_masks_summary", lambda: self._camera_masks_summary(d()))
        model.bind_func("camera_masks_error", lambda: self._camera_masks_error)
        model.bind_func(
            "noise_infill_mesh_display",
            lambda: (
                os.path.basename(p().noise_infill_mesh)
                if p() and p().has_params() and p().noise_infill_mesh
                else tr("training.value.none")
            ),
        )

    def _bind_events(self, model):
        model.bind_event("toggle_section", self._on_toggle_section)
        model.bind_event("color_click", self._on_color_click)
        model.bind_event("picker_change", self._on_picker_change)
        model.bind_event("action", self._on_action)
        model.bind_event("remove_step", self._on_remove_step_event)
        model.bind_event("num_step", self._on_num_step)
        model.bind_event("pv_step", self._on_num_step)
        model.bind_event("pv_focus", self._on_pv_number_input_focus)
        model.bind_event("pv_change", self._on_pv_number_input_change)
        model.bind_event("pv_blur", self._on_pv_number_input_blur)
        model.bind_event("pv_escape", self._on_pv_number_input_escape)
        model.bind_event("pv_value_change", self._on_pv_value_change)
        model.bind_event("pv_search_clear", self._on_pv_search_clear)
        model.bind_event(
            "toggle_step_scaling_lock", self._on_step_scaling_lock_toggle
        )

    def _step_scaling_auto_effective(self):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return True
        if not bool(params.auto_schedule_locked):
            return False
        if getattr(params, "temporal_training", False):
            return not bool(getattr(params, "temporal_auto_manual", False))
        return not bool(getattr(params, "auto_schedule_static_manual_override", False))

    def _step_scaling_lock_tooltip(self):
        if self._step_scaling_auto_effective():
            return tr_fallback(
                "training.tooltip.step_scaling_locked",
                "Auto-scales relevant training parameters.",
            )
        return tr_fallback(
            "training.tooltip.step_scaling_unlocked",
            "Manual: training parameters are not auto-scaled.",
        )

    def _step_scaling_lock_icon(self):
        state = "locked" if self._step_scaling_auto_effective() else "unlocked"
        return f"../icon/scene/{state}.png"

    def on_mount(self, doc):
        self._doc = doc
        doc.add_event_listener("resize", lambda _event: self._schedule_deferred_update(0.01))
        self._last_camera_masks_gate = None
        self._last_camera_masks_sig = None
        self._cached_camera_groups_key = None
        self._popup_el = doc.get_element_by_id("color-picker-popup")
        if self._popup_el:
            self._popup_el.add_event_listener("click", self._on_popup_click)
        body = doc.get_element_by_id("body")
        if body:
            body.add_event_listener("click", self._on_body_click)
            body.add_event_listener("mouseup", self._on_step_mouseup)
        for el in doc.query_selector_all("input.number-input"):
            if el.get_attribute("data-pv-input", "") == "1":
                # data-for rows may be materialized after on_mount. Their inline
                # data-event handlers provide the equivalent behavior without
                # relying on mount-time DOM discovery.
                continue
            w.bind_select_all_on_focus(el)
            key = el.get_attribute("data-value", "")
            if key:
                self._escape_revert.bind(
                    el,
                    key,
                    lambda k=key: self._capture_number_input_snapshot(k),
                    lambda snapshot, k=key: self._restore_number_input_snapshot(
                        k, snapshot
                    ),
                )
            el.add_event_listener("change", self._on_number_input_change)
            el.add_event_listener("blur", self._on_number_input_blur)
        for el in doc.query_selector_all("input.color-hex"):
            w.bind_select_all_on_focus(el)
            if el.get_attribute("data-value", "") == "bg_color_hex":
                self._escape_revert.bind(
                    el,
                    "bg_color_hex",
                    self._capture_bg_color_snapshot,
                    self._restore_bg_color_snapshot,
                )
                el.add_event_listener("change", self._on_bg_color_hex_change)
                el.add_event_listener("blur", self._on_bg_color_hex_blur)
        for el in doc.query_selector_all("input.color-channel"):
            key = el.get_attribute("data-value", "")
            if key not in BG_COLOR_CHANNEL_INDEX:
                continue
            w.bind_select_all_on_focus(el)
            self._escape_revert.bind(
                el,
                key,
                self._capture_bg_color_snapshot,
                self._restore_bg_color_snapshot,
            )
            el.add_event_listener("change", self._on_color_channel_input_change)
            el.add_event_listener("blur", self._on_color_channel_input_blur)
        sidecar_input = doc.query_selector('input[data-value="ppisp_sidecar_path"]')
        if sidecar_input:
            w.bind_select_all_on_focus(sidecar_input)
            self._escape_revert.bind(
                sidecar_input,
                "ppisp_sidecar_path",
                self._capture_ppisp_sidecar_path_snapshot,
                self._restore_ppisp_sidecar_path_snapshot,
            )
        self._loss_graph_el = doc.get_element_by_id("loss-graph-el")
        self._psnr_graph_el = doc.get_element_by_id("psnr-graph-el")
        self._scrub_fields.mount(doc)
        self._default_reset.mount(doc)
        self._sync_section_states()
        self._subscribe_reactive_state()
        self._request_reactive_update()

    def _subscribe_reactive_state(self):
        if self._reactive_binding.active:
            return

        native_signals = (
            RuntimeState.training_running,
            RuntimeState.training_state,
            RuntimeState.trainer_loaded,
            RuntimeState.iteration,
            RuntimeState.total_iterations,
            RuntimeState.loss,
            RuntimeState.eval_psnr,
            RuntimeState.num_gaussians,
            RuntimeState.scene_generation,
            RuntimeState.stored_session_generation,
            RuntimeState.language_generation,
        )
        self._reactive_binding.set_handle(self._handle).watch(*native_signals)
        generation = self._params_subscription_generation
        for group in ("optimization", "dataset"):
            for prop in lf.ui.property_group_info(group).get("properties", ()):
                path = f"{group}.{prop['id']}"
                self._param_subscriptions.append(lf.on_property_change(
                    path, lambda old, new, key=path: self._on_params_changed(
                        key, generation, old, new
                    )
                ))

    def _on_params_changed(self, path, generation, _old, _new):
        if generation != self._params_subscription_generation:
            return
        self._params_changed.add(path)
        if not self._params_refresh_pending:
            self._params_refresh_pending = True

            def request():
                if generation == self._params_subscription_generation:
                    self._request_reactive_update()

            lf.ui.schedule_on_ui_thread(request)

    def _unsubscribe_reactive_state(self):
        self._params_subscription_generation += 1
        self._params_changed.clear()
        self._reactive_binding.close()
        for token in self._param_subscriptions:
            lf.unsubscribe_property_change(token)
        self._param_subscriptions.clear()
        self._params_refresh_pending = False

    def _request_reactive_update(self):
        if self._handle:
            w.request_model_update(self._handle)

    def _schedule_deferred_update(self, delay_seconds):
        delay_seconds = max(0.0, float(delay_seconds))
        deadline = time.monotonic() + delay_seconds
        if (
            self._deferred_update_pending
            and self._deferred_update_deadline is not None
            and self._deferred_update_deadline <= deadline
        ):
            return
        self._deferred_update_generation += 1
        self._deferred_update_pending = True
        self._deferred_update_deadline = deadline
        generation = self._deferred_update_generation

        def fire():
            def request_on_ui_thread():
                if generation != self._deferred_update_generation:
                    return
                self._deferred_update_pending = False
                self._deferred_update_deadline = None
                self._request_reactive_update()

            try:
                scheduler = getattr(lf.ui, "schedule_on_ui_thread", None)
                if scheduler is None:
                    scheduler = getattr(lf.ui, "_run_on_ui_thread", None)
                if callable(scheduler):
                    scheduler(request_on_ui_thread)
                else:
                    self._deferred_update_pending = False
                    self._deferred_update_deadline = None
            except Exception:
                self._deferred_update_pending = False
                self._deferred_update_deadline = None

        timer = threading.Timer(delay_seconds, fire)
        timer.daemon = True
        timer.start()

    def _cancel_deferred_updates(self):
        self._deferred_update_generation += 1
        self._deferred_update_pending = False
        self._deferred_update_deadline = None

    def _mark_project_saved(self):
        self._project_saved_time = time.time()
        self._last_project_saved_visible = True
        if self._handle:
            self._handle.dirty("show_project_saved")
        self._schedule_deferred_update(2.05)

    def _refresh_native_backend_controls(self):
        params = lf.optimization_params()
        if params and params.has_params():
            backend_controls = tuple(
                getattr(params, name, None)
                for name in ("strategy", "gut", "mip_filter", "use_depth_loss", "use_normal_loss")
            )
            backend_changed = backend_controls != getattr(self, "_last_backend_controls", None)
            numeric_changed = False
            for binding in self._pv_bindings:
                if isinstance(binding, property_view.SectionBinding):
                    numeric_changed |= binding.sync_text_bufs(
                        publish=False, preserve_active=True, only_changed=True)
                else:
                    numeric_changed |= binding.sync_text_bufs(publish=False)
            if backend_changed or numeric_changed:
                self._last_backend_controls = backend_controls
                # Native rollback does not go through Python property setters.
                # Republish on the UI thread when the effective values change.
                # Sync before publishing, without enqueueing another refresh.
                self._sync_text_bufs(publish=False)
                for binding in self._pv_bindings:
                    binding.publish()
                self._handle.dirty_all()
                return True
        return False

    def _sync_saving_status(self):
        stopping = RuntimeState.trainer_state.value == "stopping"
        saving = stopping and lf.trainer_saving_model()
        if stopping:
            # Saving has no separate runtime signal. Poll only this transient state.
            self._schedule_deferred_update(0.1)
        if saving == self._last_saving_model:
            return False
        self._last_saving_model = saving
        for name in ("show_ctrl_stopping", "show_ctrl_saving"):
            self._handle.dirty(name)
        return True

    def _sync_toolbar_fit(self):
        if not self._doc:
            return False
        toolbar = self._doc.get_element_by_id("training-toolbar")
        if not toolbar:
            return False
        session = _training_session_state()
        state = RuntimeState.trainer_state.value
        if session.get("restoring"):
            state = "restoring"
        elif not RuntimeState.has_trainer.value and not session.get("hydrated"):
            if session.get("error"):
                state = "error"
            elif session.get("available") and state in ("idle", "ready", "", None):
                state = "completed" if session.get("completed") else "paused"
        if state == "stopping" and lf.trainer_saving_model():
            state = "saving"
        fit_key = (state, RuntimeState.iteration.value > 0,
                    RuntimeState.language_generation.value, toolbar.client_width)
        if fit_key != self._last_toolbar_fit_key:
            self._last_toolbar_fit_key = fit_key
            # The dirty-driven hook runs before RmlUi lays out new bindings.
            # Measure once more after that layout, including initially hidden rows.
            self._schedule_deferred_update(0.01)
        if toolbar.client_width <= 0:
            return False
        actions = {
            "ready": ("start", "reset", "clear") if RuntimeState.iteration.value > 0 else ("start", "clear"),
            "preparing": ("cancel_preparation",),
            "starting": ("pause", "cancel_preparation"),
            "running": ("pause", "save_project"),
            "paused": ("resume", "save_project", "reset", "stop"),
            "completed": ("start_new", "switch_edit", "reset", "clear"),
            "stopped": ("switch_edit", "reset", "clear"),
            "error": ("reset", "clear"),
        }.get(state, ())
        probes = [self._doc.get_element_by_id("measure-" + action) for action in actions]
        gap = self._doc.get_element_by_id("measure-action-gap")
        max_width_probe = self._doc.get_element_by_id("measure-action-max")
        if (not gap or not max_width_probe or max_width_probe.absolute_width <= 0
                or any(not p or p.absolute_width <= 0 for p in probes)):
            return False
        # Visible actions share the widest localized caption width. This keeps
        # each state visually balanced without stretching actions across the row.
        widest = max((p.absolute_width for p in probes), default=0)
        required = (widest * len(probes)
                    + max(0, len(probes) - 1) * gap.absolute_width)
        compact = widest > max_width_probe.absolute_width or required > toolbar.client_width
        if toolbar.is_class_set("is-compact") == compact:
            return False
        toolbar.set_class("is-compact", compact)
        return True

    def on_update(self, doc):
        if not self._handle:
            return False

        params_changed = self._params_refresh_pending
        self._params_refresh_pending = False
        if params_changed:
            changed, self._params_changed = self._params_changed, set()
            self._sync_text_bufs(changed)
            self._handle.dirty_all()
        dirty = self._flush_pv_publish() or params_changed
        dirty |= self._sync_saving_status()
        dirty |= self._sync_toolbar_fit()
        dirty |= self._refresh_native_backend_controls()
        dirty = self._sync_start_feedback() or dirty
        language_generation = RuntimeState.language_generation.value
        if language_generation != self._last_language_generation:
            self._last_language_generation = language_generation
            for binding in self._pv_bindings:
                binding.publish()
            self._handle.dirty_all()
            self._sync_section_states()
            dirty = True
        scene_generation = RuntimeState.scene_generation.value
        if scene_generation != self._last_scene_generation:
            self._last_scene_generation = scene_generation
            self._sync_text_bufs(None, True)
            self._handle.dirty_all()
            dirty = True
        session = _training_session_state()
        session_key = (
            bool(session.get("available")),
            bool(int(session.get("iteration") or 0) > 0),
            int(session.get("max_iterations") or 0),
            str(session.get("strategy") or ""),
            bool(session.get("completed")),
            bool(session.get("hydrated")),
            bool(session.get("restoring")),
            str(session.get("error") or ""),
        )
        if session_key != self._last_session:
            self._last_session = session_key
            self._handle.dirty("status_iteration")
            self._handle.dirty("progress_text")
            self._handle.dirty("btn_start")
            self._handle.dirty("show_no_trainer")
            self._handle.dirty("show_main")
            self._handle.dirty("show_ctrl_ready")
            self._handle.dirty("show_ctrl_paused")
            self._handle.dirty("show_ctrl_completed")
            self._handle.dirty("show_ctrl_restoring")
            self._handle.dirty("show_ctrl_error")
            self._handle.dirty("show_project_save")
            self._handle.dirty("error_message")
            self._handle.dirty("show_training_telemetry")
            dirty = True
        state = RuntimeState.trainer_state.value
        if state != self._last_state:
            self._last_state = state
            if state == "ready":
                _rate_tracker.clear()
            self._sync_text_bufs()
            self._handle.dirty_all()
            dirty = True
        else:
            it = RuntimeState.iteration.value
            if it != self._last_iteration:
                self._last_iteration = it
                self._handle.dirty("btn_start")
                self._handle.dirty("status_iteration")
                self._handle.dirty("progress_text")
                self._handle.dirty("show_training_telemetry")
                dirty = True
            ng = RuntimeState.num_gaussians.value
            if ng != self._last_num_gaussians:
                self._last_num_gaussians = ng
                for name in ("status_gaussians", "densify_vram_value", "densify_vram_text", "densify_vram_class"):
                    self._handle.dirty(name)
                dirty = True

            project_saved_visible = (
                self._project_saved_time > 0.0
                and time.time() - self._project_saved_time < 2.0
            )
            if project_saved_visible != self._last_project_saved_visible:
                self._last_project_saved_visible = project_saved_visible
                self._handle.dirty("show_project_saved")
                dirty = True

        dirty |= self._update_step_repeat()
        dirty |= self._update_progress()
        dirty |= self._update_densify_vram()
        dirty |= self._update_save_steps(doc)
        dirty |= self._update_camera_masks(doc)
        dirty |= self._update_color_swatch(doc)
        dirty |= self._update_loss_graph()
        dirty |= self._update_psnr_graph()
        dirty |= self._scrub_fields.sync_all()
        return dirty

    def _update_progress(self):
        session = {} if RuntimeState.has_trainer.value else _training_session_state()
        it = _display_iteration(session)
        mx = _display_max_iterations(session)
        frac = it / mx if mx > 0 and it > 0 else 0.0
        if frac != self._last_progress_frac:
            self._last_progress_frac = frac
            self._progress_value = str(frac)
            if self._handle:
                self._handle.dirty("progress_value")
            return True
        return False

    def _update_densify_vram(self):
        # The room changes only at refines, so it is read once per step.
        key = (RuntimeState.trainer_state.value, RuntimeState.iteration.value)
        if key == self._densify_vram_key:
            return False
        self._densify_vram_key = key
        room = lf.trainer_densification_vram()
        if room == self._densify_vram:
            return False
        self._densify_vram = room
        if self._handle:
            for name in ("show_densify_vram", "densify_vram_value", "densify_vram_text", "densify_vram_class"):
                self._handle.dirty(name)
        return True

    def _update_save_steps(self, doc):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False

        return self._refresh_save_steps_model(params)

    def _refresh_save_steps_model(self, params=None):
        if params is None:
            params = lf.optimization_params()
        if not self._handle or not params or not params.has_params():
            self._last_save_steps = None
            return False

        steps = list(params.save_steps)
        if self._last_save_steps is None or steps != self._last_save_steps:
            self._last_save_steps = steps[:]
            self._handle.update_string_list(
                "save_steps_list", [f"{s:,}" for s in steps]
            )
            self._handle.dirty("no_save_steps")
            self._handle.dirty("has_save_steps")
            self._handle.dirty("save_steps_display")
            return True
        return False

    def _dataset_camera_groups(self, dp):
        if not dp or not dp.has_params():
            return []
        if not hasattr(type(dp), "camera_groups") and "camera_groups" not in getattr(dp, "__dict__", {}):
            return []
        cache_key = (
            RuntimeState.scene_generation.value,
            id(dp),
            self._camera_masks_revision,
        )
        if getattr(self, "_cached_camera_groups_key", None) == cache_key:
            return self._cached_camera_groups
        try:
            groups = list(dp.camera_groups)
        except Exception:
            groups = []
        self._cached_camera_groups_key = cache_key
        self._cached_camera_groups = groups
        return groups

    @staticmethod
    def _dataset_camera_masks(dp):
        if not dp or not dp.has_params():
            return []
        if not hasattr(type(dp), "camera_masks") and "camera_masks" not in getattr(dp, "__dict__", {}):
            return []
        try:
            return list(dp.camera_masks)
        except Exception:
            return []

    def _camera_masks_summary(self, dp):
        masks = self._dataset_camera_masks(dp)
        if not masks:
            return tr("training.value.none")
        return tr("training_params.camera_masks_count").format(count=len(masks))

    def _refresh_after_camera_mask_edit(self):
        self._camera_masks_revision = getattr(self, "_camera_masks_revision", 0) + 1
        self._cached_camera_groups_key = None
        self._last_camera_masks_gate = None
        self._last_camera_masks_sig = None
        for binding in self._pv_bindings:
            binding.publish()
        if self._handle:
            self._handle.dirty_all()
        if self._doc is not None:
            self._update_camera_masks(self._doc)

    def _on_add_camera_mask(self, camera_key: str):
        dp = lf.dataset_params()
        if not dp or not dp.has_params() or not dp.can_edit():
            return
        start_dir = ""
        existing = self._dataset_camera_masks(dp)
        for item in reversed(existing):
            if str(item.get("camera", "")) == camera_key and item.get("file"):
                start_dir = os.path.dirname(str(item["file"]))
                break
        if not start_dir and dp.data_path:
            start_dir = str(dp.data_path)
        selected = lf.ui.open_image_dialog(start_dir)
        if not selected:
            return
        try:
            dp.add_camera_mask(camera_key, selected)
            self._camera_masks_error = ""
        except Exception as exc:
            self._camera_masks_error = str(exc)
        self._refresh_after_camera_mask_edit()

    def _on_remove_camera_mask(self, mask_index: int):
        dp = lf.dataset_params()
        if not dp or not dp.has_params() or not dp.can_edit():
            return
        try:
            dp.remove_camera_mask(int(mask_index))
            self._camera_masks_error = ""
        except Exception as exc:
            self._camera_masks_error = str(exc)
        self._refresh_after_camera_mask_edit()

    def _update_camera_masks(self, doc):
        container = doc.get_element_by_id("training-camera-masks-list") if doc is not None else None
        if container is None:
            self._last_camera_masks_gate = None
            self._last_camera_masks_sig = None
            return False
        dp = lf.dataset_params()
        editable = bool(dp and dp.has_params() and dp.can_edit())
        gate = (
            id(doc),
            RuntimeState.scene_generation.value,
            RuntimeState.language_generation.value,
            editable,
            getattr(self, "_camera_masks_revision", 0),
        )
        if gate == getattr(self, "_last_camera_masks_gate", None):
            return False
        self._last_camera_masks_gate = gate
        groups = self._dataset_camera_groups(dp)
        masks = self._dataset_camera_masks(dp)
        sig = (
            tuple(
                (str(g.get("key", "")), int(g.get("width", 0)), int(g.get("height", 0)),
                 int(g.get("image_count", 0)), bool(g.get("is_folder", False)))
                for g in groups
            ),
            tuple((str(m.get("camera", "")), str(m.get("file", ""))) for m in masks),
            editable,
            RuntimeState.language_generation.value,
        )
        if sig == self._last_camera_masks_sig:
            return False
        self._last_camera_masks_sig = sig

        add_label = html_lib.escape(tr("training_params.camera_masks_add"))
        rm_label = html_lib.escape(tr("training_params.camera_masks_remove"), quote=True)
        disabled = "" if editable else ' disabled="disabled"'
        rm_title = f' title="{rm_label}"' if editable else ""

        has_global = any(str(m.get("camera", "")) == "" for m in masks)
        folder_groups = [
            g for g in groups
            if str(g.get("key", "")) != "" and bool(g.get("is_folder", False))
        ]
        grouped_images = sum(int(g.get("image_count", 0)) for g in folder_groups)
        total_images = (
            max((int(g.get("total_image_count", 0)) for g in groups), default=0)
            or max((int(g.get("image_count", 0)) for g in groups if str(g.get("key", "")) == ""), default=0)
            or grouped_images
        )
        has_any_cameras = bool(groups) and (total_images > 0 or bool(folder_groups))
        rows_spec = []
        if has_any_cameras or has_global:
            all_meta = (
                tr("training_params.camera_masks_images").format(count=f"{total_images:,}")
                if total_images > 0
                else ""
            )
            rows_spec.append(("", tr("training_params.camera_masks_all"), all_meta, has_any_cameras))
        for g in folder_groups:
            key = str(g.get("key", ""))
            w_px = int(g.get("width", 0))
            h_px = int(g.get("height", 0))
            count = int(g.get("image_count", 0))
            count_txt = tr("training_params.camera_masks_images").format(count=f"{count:,}")
            meta = f"{w_px}×{h_px} · {count_txt}" if w_px > 0 and h_px > 0 else count_txt
            rows_spec.append((key, key, meta, True))
        known_keys = {cam_key for cam_key, _, _, _ in rows_spec}
        for item in masks:
            cam_key = str(item.get("camera", ""))
            if cam_key not in known_keys:
                known_keys.add(cam_key)
                if not cam_key:
                    label = tr("training_params.camera_masks_all")
                elif cam_key.isdigit():
                    label = tr("training_params.camera_masks_camera_id").format(id=cam_key)
                else:
                    label = cam_key
                rows_spec.append((cam_key, label, "", False))

        html_parts = []
        add_bindings = []
        rm_bindings = []
        for group_idx, (cam_key, label, meta, allow_add) in enumerate(rows_spec):
            add_btn_html = ""
            if allow_add:
                add_id = f"training-cam-mask-add-{group_idx}"
                add_bindings.append((add_id, cam_key))
                add_btn_html = (
                    f'<button type="button" class="btn btn--secondary camera-mask-add-btn"'
                    f' id="{add_id}"{disabled}>{add_label}</button>'
                )
            files_html = []
            for mask_idx, item in enumerate(masks):
                if str(item.get("camera", "")) != cam_key:
                    continue
                file_path = str(item.get("file", ""))
                file_name = html_lib.escape(os.path.basename(file_path))
                full_title = html_lib.escape(file_path, quote=True)
                rm_id = f"training-cam-mask-rm-{mask_idx}"
                rm_bindings.append((rm_id, mask_idx))
                files_html.append(
                    f'<div class="camera-mask-file-row" title="{full_title}">'
                    f'<span class="camera-mask-file-name">{file_name}</span>'
                    f'<button type="button" class="camera-mask-remove-btn" id="{rm_id}"'
                    f'{rm_title} aria-label="{rm_label}"{disabled}>&#215;</button>'
                    f'</div>'
                )
            files_block = f'<div class="camera-mask-files">{"".join(files_html)}</div>' if files_html else ""
            meta_html = f'<span class="camera-mask-group-meta">{html_lib.escape(meta)}</span>' if meta else ""
            html_parts.append(
                f'<div class="camera-mask-group">'
                f'<div class="camera-mask-group-head">'
                f'<div class="camera-mask-group-title">'
                f'<span class="camera-mask-group-name">{html_lib.escape(label)}</span>'
                f'{meta_html}'
                f'</div>'
                f'{add_btn_html}'
                f'</div>'
                f'{files_block}'
                f'</div>'
            )

        container.set_inner_rml("".join(html_parts))
        for add_id, cam_key in add_bindings:
            btn = doc.get_element_by_id(add_id)
            if btn is not None:
                def _on_add(ev, key=cam_key):
                    ev.stop_propagation()
                    self._on_add_camera_mask(key)
                btn.add_event_listener("click", _on_add)
        for rm_id, mask_idx in rm_bindings:
            btn = doc.get_element_by_id(rm_id)
            if btn is not None:
                def _on_rm(ev, idx=mask_idx):
                    ev.stop_propagation()
                    self._on_remove_camera_mask(idx)
                btn.add_event_listener("click", _on_rm)
        if self._handle:
            self._handle.dirty("show_camera_masks")
            self._handle.dirty("camera_masks_summary")
        return True

    def _update_color_swatch(self, doc):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        c = tuple(params.bg_color)
        if c == self._last_bg_color:
            return False
        self._last_bg_color = c
        self._sync_render_background_to_training(params)
        self._sync_bg_color_text_bufs(params, preserve_active=True)
        swatch = doc.get_element_by_id("swatch-bg_color")
        if swatch:
            r = w.color_channel_byte(c, 0)
            g = w.color_channel_byte(c, 1)
            b = w.color_channel_byte(c, 2)
            swatch.set_property("background-color", f"rgb({r},{g},{b})")
        if self._handle:
            self._dirty_bg_color_bindings()
        return True

    def on_scene_changed(self, doc):
        self._sync_render_background_to_training()
        self._camera_masks_error = ""
        self._last_camera_masks_gate = None
        self._last_camera_masks_sig = None
        self._cached_camera_groups_key = None
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()

    def on_unmount(self, doc):
        self._unsubscribe_reactive_state()
        self._cancel_deferred_updates()
        doc.remove_data_model("training")
        self._handle = None
        self._last_camera_masks_gate = None
        self._last_camera_masks_sig = None
        self._cached_camera_groups_key = None
        self._pv_bindings = ()
        self._pv_binding_by_prop = {}
        self._pv_publish_pending = []
        self._pv_publish_pending_ids.clear()
        self._pv_publish_scheduled = False
        self._doc = None
        self._escape_revert.clear()
        self._scrub_fields.unmount()
        self._default_reset.unmount()

    def _update_loss_graph(self):
        if not self._loss_graph_el:
            return False
        loss_data = lf.loss_buffer()
        if not loss_data:
            if self._last_loss_signature is None:
                return False
            self._last_loss_signature = None
            lf.push_loss_to_element(self._loss_graph_el, [])
            self._loss_label = ""
            self._loss_tick_max = ""
            self._loss_tick_mid = ""
            self._loss_tick_min = ""
            if self._handle:
                self._handle.dirty("loss_label")
                self._handle.dirty("loss_tick_max")
                self._handle.dirty("loss_tick_mid")
                self._handle.dirty("loss_tick_min")
            return True
        signature = (len(loss_data), float(loss_data[-1]))
        if signature == self._last_loss_signature:
            return False
        self._last_loss_signature = signature
        data_min, data_max = lf.push_loss_to_element(self._loss_graph_el, loss_data)
        self._loss_label = f"{tr('status.loss')}: {loss_data[-1]:.4f}"
        mid = data_min + (data_max - data_min) * 0.5
        tick_values = [data_max, mid, data_min]
        max_abs = max(abs(data_min), abs(data_max))
        fmt = "%.4f" if max_abs < 0.1 else ("%.3f" if max_abs < 1.0 else "%.2f")
        self._loss_tick_max, self._loss_tick_mid, self._loss_tick_min = [
            fmt % val for val in tick_values
        ]
        if self._handle:
            self._handle.dirty("loss_label")
            self._handle.dirty("loss_tick_max")
            self._handle.dirty("loss_tick_mid")
            self._handle.dirty("loss_tick_min")
        return True

    def _update_psnr_graph(self):
        if not self._psnr_graph_el:
            return False
        psnr_data = lf.psnr_buffer()
        if not psnr_data:
            if self._last_psnr_signature is None:
                return False
            self._last_psnr_signature = None
            lf.push_psnr_to_element(self._psnr_graph_el, [])
            self._psnr_label = ""
            self._psnr_tick_max = ""
            self._psnr_tick_mid = ""
            self._psnr_tick_min = ""
            if self._handle:
                self._handle.dirty("psnr_label")
                self._handle.dirty("psnr_tick_max")
                self._handle.dirty("psnr_tick_mid")
                self._handle.dirty("psnr_tick_min")
            return True
        signature = (len(psnr_data), float(psnr_data[-1]))
        if signature == self._last_psnr_signature:
            return False
        self._last_psnr_signature = signature
        data_min, data_max = lf.push_psnr_to_element(self._psnr_graph_el, psnr_data)
        self._psnr_label = f"{tr('status.psnr')}: {psnr_data[-1]:.2f}"
        mid = data_min + (data_max - data_min) * 0.5
        tick_values = [data_max, mid, data_min]
        max_abs = max(abs(data_min), abs(data_max))
        fmt = "%.4f" if max_abs < 0.1 else ("%.3f" if max_abs < 1.0 else "%.2f")
        self._psnr_tick_max, self._psnr_tick_mid, self._psnr_tick_min = [
            fmt % val for val in tick_values
        ]
        if self._handle:
            self._handle.dirty("psnr_label")
            self._handle.dirty("psnr_tick_max")
            self._handle.dirty("psnr_tick_mid")
            self._handle.dirty("psnr_tick_min")
        return True

    def _on_picker_change(self, handle, event, args):
        params = lf.optimization_params()
        if (
            not params
            or not params.has_params()
            or not event
            or not self._color_edit_prop
        ):
            return
        r = float(event.get_parameter("red", "0"))
        g = float(event.get_parameter("green", "0"))
        b = float(event.get_parameter("blue", "0"))
        if self._color_edit_prop == "bg_color":
            self._set_training_bg_color((r, g, b))
        else:
            setattr(params, self._color_edit_prop, (r, g, b))
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()

    def _on_popup_click(self, event):
        self._picker_click_handled = True

    def _on_body_click(self, event):
        if hasattr(self, "_picker_click_handled") and self._picker_click_handled:
            self._picker_click_handled = False
            return
        if hasattr(self, "_popup_el") and self._popup_el:
            self._popup_el.set_class("visible", False)
            self._color_edit_prop = None

    # ── Setters ────────────────────────────────────────────

    def _sync_render_setting(self, prop, val):
        rs = lf.get_render_settings()
        if not rs:
            return
        if prop == "gut":
            rs.set("raster_backend", "3dgut" if val else "3dgs")
            return
        rs.set(prop, val)

    def _set_training_bg_color(self, color):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        normalized = w.normalize_color(color)
        params.bg_color = normalized
        self._sync_render_setting("background_color", normalized)
        return True

    def _sync_render_background_to_training(self, params=None):
        if params is None:
            params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        self._sync_render_setting("background_color", w.normalize_color(params.bg_color))
        return True

    def _set_bool_prop(self, prop, val):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        if not hasattr(params, prop):
            return False
        if prop == "ppisp_freeze_from_sidecar" and val:
            params.ppisp = True
        elif prop == "ppisp" and not val:
            params.ppisp_freeze_from_sidecar = False
        if (
            prop == "enable_eval"
            and val
            and not self._clamp_current_test_every_for_eval()
        ):
            return False
        try:
            setattr(params, prop, val)
        except (ValueError, TypeError, RuntimeError) as e:
            lf.logger.warning(str(e))
            return False
        if prop == "enable_eval" and val:
            self._add_save_steps_to_eval_steps(params)
        if prop in RENDER_SYNC:
            self._sync_render_setting(RENDER_SYNC[prop], val)
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()
        return True

    def _set_ppisp_sidecar_path(self, val):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        params.ppisp_sidecar_path = str(val)
        if self._handle:
            self._handle.dirty_all()

    def _refresh_strategy_values(self):
        if not self._handle:
            return
        self._sync_text_bufs()
        self._handle.dirty_all()
        self._request_reactive_update()

    def _set_strategy(self, val):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        if val == params.strategy:
            return
        if val == "igs+" and params.gut:
            btn_gut = tr("training.conflict.btn_disable_gut")
            btn_cancel = tr("training.conflict.btn_cancel")

            def _on_conflict(button, _gut=btn_gut, _val=val):
                p = lf.optimization_params()
                if button == _gut:
                    p.gut = False
                    self._sync_render_setting("gut", False)
                    p.set_strategy(_val)
                    self._refresh_strategy_values()

            lf.ui.confirm_dialog(
                tr("training.error.strategy_gut_title"),
                _localized_backend_conflict_message("igs_plus"),
                [btn_gut, btn_cancel],
                _on_conflict,
            )
        else:
            params.set_strategy(val)
            self._refresh_strategy_values()

    def _set_int_param(self, prop, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        try:
            value = int(val_str)
            if value != getattr(params, prop):
                setattr(params, prop, value)
        except (ValueError, TypeError):
            pass

    def _set_mask_mode(self, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        try:
            mode_value = int(val_str)
            params.mask_mode = lf.MaskMode(mode_value)
        except (ValueError, TypeError):
            return False
        if mode_value != 0:
            refresh_scene_sidecars()
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()
        return True

    def _set_eval_report(self, headline, also_scored):
        params = lf.optimization_params()
        if not params or not params.has_params() or headline not in EVAL_PIXEL_SETS:
            return
        value = _eval_report_value(headline, also_scored)
        if value == params.eval_mask_report:
            return
        params.eval_mask_report = value
        if self._handle:
            self._handle.dirty_all()

    def _set_eval_also_scored(self, pixel_set, scored):
        sets = _eval_report_sets(lf.optimization_params())
        also_scored = set(sets[1:]) - {pixel_set}
        if scored:
            also_scored.add(pixel_set)
        self._set_eval_report(sets[0], also_scored)

    def _set_training_profile(self, val_str):
        if not self._can_edit_parameters():
            return
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        value = _training_profile_or_default(val_str)
        if value == _training_profile_or_default(getattr(params, "training_profile", DEFAULT_TRAINING_PROFILE)):
            return
        if hasattr(params, "apply_training_profile"):
            params.apply_training_profile(value)
        else:
            params.training_profile = value
        self._refresh_strategy_values()

    def _set_training_schedule(self, val_str):
        if not self._can_edit_parameters():
            return
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        if val_str == params.training_schedule:
            return
        params.training_schedule = val_str
        self._refresh_strategy_values()

    def _set_depth_loss_mode(self, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        value = _depth_loss_mode_or_default(val_str)
        if value == params.depth_loss_mode:
            return
        params.depth_loss_mode = value
        if self._handle:
            self._handle.dirty_all()

    def _set_bg_mode(self, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        try:
            params.bg_mode = lf.BackgroundMode(int(val_str))
        except (ValueError, TypeError):
            return False
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()
        return True

    def _set_resize_factor(self, val_str):
        d = lf.dataset_params()
        if not d or not d.has_params():
            return
        try:
            d.resize_factor = int(val_str)
        except (ValueError, TypeError, RuntimeError):
            pass

    def _set_sharpen_kernel(self, val_str):
        d = lf.dataset_params()
        value = str(val_str or "")
        if not d or not d.has_params() or value not in SHARPEN_KERNELS or value == d.sharpen_kernel:
            return
        try:
            d.sharpen_kernel = value
        except (ValueError, RuntimeError):
            return
        if self._handle:
            self._handle.dirty_all()

    @staticmethod
    def _can_edit_parameters():
        # A finished run resets on Start, so its parameters stay editable; the
        # backend selector follows _can_edit_configuration.
        return _trainer_run_is_finished() or (
            RuntimeState.trainer_state.value == "ready" and RuntimeState.iteration.value == 0)

    def _reset_default(self, prop):
        params = lf.optimization_params()
        if params is None or not params.has_params():
            return None
        if prop != "keep_all_checkpoints" and not self._can_edit_parameters():
            return None
        # Preserve the coupled-step lock, even if an event is dispatched directly.
        if self._step_scaling_auto_effective() and any(
                run.disabled_condition_id == "step_scaling_params_locked" and prop in run.prop_ids
                for run in property_view.RUNS):
            return None
        if prop == "bg_color":
            return params.builtin_default(prop)
        if prop == "training_schedule":
            return params.builtin_default(prop) if _supports_training_schedule(params) else None
        if prop == "gut" and params.strategy == "igs+":
            return None
        info = params.prop_info(prop)
        if info.get("readonly") or prop in ("strategy", "raster_backend", "steps_scaler"):
            return None
        return params.builtin_default(prop)

    def _apply_reset(self, prop, value):
        # Recheck runtime locks at commit time rather than trusting DOM state.
        if self._reset_default(prop) is None:
            return False
        self._scrub_fields.prepare_reset(prop)
        params = lf.optimization_params()
        if prop == "training_schedule":
            # Every step follows the schedule, so apply it instead of writing one value.
            self._set_training_schedule(value)
            return params.training_schedule == value
        committed = (-1.0 if property_view.canonical_strategy_name(params.strategy) == "mrnf"
                     and prop in ("grow_fraction", "shs_lr") else value)
        if prop == "bg_color":
            accepted = self._set_training_bg_color(value)
        elif (
            prop == "iterations"
            and not params.temporal_training
            and bool(getattr(params, "auto_schedule_locked", False))
        ):
            target = int(committed)
            current = max(1, int(getattr(params, "iterations", 0)))
            if target <= 0 or (
                RuntimeState.training_state.value == "paused"
                and target <= RuntimeState.iteration.value
            ):
                accepted = False
            elif target == current:
                accepted = True
            else:
                try:
                    params.set_scaled_iterations(target, manual_override=True)
                    accepted = True
                except (ValueError, TypeError, OverflowError, RuntimeError):
                    accepted = False
        else:
            accepted = self._set_property_view_value(prop, committed)
        if not accepted:
            return False
        binding = self._pv_binding_by_prop.get(prop)
        if binding is not None:
            binding.finish_edit(prop)
        reconciled_iterations = False
        if prop == "iterations" and not params.temporal_training:
            try:
                reconciled_iterations = bool(
                    params.clear_auto_schedule_manual_override_and_reconcile()
                )
            except ValueError as error:
                lf.ui.message_dialog(
                    tr("status.error"), str(error), style="error"
                )
                return False
        self._sync_text_bufs()
        if self._handle:
            self._handle.dirty_all()
        params = lf.optimization_params()
        if prop == "bg_color":
            self._escape_revert.rebase([BG_COLOR_HEX_KEY] + [key for key, _ in BG_COLOR_CHANNELS])
            return values_match(params.bg_color, value)
        if reconciled_iterations:
            return True
        return values_match(params.get(prop), value)

    def _set_property_view_value(self, prop, value):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        if prop in property_view.BOOL_PROPS:
            updated = self._set_bool_prop(prop, bool(value))
            if updated and prop == "random":
                lf.ui.request_redraw()
            return updated
        if prop == "mask_mode":
            return self._set_mask_mode(value)
        if prop == "bg_mode":
            return self._set_bg_mode(value)
        if prop == "iterations":
            return self._set_iterations(params, int(value))
        try:
            params.set(prop, value)
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return False
        if prop in {
            "init_extent",
            "init_origin_x",
            "init_origin_y",
            "init_origin_z",
        }:
            lf.ui.request_redraw()
        return True

    def _set_iterations(self, params, val):
        if val <= 0:
            return False
        if (RuntimeState.training_state.value == "paused"
                and val <= RuntimeState.iteration.value):
            return False
        if not self._step_scaling_auto_effective():
            params.iterations = val
            return True

        current = max(1, int(getattr(params, "iterations", 0)))
        if current == val:
            return True

        params.set_scaled_iterations(val, manual_override=True)
        if self._handle:
            self._sync_text_bufs()
            self._handle.dirty_all()
        return True

    def _set_ppisp_activation_step(self, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        text = str(val_str).strip()
        if not text:
            return False
        if text.lower() == "auto":
            params.ppisp_controller_activation_step = -1
            return True
        try:
            parsed = int(_parse_num(text, int))
            params.ppisp_controller_activation_step = -1 if parsed < 0 else parsed
        except (ValueError, TypeError):
            return False
        return True

    def _set_eval_mask_spec(self, val_str):
        p = lf.optimization_params()
        if not p or not p.has_params():
            return False
        previous = p.eval_mask
        p.eval_mask = str(val_str).strip()
        if "eval_mask" in (p.validate() or ""):
            p.eval_mask = previous
            return False
        if self._handle:
            self._handle.dirty_all()
        return True

    def _set_max_width(self, val_str):
        d = lf.dataset_params()
        if not d or not d.has_params():
            return False
        try:
            val = int(_parse_num(str(val_str), int))
            if val >= 0:
                d.max_width = val
                return True
        except (ValueError, TypeError, RuntimeError):
            return False
        return False

    def _set_dataloader_seed(self, val_str):
        d = lf.dataset_params()
        if not d or not d.has_params():
            return False
        try:
            val = int(_parse_num(str(val_str), int))
            if 0 <= val <= 2147483647:
                d.dataloader_seed = val
                return True
        except (ValueError, TypeError, RuntimeError):
            return False
        return False

    def _active_camera_count(self):
        get_scene = getattr(lf, "get_scene", None)
        if not callable(get_scene):
            return None
        try:
            scene = get_scene()
        except (AttributeError, RuntimeError, TypeError):
            return None
        if scene is None:
            return None
        try:
            return max(0, int(getattr(scene, "active_camera_count")))
        except (AttributeError, TypeError, ValueError):
            return None

    def _test_every_max(self):
        camera_count = self._active_camera_count()
        return max(1, camera_count if camera_count is not None else 100)

    def _eval_requires_training_split(self):
        params = lf.optimization_params()
        return bool(
            params
            and params.has_params()
            and getattr(params, "enable_eval", False)
            and not getattr(params, "eval_all", False)
        )

    def _coerce_test_every_for_current_eval_split(self, val):
        camera_count = self._active_camera_count()
        if camera_count is not None and camera_count < 2:
            return None
        return max(2, val)

    def _clamp_current_test_every_for_eval(self):
        d = lf.dataset_params()
        if not d or not d.has_params():
            return True
        val = max(1, min(self._test_every_max(), int(getattr(d, "test_every", 8))))
        val = self._coerce_test_every_for_current_eval_split(val)
        if val is None:
            return False
        if getattr(d, "test_every", None) != val:
            try:
                d.test_every = val
            except RuntimeError:
                return False
            self._text_bufs["test_every_str"] = f"{val:,}"
        return True

    def _set_test_every(self, val_str):
        d = lf.dataset_params()
        if not d or not d.has_params():
            return False
        try:
            val = int(_parse_num(str(val_str), int))
            max_val = self._test_every_max()
            if not (1 <= val <= max_val):
                return False
            if self._eval_requires_training_split():
                val = self._coerce_test_every_for_current_eval_split(val)
                if val is None:
                    return False
            d.test_every = val
            return True
        except (ValueError, TypeError, RuntimeError):
            return False
        return False

    def _set_new_step_val(self, val_str):
        try:
            self._new_save_step = max(1, int(_parse_num(str(val_str), int)))
        except (ValueError, TypeError):
            return False
        return True

    @staticmethod
    def _slider_params(prop):
        return lf.dataset_params() if prop in DATASET_SLIDER_PROPS else lf.optimization_params()

    def _set_slider_prop(self, prop, val):
        params = self._slider_params(prop)
        if not params or not params.has_params():
            return
        # Dataset settings are locked while training runs.
        if prop in DATASET_SLIDER_PROPS and not params.can_edit():
            return
        try:
            value = float(val)
            current = getattr(params, prop)
            # Range controls can echo a rounded float when a saved value is bound.
            if value == current or abs(value - current) <= 1e-6:
                return
            params.set(prop, value)
            if self._handle:
                self._handle.dirty(prop)
        except (ValueError, TypeError):
            pass

    def _get_scrub_value(self, prop):
        params = self._slider_params(prop)
        if not params or not params.has_params():
            spec = SCRUB_FIELD_DEFS[prop]
            return spec.min_value
        return float(getattr(params, prop, 0.0))

    def _set_scrub_value(self, prop, value):
        self._set_slider_prop(prop, value)

    def _set_bg_color_hex(self, hex_val):
        color = w.hex_to_color(hex_val)
        if color is not None and self._set_training_bg_color(color):
            return True
        return False

    def _set_bg_color_channel(self, key, val_str):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return False
        parsed = w.parse_color_channel(val_str)
        if parsed is None:
            return False
        channel_index = BG_COLOR_CHANNEL_INDEX.get(key)
        if channel_index is None:
            return False
        color = list(w.normalize_color(params.bg_color))
        color[channel_index] = parsed
        return self._set_training_bg_color(color)

    # ── Event handlers ─────────────────────────────────────

    def _on_num_step(self, handle, event, args):
        if len(args) < 2:
            return
        prop = str(args[0])
        direction = int(args[1])
        self._apply_num_step(prop, direction)
        now = time.monotonic()
        self._step_repeat_prop = prop
        self._step_repeat_dir = direction
        self._step_repeat_start = now
        self._step_repeat_last = now
        self._schedule_deferred_update(0.15)

    def _on_number_input_change(self, event):
        if not event.get_bool_parameter("linebreak", False):
            return
        target = event.current_target()
        if target is None:
            return
        self._commit_number_input_key(target.get_attribute("data-value", ""))

    def _on_number_input_blur(self, event):
        target = event.current_target()
        if target is None:
            return
        self._commit_number_input_key(target.get_attribute("data-value", ""))

    def _on_pv_number_input_focus(self, _handle, event, args):
        if not args:
            return
        binding = self._pv_binding_by_prop.get(str(args[0]))
        if binding is None:
            return
        target = event.current_target()
        if target is not None:
            try:
                target.select()
            except Exception:
                pass
        binding.begin_edit(str(args[0]))

    def _on_pv_number_input_change(self, _handle, event, args):
        if not args:
            return
        prop = str(args[0])
        binding = self._pv_binding_by_prop.get(prop)
        if binding is None:
            return
        binding.update_draft(
            prop,
            args[1] if len(args) > 1 else event.get_parameter("value", ""),
        )
        if event.get_bool_parameter("linebreak", False):
            binding.commit(prop)

    def _on_pv_number_input_blur(self, _handle, _event, args):
        if not args:
            return
        prop = str(args[0])
        binding = self._pv_binding_by_prop.get(prop)
        if binding is None:
            return
        if len(args) > 1:
            binding.update_draft(prop, args[1])
        binding.commit(prop)
        binding.finish_edit(prop)

    def _on_pv_number_input_escape(self, _handle, event, args):
        if not args:
            return
        binding = self._pv_binding_by_prop.get(str(args[0]))
        if binding is not None and binding.cancel_edit(str(args[0])):
            event.stop_propagation()

    # Exposure correction replaces the standalone bilateral grid and PPISP
    # (validation rejects the combination), so checking one side unchecks
    # the other instead of surfacing the conflict at training start.
    _APPEARANCE_EXCLUSIVE = {
        "use_exposure_correction": (
            "use_bilateral_grid",
            "ppisp",
            "ppisp_use_controller",
            "ppisp_freeze_from_sidecar",
        ),
        "use_bilateral_grid": ("use_exposure_correction",),
        "ppisp": ("use_exposure_correction",),
        "ppisp_use_controller": ("use_exposure_correction",),
        "ppisp_freeze_from_sidecar": ("use_exposure_correction",),
    }

    def _on_pv_value_change(self, _handle, _event, args):
        if len(args) < 2:
            return
        prop = str(args[0])
        binding = self._pv_binding_by_prop.get(prop)
        if binding is not None:
            if binding.set_value(prop, args[1]) is False:
                return
            if bool(args[1]):
                for other in self._APPEARANCE_EXCLUSIVE.get(prop, ()):
                    other_binding = self._pv_binding_by_prop.get(other)
                    if other_binding is not None:
                        other_binding.set_value(other, False)
                # The enable flag is authoritative; opening its settings is a UI effect.
                # Depth, normal and sparsity settings show inline in the base block.
                sections = {
                    "use_bilateral_grid": "appearance", "ppisp": "appearance",
                    "use_exposure_correction": "appearance",
                    "random": "init", "enable_eval": "evaluation",
                }
                section = sections.get(prop)
                params = lf.optimization_params()
                if section and params and getattr(params, prop, False):
                    self._collapsed.discard("advanced_params")
                    self._collapsed.discard(section)
                    self._sync_section_states()

    def _on_pv_search_clear(self, *_args):
        self._set_property_search_query("")

    def _queue_pv_publish(self, binding):
        binding_id = id(binding)
        if binding_id not in self._pv_publish_pending_ids:
            self._pv_publish_pending_ids.add(binding_id)
            self._pv_publish_pending.append(binding)
        if self._pv_publish_scheduled:
            return
        self._pv_publish_scheduled = True

        def publish_after_event():
            self._flush_pv_publish()

        scheduler = getattr(lf.ui, "schedule_on_ui_thread", None)
        if scheduler is None:
            scheduler = getattr(lf.ui, "_run_on_ui_thread", None)
        if callable(scheduler):
            scheduler(publish_after_event)
        else:
            self._request_reactive_update()

    def _flush_pv_publish(self):
        if not self._pv_publish_pending:
            self._pv_publish_scheduled = False
            return False
        pending = self._pv_publish_pending
        self._pv_publish_pending = []
        self._pv_publish_pending_ids.clear()
        self._pv_publish_scheduled = False
        active_ids = {id(binding) for binding in self._pv_bindings}
        published = False
        for binding in pending:
            if id(binding) in active_ids:
                binding.publish()
                published = True
        if published:
            # A worker may reject an edit between publication and the next
            # update, restoring the same values as the previous snapshot.
            self._last_backend_controls = None
            self._dirty_property_search_models()
            self._sync_section_states()
        return published

    def _dirty_property_search_models(self):
        if not self._handle:
            return
        for key in (
            "pv_search_query",
            "pv_search_active",
            *property_view.SEARCH_VISIBILITY_MODEL_KEYS,
            *("pv_show_" + name for name in self._BESPOKE_SEARCH),
        ):
            self._handle.dirty(key)

    def _on_color_channel_input_change(self, event):
        if not event.get_bool_parameter("linebreak", False):
            return
        target = event.current_target()
        if target is None:
            return
        self._commit_bg_color_text_key(target.get_attribute("data-value", ""))

    def _on_color_channel_input_blur(self, event):
        target = event.current_target()
        if target is None:
            return
        self._commit_bg_color_text_key(target.get_attribute("data-value", ""))

    def _on_bg_color_hex_change(self, event):
        if not event.get_bool_parameter("linebreak", False):
            return
        self._commit_bg_color_text_key(BG_COLOR_HEX_KEY)

    def _on_bg_color_hex_blur(self, event):
        self._commit_bg_color_text_key(BG_COLOR_HEX_KEY)

    def _on_step_scaling_lock_toggle(self, *_args):
        self._set_auto_scale_steps_locked(not self._step_scaling_auto_effective())

    def _apply_num_step(self, prop, direction):
        binding = self._pv_binding_by_prop.get(prop)
        if binding is not None:
            binding.step(prop, direction)
            return

        if prop == "ppisp_activation_step":
            params = lf.optimization_params()
            if not params or not params.has_params():
                return
            current = _display_ppisp_activation_step(params)
            new_val = max(0, current + 100 * direction)
            params.ppisp_controller_activation_step = new_val
            self._text_bufs["ppisp_activation_step_str"] = f"{new_val:,}"
            self._ppisp_activation_step_edited = False
            if self._handle:
                self._handle.dirty("ppisp_activation_step_str")
        elif prop == "max_width":
            d = lf.dataset_params()
            if not d or not d.has_params():
                return
            new_val = max(0, d.max_width + 16 * direction)
            d.max_width = new_val
            self._text_bufs["max_width_str"] = f"{new_val:,}"
            if self._handle:
                self._handle.dirty("max_width_str")
        elif prop == "dataloader_seed":
            d = lf.dataset_params()
            if not d or not d.has_params():
                return
            current = int(getattr(d, "dataloader_seed", 42))
            new_val = max(0, min(2147483647, current + direction))
            d.dataloader_seed = new_val
            self._text_bufs["dataloader_seed_str"] = str(new_val)
            if self._handle:
                self._handle.dirty("dataloader_seed_str")
        elif prop == "test_every":
            d = lf.dataset_params()
            if not d or not d.has_params():
                return
            max_test_every = self._test_every_max()
            new_val = max(1, min(max_test_every, d.test_every + direction))
            if self._eval_requires_training_split():
                new_val = self._coerce_test_every_for_current_eval_split(new_val)
                if new_val is None:
                    return
            d.test_every = new_val
            self._text_bufs["test_every_str"] = f"{new_val:,}"
            if self._handle:
                self._handle.dirty("test_every_str")
        elif prop == "new_step":
            self._new_save_step = max(1, self._new_save_step + 100 * direction)
            self._text_bufs["new_step_str"] = f"{self._new_save_step:,}"
            if self._handle:
                self._handle.dirty("new_step_str")

    def _on_step_mouseup(self, event):
        self._step_repeat_prop = None

    def _update_step_repeat(self):
        if not self._step_repeat_prop:
            return False
        now = time.monotonic()
        if now - self._step_repeat_start < 0.15:
            self._schedule_deferred_update(0.15 - (now - self._step_repeat_start))
            return False
        if now - self._step_repeat_last < 0.01:
            self._schedule_deferred_update(0.01 - (now - self._step_repeat_last))
            return False
        self._step_repeat_last = now
        self._apply_num_step(self._step_repeat_prop, self._step_repeat_dir)
        self._schedule_deferred_update(0.01)
        return True

    def _get_section_elements(self, name):
        if not self._doc:
            return None, None, None
        dom_name = name.replace("_", "-")
        header = self._doc.get_element_by_id(f"hdr-{dom_name}")
        arrow = self._doc.get_element_by_id(f"arrow-{dom_name}")
        content = self._doc.get_element_by_id(f"sec-{dom_name}")
        return header, arrow, content

    def _sync_section_states(self):
        search_active = bool(self._pv_search_query.strip())
        for name in SECTIONS:
            header, arrow, content = self._get_section_elements(name)
            if content:
                search_expanded = search_active and property_view.section_is_visible(
                    self._pv_bindings, name, self._bespoke_section_visible
                )
                w.sync_section_state(
                    content,
                    name not in self._collapsed or search_expanded,
                    header,
                    arrow,
                )

    def _on_toggle_section(self, handle, event, args):
        del handle, event
        if not args:
            return
        name = str(args[0])
        if self._pv_search_query.strip() and property_view.section_is_visible(
            self._pv_bindings, name, self._bespoke_section_visible
        ):
            self._sync_section_states()
            return
        expanding = name in self._collapsed
        if expanding:
            self._collapsed.discard(name)
        else:
            self._collapsed.add(name)

        header, arrow, content = self._get_section_elements(name)
        if content:
            w.animate_section_toggle(content, expanding, arrow, header_element=header)

    def _on_color_click(self, handle, event, args):
        if not args:
            return
        prop_id = str(args[0])
        if self._color_edit_prop == prop_id:
            self._color_edit_prop = None
            if hasattr(self, "_popup_el") and self._popup_el:
                self._popup_el.set_class("visible", False)
        else:
            self._color_edit_prop = prop_id
            if hasattr(self, "_popup_el") and self._popup_el and event:
                mx = int(float(event.get_parameter("mouse_x", "0")))
                my = int(float(event.get_parameter("mouse_y", "0")))
                left = max(0, mx - 210)
                self._popup_el.set_property("left", f"{left}px")
                self._popup_el.set_property("top", f"{my + 2}px")
                self._popup_el.set_class("visible", True)
                handle.dirty("picker_r")
                handle.dirty("picker_g")
                handle.dirty("picker_b")
            self._picker_click_handled = True

    def _on_action(self, handle, event, args):
        if not args:
            return
        action = str(args[0])

        if action == "start":
            self._action_start()
        elif action == "open_capture_frame":
            if not lf._open_capture_frame_as_dataset():
                lf.ui.message_dialog(
                    tr("status.error"),
                    tr("training_panel.open_capture_frame_unavailable"),
                    style="error",
                )
        elif action == "pause":
            lf.pause_training()
        elif action == "resume":
            if _training_session_state().get("restoring"):
                return
            if _restore_stored_session_then_start():
                return
            lf.resume_training()
        elif action == "stop":
            lf.stop_training()
        elif action == "reset":
            self._action_reset()
        elif action == "clear":
            lf.new_project()
            if self._handle:
                self._sync_text_bufs()
                self._handle.dirty_all()
        elif action == "switch_edit":
            session = _training_session_state()
            if session.get("hydrated") and session.get("available"):
                n = int(session.get("iteration") or 0)
                btn_ok = tr("common.ok")
                btn_cancel = tr("common.cancel")

                def _on_edit(button, _ok=btn_ok):
                    if button == _ok:
                        lf.switch_to_edit_mode()

                lf.ui.confirm_dialog(
                    tr("training_panel.edit_mode_discards_session_title"),
                    tr("training_panel.edit_mode_discards_session").replace(
                        "{n}", f"{n:,}"
                    ),
                    [btn_ok, btn_cancel],
                    _on_edit,
                )
            else:
                lf.switch_to_edit_mode()
        elif action == "save_project":
            lf.project_save()
            self._mark_project_saved()
        elif action == "browse_bg":
            selected = lf.ui.open_image_dialog("")
            if selected:
                params = lf.optimization_params()
                if params and params.has_params():
                    params.bg_image_path = selected
                    if self._handle:
                        self._sync_text_bufs()
                        self._handle.dirty_all()
        elif action == "clear_bg":
            params = lf.optimization_params()
            if params and params.has_params():
                params.bg_image_path = ""
                if self._handle:
                    self._sync_text_bufs()
                    self._handle.dirty_all()
        elif action == "browse_eval_mask":
            self._text_bufs["eval_mask_spec_str"] = None
            params = lf.optimization_params()
            start_dir = ""
            if params and params.has_params() and os.path.isabs(params.eval_mask):
                start_dir = os.path.dirname(params.eval_mask)
            selected = lf.ui.open_mesh_file_dialog(start_dir)
            if selected and params and params.has_params():
                params.eval_mask = selected
                if self._handle:
                    self._handle.dirty_all()
        elif action == "browse_eval_mask_folder":
            self._text_bufs["eval_mask_spec_str"] = None
            params = lf.optimization_params()
            start_dir = ""
            if params and params.has_params() and params.eval_mask.startswith("masks:"):
                start_dir = params.eval_mask[len("masks:"):]
            selected = lf.ui.open_folder_dialog(tr("training_params.eval_mask_folder"), start_dir)
            if selected and params and params.has_params():
                params.eval_mask = "masks:" + selected
                if self._handle:
                    self._handle.dirty_all()
        elif action == "use_cropbox_eval_mask":
            self._text_bufs["eval_mask_spec_str"] = None
            params = lf.optimization_params()
            if params and params.has_params():
                params.eval_mask = "cropbox"
                if self._handle:
                    self._handle.dirty_all()
        elif action == "browse_noise_infill_mesh":
            params = lf.optimization_params()
            start_dir = ""
            if params and params.has_params() and os.path.isabs(params.noise_infill_mesh):
                start_dir = os.path.dirname(params.noise_infill_mesh)
            selected = lf.ui.open_mesh_file_dialog(start_dir)
            if selected and params and params.has_params():
                params.noise_infill_mesh = selected
                if self._handle:
                    self._handle.dirty_all()
        elif action == "clear_noise_infill_mesh":
            params = lf.optimization_params()
            if params and params.has_params():
                params.noise_infill_mesh = ""
                params.eval_green_infill = params.eval_green_infill and _green_infill_mesh_available(params)
                if self._handle:
                    self._handle.dirty_all()
        elif action == "clear_eval_mask":
            self._text_bufs["eval_mask_spec_str"] = None
            params = lf.optimization_params()
            if params and params.has_params():
                params.eval_mask = ""
                params.eval_mask_report = ""
                params.eval_green_infill = params.eval_green_infill and _green_infill_mesh_available(params)
                if self._handle:
                    self._handle.dirty_all()
        elif action == "clear_ppisp_sidecar":
            params = lf.optimization_params()
            if params and params.has_params():
                params.ppisp_sidecar_path = ""
                if self._handle:
                    self._handle.dirty_all()
        elif action == "browse_ppisp_sidecar":
            params = lf.optimization_params()
            start_dir = ""
            if params and params.has_params() and params.ppisp_sidecar_path:
                start_dir = params.ppisp_sidecar_path
            selected = lf.ui.open_ppisp_file_dialog(start_dir)
            if selected and params and params.has_params():
                params.ppisp = True
                params.ppisp_freeze_from_sidecar = True
                params.ppisp_sidecar_path = selected
                if self._handle:
                    self._handle.dirty_all()
        elif action == "add_step":
            params = lf.optimization_params()
            if params and params.has_params() and self._new_save_step > 0:
                params.add_save_step(self._new_save_step)
                if params.enable_eval:
                    self._add_save_steps_to_eval_steps(params)
                self._refresh_save_steps_model(params)

    def _action_reset(self):
        # Reset replaces the trainer from the dataset; it never hydrates the stored checkpoint.
        def _reset(_stop_training):
            lf.reset_training()

        confirm_discard_work_then(
            tr("training_panel.reset"),
            _reset,
            ask_stop_training=False,
        )

    def _action_start(self):
        if _training_session_state().get("restoring"):
            return
        if _restore_stored_session_then_start():
            return
        params = lf.optimization_params()

        # Recheck before asking overwrite/save consent, including direct events.
        if self._validation_error():
            self._start_after_consent()
            return

        if params and params.has_params() and params.enable_eval:
            self._add_save_steps_to_eval_steps(params)

        conflict = lf.training_start_overwrite_conflict()
        if conflict is not None:
            self._show_overwrite_dialog(int(conflict))
            return

        self._start_after_consent()

    def _start_after_consent(self):
        # Consent starts a new run. A finished trainer cannot accept Start
        # until Reset returns it to a fresh dataset.
        if _trainer_run_is_finished():
            lf.reset_training()
        params = lf.optimization_params()
        error = self._validation_error()
        if error:
            raw_context = getattr(params, "backend_conflict_context", {})
            context = raw_context if isinstance(raw_context, dict) else {}
            conflict = str(
                context.get("id") or getattr(params, "backend_conflict", "")
            )
            conflict_message = str(
                getattr(params, "backend_conflict_message", "")
            )
            is_backend_conflict = bool(
                conflict and conflict_message and error == conflict_message
            )
            localized_conflict_message = (
                _localized_backend_conflict_message(
                    conflict,
                    backend=context.get("backend", "3DGUT"),
                    fallback_backend=context.get("fallback_backend", "3DGS"),
                    feature_fallback=context.get("feature", ""),
                )
                if is_backend_conflict
                else ""
            )
            if is_backend_conflict and conflict == "igs_plus":
                btn_mcmc = tr("training.conflict.btn_use_mcmc")
                btn_gut = tr("training.conflict.btn_disable_gut")
                btn_cancel = tr("training.conflict.btn_cancel")

                def _on_conflict(button, _mcmc=btn_mcmc, _gut=btn_gut):
                    current = lf.optimization_params()
                    if not current or not current.has_params():
                        return
                    if button == _mcmc:
                        # Repair the preset being left as well as the active one.
                        # Otherwise the inactive IGS+ preset prevents PRMS saves.
                        current.gut = False
                        current.set_strategy("mcmc")
                        current.gut = True
                    elif button == _gut:
                        current.gut = False
                        self._sync_render_setting("gut", False)
                    else:
                        return
                    self._refresh_strategy_values()
                    self._start_after_consent()

                lf.ui.confirm_dialog(
                    tr("training.error.strategy_gut_title"),
                    localized_conflict_message,
                    [btn_mcmc, btn_gut, btn_cancel],
                    _on_conflict,
                )
                return

            message = (
                localized_conflict_message
                if is_backend_conflict
                else error
            )
            lf.ui.message_dialog(
                tr("training.error.strategy_gut_title")
                if is_backend_conflict
                else tr("status.error"),
                message,
                style="error",
            )
        elif self._should_offer_pc_save():
            self._show_save_pc_dialog()
        else:
            self._check_distortion_and_start()

    def _check_distortion_and_start(self):
        params = lf.optimization_params()
        scene = lf.get_scene()
        if (
            params is not None
            and params.has_params()
            and not (params.undistort or params.gut)
            and scene is not None
            and scene.has_active_distorted_cameras()
        ):
            can_undistort = scene.can_undistort_active_cameras()
            can_gut = (
                params.strategy != "igs+"
                and not getattr(params, "pose_opt", False)
                and not getattr(params, "color_variance_weight", 0)
                and scene.can_use_gut_active_cameras()
            )
            if not (can_undistort or can_gut):
                lf.ui.message_dialog(
                    tr("status.error"), tr("training.distorted_warning.unsupported"), style="error"
                )
                return
            btn_undistort = tr("training.distorted_warning.btn_undistort")
            btn_gut = tr("training.distorted_warning.btn_gut")
            btn_cancel = tr("training.conflict.btn_cancel")

            buttons = []
            if can_undistort:
                buttons.append(btn_undistort)
            if can_gut:
                buttons.append(btn_gut)
            buttons.append(btn_cancel)

            def _on_result(button, _u=btn_undistort, _g=btn_gut):
                if button == _u:
                    p = lf.optimization_params()
                    if p and p.has_params():
                        p.undistort = True
                        try:
                            p.reconcile_auto_schedule()
                        except ValueError as error:
                            lf.ui.message_dialog(
                                tr("status.error"), str(error), style="error"
                            )
                            return
                    if self._handle:
                        self._handle.dirty_all()
                    lf.start_training()
                elif button == _g:
                    p = lf.optimization_params()
                    if p and p.has_params():
                        p.gut = True
                        self._sync_render_setting("gut", True)
                    if self._handle:
                        self._handle.dirty_all()
                    if self._validation_error():
                        # Shows the backend conflict dialog for the GUT choice.
                        self._start_after_consent()
                    else:
                        lf.start_training()

            lf.ui.confirm_dialog(
                tr("training.distorted_warning.title"),
                tr("training.distorted_warning.message"),
                buttons,
                _on_result,
                style="warning",
            )
            return

        lf.start_training()

    def _show_overwrite_dialog(self, conflict):
        btn_overwrite = tr("training.overwrite.btn_overwrite_start")
        btn_save_as = tr("training.overwrite.btn_save_as_start")
        btn_cancel = tr("training.conflict.btn_cancel")

        def _on_result(button, _o=btn_overwrite, _s=btn_save_as):
            if button == _o:
                self._start_after_consent()
            elif button == _s:
                self._save_as_then_start()

        if conflict >= 0:
            title = tr("training.overwrite.title")
            message = tr("training.overwrite.message").format(iteration=conflict)
        else:
            title = tr("training.overwrite.existing_title")
            message = tr("training.overwrite.existing_message")

        lf.ui.confirm_dialog(
            title,
            message,
            [btn_overwrite, btn_save_as, btn_cancel],
            _on_result,
        )

    def _project_is_bound(self):
        return _project_has_path()

    def _save_as_then_start(self):
        accepted = _invoke_project_save_as(fresh_training_start=True)
        if accepted is False:
            return
        if self._project_is_bound():
            self._start_after_consent()
            return
        _schedule_once_project_bound(self._start_after_consent)

    def _should_offer_pc_save(self):
        scene = lf.get_scene()
        if scene is None or not scene.is_valid():
            return False
        return scene.is_point_cloud_modified

    def _show_save_pc_dialog(self):
        btn_save = tr("training.save_pc.btn_save_start")
        btn_skip = tr("training.save_pc.btn_start_without")
        btn_cancel = tr("training.conflict.btn_cancel")

        def _on_result(button, _s=btn_save, _k=btn_skip):
            if button == _s:
                try:
                    self._save_modified_pc()
                except Exception as e:
                    lf.log.error(f"Failed to save point cloud: {e}")
                self._check_distortion_and_start()
            elif button == _k:
                self._check_distortion_and_start()

        message = (
            tr("training.save_pc.message_project")
            if _project_has_path()
            else tr("training.save_pc.message")
        )
        lf.ui.confirm_dialog(
            tr("training.save_pc.title"),
            message,
            [btn_save, btn_skip, btn_cancel],
            _on_result,
        )

    def _save_modified_pc(self):
        if _project_has_path():
            if _save_titled_project():
                scene = lf.get_scene()
                if scene:
                    scene.is_point_cloud_modified = False
            else:
                lf.log.error("Failed to save the point cloud to the project")
            return
        d = lf.dataset_params()
        if not d or not d.has_params() or not d.data_path:
            return
        info = lf.detect_dataset_info(d.data_path)
        if not info or not info.sparse_path:
            return
        save_path = os.path.join(str(info.sparse_path), "points3D.ply")
        scene = lf.get_scene()
        if not scene:
            return
        for node in scene.get_nodes():
            if node.type == lf.scene.NodeType.POINTCLOUD:
                pc = node.point_cloud()
                if pc:
                    lf.io.save_point_cloud_ply(pc, save_path)
                    lf.log.info(f"Saved point cloud ({pc.size} points) to {save_path}")
                    scene.is_point_cloud_modified = False
                    return

    def _on_remove_step_event(self, handle, event, args):
        if not args:
            return
        try:
            idx = int(args[0])
        except (ValueError, TypeError):
            return
        self._on_step_remove(idx)

    def _on_step_remove(self, idx):
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        steps = list(params.save_steps)
        if 0 <= idx < len(steps):
            step_to_remove = steps[idx]
            params.remove_save_step(step_to_remove)
            if params.enable_eval:
                self._remove_from_eval_steps(params, step_to_remove)
            self._refresh_save_steps_model(params)

    def _add_save_steps_to_eval_steps(self, params):
        if not params or not params.has_params():
            return
        for step in list(params.save_steps):
            if step not in params.eval_steps:
                params.add_eval_step(step)

    def _remove_from_eval_steps(self, params, step):
        if not params or not params.has_params():
            return
        params.remove_eval_step(step)

    def _restore_auto_scale_steps_locked(self, locked):
        params = lf.optimization_params()
        if params:
            params.restore_auto_schedule_locked(bool(locked))

    def _set_auto_scale_steps_locked(self, locked):
        locked = bool(locked)
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        temporal_manual = bool(
            locked and params.temporal_training and params.temporal_auto_manual
        )
        static_manual = bool(
            locked
            and not params.temporal_training
            and getattr(params, "auto_schedule_static_manual_override", False)
        )
        if params.auto_schedule_locked == locked and not temporal_manual and not static_manual:
            return
        try:
            changed = params.set_auto_schedule_locked(
                locked, resume_manual=temporal_manual or static_manual
            )
        except ValueError as error:
            lf.ui.message_dialog(tr("status.error"), str(error), style="error")
            return
        if changed:
            self._sync_text_bufs()
        if self._handle:
            self._handle.dirty_all()
