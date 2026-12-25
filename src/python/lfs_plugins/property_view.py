# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Registry-backed retained-mode property rows for the training panel."""

import re
from dataclasses import dataclass
from typing import Callable, Optional

import lichtfeld as lf


@dataclass(frozen=True)
class SectionRunSpec:
    id: str
    prop_ids: tuple[str, ...]
    visibility_condition_id: Optional[str] = None
    disabled_condition_id: Optional[str] = None


@dataclass(frozen=True)
class SectionSpec:
    id: str
    header_locale_key: str
    runs: tuple[SectionRunSpec, ...] = ()

    @property
    def header_model_key(self):
        return f"pv_header_{self.id}"


POPSPA_PROPS = (
    "popspa_target_count",
    "popspa_first_prune_count",
    "popspa_sparsify_steps",
    "popspa_refine_steps",
    "popspa_projection_interval",
    "popspa_seed",
    "popspa_rho",
    "popspa_erank_weight",
    "popspa_thin_scale_weight",
    "popspa_erank_epsilon",
    "popspa_means_lr",
    "popspa_scales_lr",
    "popspa_opacities_lr",
    "popspa_quaternions_lr",
    "popspa_sh0_lr",
    "popspa_shn_lr",
    "popspa_ssim_weight",
)

NUMBER_PROPS = (
    "iterations",
    "max_cap",
    "steps_scaler",
    "means_lr",
    "shs_lr",
    "opacity_lr",
    "scaling_lr",
    "rotation_lr",
    "refine_every",
    "start_refine",
    "stop_refine",
    "grow_until_iter",
    "reset_every",
    "sh_degree_interval",
    "bilateral_grid_x",
    "bilateral_grid_y",
    "bilateral_grid_w",
    "bilateral_grid_lr",
    "exposure_correction_grid_start_iter",
    "mask_opacity_penalty_weight",
    "mask_opacity_penalty_power",
    "mask_threshold",
    "depth_loss_weight",
    "normal_loss_weight",
    "normal_consistency_weight",
    "normal_flatten_weight",
    "normal_start_fraction",
    "normal_end_fraction",
    "opacity_reg",
    "scale_reg",
    "tv_loss_weight",
    "init_scaling",
    "flat_init_ratio",
    "flat_init_tangent_scale",
    "max_flatness_ratio",
    "max_elongation_ratio",
    "lidar_solid_opacity",
    "init_num_pts",
    "init_extent",
    "init_origin_x",
    "init_origin_y",
    "init_origin_z",
    "init_mesh_resolution",
    "min_opacity",
    "prune_opacity",
    *POPSPA_PROPS,
    "ppisp_controller_lr",
    "eval_mask_opacity",
)

BOOL_PROPS = (
    "keep_all_checkpoints",
    "session_colors",
    "use_exposure_correction",
    "use_bilateral_grid",
    "invert_masks",
    "use_alpha_as_mask",
    "use_depth_loss",
    "use_lidar_priors",
    "lidar_solid_field",
    "depth_auto_generate",
    "use_normal_loss",
    "normal_auto_generate",
    "flat_init",
    "enable_sparsity",
    "gut",
    "undistort",
    "mip_filter",
    "export_sky_shell",
    "ppisp",
    "ppisp_exposure_from_exif",
    "ppisp_use_controller",
    "ppisp_freeze_from_sidecar",
    "ppisp_freeze_gaussians",
    "pose_opt",
    "calibration_correction",
    "random",
    "enable_eval",
    "eval_all",
    "eval_flip",
    "eval_green_infill",
)

SELECT_PROPS = ("mask_mode", "bg_mode", "normal_loss_space", "eval_space", "eval_bit_depth")
MIGRATED_PROP_IDS = NUMBER_PROPS + BOOL_PROPS + SELECT_PROPS

# These registered properties are intentionally represented by bespoke widgets or
# are runtime-only. Keep the reasons here so registry auto-placement stays auditable.
BESPOKE_OR_HIDDEN = {
    "gut": "backend selector through the compatibility adapter",
    "sh_degree": "finite-value select with bespoke labels and tooltips",
    "lambda_dssim": "scrub slider",
    "init_opacity": "scrub slider",
    "depth_loss_mode": "bespoke fixed-value string select",
    "training_profile": "bespoke profile preset select",
    "training_schedule": "bespoke schedule preset select",
    "strategy": "strategy conflict-confirmation select",
    "ppisp_controller_activation_step": "derived -1 schedule semantics",
    "bg_modulation": "legacy mirror controlled by bg_mode",
    "headless": "runtime-only read-only flag",
    "steps_scaler": "driven by set_scaled_iterations via the iterations lock; raw edits desync step counts",
    "eval_mask": "mesh file browser and path display",
    "noise_infill_mesh": "mesh file browser and path display",
    "eval_mask_report": "headline set select and also-score checkboxes",
}

AUTO_ADVANCED_RUN_ID = "advanced_registry"

# Per-row visibility inside a run (auto-advanced rows have no run-level condition).
PROP_VISIBILITY_CONDITION_IDS = {
    "ppisp_reg_weight": "dep_show_ppisp_reg_weight",
}


def _run(
    run_id,
    *prop_ids,
    visibility_condition_id=None,
    disabled_condition_id=None,
):
    return SectionRunSpec(
        id=run_id,
        prop_ids=tuple(prop_ids),
        visibility_condition_id=visibility_condition_id,
        disabled_condition_id=disabled_condition_id,
    )


BASIC_RUNS = (
    _run("basic_struct", "iterations", "max_cap"),
    _run(
        "basic_exposure_correction",
        "use_exposure_correction",
    ),
    _run(
        "ppisp_exif",
        "ppisp_exposure_from_exif",
        visibility_condition_id="dep_ppisp_params",
    ),
    _run("basic_mask_mode", "mask_mode"),
    _run("mask_invert", "invert_masks", visibility_condition_id="dep_mask_mode"),
    _run(
        "mask_threshold",
        "mask_threshold",
        visibility_condition_id="dep_mask_threshold",
    ),
    _run(
        "mask_alpha",
        "use_alpha_as_mask",
        visibility_condition_id="dep_mask_mode",
    ),
    _run(
        "mask_penalties",
        "mask_opacity_penalty_weight",
        "mask_opacity_penalty_power",
        visibility_condition_id="dep_mask_segment",
    ),
    _run("basic_depth_toggle", "use_depth_loss"),
    _run(
        "basic_depth_weight",
        "use_lidar_priors",
        "lidar_solid_field",
        "lidar_solid_opacity",
        "depth_auto_generate",
        "depth_loss_weight",
        visibility_condition_id="dep_depth_loss",
    ),
    _run("basic_normal_toggle", "use_normal_loss"),
    _run(
        "basic_normal_weights",
        "normal_auto_generate",
        "normal_loss_weight",
        "normal_consistency_weight",
        "normal_flatten_weight",
        "normal_start_fraction",
        "normal_end_fraction",
        "normal_loss_space",
        visibility_condition_id="dep_normal_loss",
    ),
    _run("basic_undistort", "undistort"),
    _run("basic_sparsity_toggle", "enable_sparsity"),
    _run(
        "sparsity",
        *POPSPA_PROPS,
        visibility_condition_id="dep_sparsity",
    ),
    _run("basic_mip_filter", "mip_filter", disabled_condition_id="gut_mip_filter_disabled"),
    _run("bg_mode", "bg_mode"),
    _run(
        "bg_skysphere_shell",
        "export_sky_shell",
        visibility_condition_id="dep_bg_skysphere",
    ),
)

APPEARANCE_RUNS = (
    _run("bilateral_toggle", "use_bilateral_grid"),
    _run(
        "bilateral",
        "bilateral_grid_x",
        "bilateral_grid_y",
        "bilateral_grid_w",
        "bilateral_grid_lr",
        visibility_condition_id="dep_bilateral",
    ),
    _run(
        "exposure_grid_start",
        "exposure_correction_grid_start_iter",
        visibility_condition_id="dep_exposure_correction",
    ),
    _run("ppisp_toggle", "ppisp"),
    _run(
        "ppisp_freeze",
        "ppisp_freeze_from_sidecar",
        visibility_condition_id="dep_ppisp",
    ),
    _run(
        "ppisp_controller",
        "ppisp_use_controller",
        visibility_condition_id="dep_ppisp",
    ),
    _run(
        "ppisp_controller_tail",
        "ppisp_controller_lr",
        "ppisp_freeze_gaussians",
        visibility_condition_id="dep_ppisp_controller",
    ),
    _run("ppisp_registry", visibility_condition_id="dep_ppisp_params"),
    _run("pose_opt_toggle", "pose_opt"),
    _run("calibration_correction_toggle", "calibration_correction"),
)

REFINEMENT_RUNS = (
    _run(
        "refinement_locked",
        "refine_every",
        "start_refine",
        "stop_refine",
        disabled_condition_id="step_scaling_params_locked",
    ),
    _run(
        "refinement_grow",
        "grow_until_iter",
        visibility_condition_id="dep_mrnf",
        disabled_condition_id="step_scaling_params_locked",
    ),
    _run(
        "refinement_locked_tail",
        "reset_every",
        "sh_degree_interval",
        disabled_condition_id="step_scaling_params_locked",
    ),
    _run(
        "refinement_igs",
        "prune_opacity",
        visibility_condition_id="dep_igs",
    ),
    _run("refinement_registry"),
)

LEARNING_RATE_RUNS = (
    _run(
        "learning_rates",
        "means_lr",
        "shs_lr",
        "opacity_lr",
        "scaling_lr",
        "rotation_lr",
    ),
    _run("learning_rates_registry"),
)

LOSS_RUNS = (
    _run("loss_numbers", "opacity_reg", "scale_reg", "tv_loss_weight"),
    _run("losses_registry"),
)

INIT_RUNS = (
    _run(
        "init_main",
        "init_scaling",
        "flat_init",
        "flat_init_ratio",
        "flat_init_tangent_scale",
        "max_flatness_ratio",
        "max_elongation_ratio",
        "random",
    ),
    _run(
        "init_random",
        "init_num_pts",
        "init_extent",
        "init_origin_x",
        "init_origin_y",
        "init_origin_z",
        visibility_condition_id="dep_random",
    ),
    _run("init_mesh", "init_mesh_resolution", visibility_condition_id="dep_init_mesh"),
)

EVALUATION_RUNS = (
    _run("dataset_eval", "enable_eval", visibility_condition_id="has_dataset"),
    _run("dataset_eval_train", "eval_all", visibility_condition_id="dep_eval"),
    _run("dataset_eval_flip", "eval_flip", visibility_condition_id="dep_eval"),
    _run(
        "dataset_eval_green_infill",
        "eval_green_infill",
        visibility_condition_id="dep_eval_green_infill",
    ),
    _run("dataset_eval_space", "eval_space", visibility_condition_id="dep_undistort"),
    _run("dataset_eval_bit_depth", "eval_bit_depth", visibility_condition_id="dep_eval"),
    _run(
        "dataset_eval_mask_opacity",
        "eval_mask_opacity",
        visibility_condition_id="dep_eval_mask_splat",
    ),
)

# Registry properties without a curated row, placed with the settings they tune.
# Anything not listed here, including newly registered properties, lands in
# "More Parameters".
REGISTRY_PLACEMENT = {
    "ppisp_registry": (
        "ppisp_lr",
        "ppisp_reg_weight",
        "ppisp_warmup_steps",
        "ppisp_holdout_appearance",
    ),
    "refinement_registry": (
        "min_opacity",
        "grow_fraction",
        "cropbox_growth_inside",
        "opacity_decay",
        "opacity_decay_rendered_only",
        "scale_decay",
        "means_noise_weight",
        "bounds_percentile",
        "use_error_map",
        "densify_error_map",
        "use_edge_map",
        "densify_structure_weight",
        "max_screen_share",
        "screen_share_penalty",
        "morton_reorder_interval",
    ),
    "learning_rates_registry": (
        "means_lr_end",
        "ray_depth_lr",
        "scaling_lr_end",
        "late_lr_anneal",
        "cropbox_lr_scale",
    ),
    "losses_registry": (
        "color_variance_weight",
        "color_variance_warmup_iters",
        "scale_reg_decay_power",
        "erank_reg",
        "dc_reg",
        "sh_rest_reg",
        "thin_structure_weight",
        "gradient_loss_weight",
        "cropbox_loss_weight",
    ),
}

SECTIONS = (
    SectionSpec("basic_params", "training.section.basic_params", BASIC_RUNS),
    SectionSpec("advanced_params", "training.section.advanced_params"),
    SectionSpec("dataset", "training.section.dataset"),
    SectionSpec("appearance", "training.section.appearance_correction", APPEARANCE_RUNS),
    SectionSpec("bilateral_grid", "training.section.bilateral_grid"),
    SectionSpec("ppisp_correction", "main_panel.appearance_correction"),
    SectionSpec("refinement", "training.section.refinement", REFINEMENT_RUNS),
    SectionSpec("learning_rates", "training.section.learning_rates", LEARNING_RATE_RUNS),
    SectionSpec("losses", "training.section.losses", LOSS_RUNS),
    SectionSpec("init", "training.section.initialization", INIT_RUNS),
    SectionSpec("evaluation", "training.section.evaluation", EVALUATION_RUNS),
    SectionSpec("save_steps", "training_panel.save_eval_steps", (_run("save_retention", "keep_all_checkpoints", "session_colors"),)),
    SectionSpec("advanced_registry", "training.section.advanced_registry", (_run(AUTO_ADVANCED_RUN_ID),)),
)

RUNS = tuple(run for section in SECTIONS for run in section.runs)
SEARCH_SECTION_RUN_IDS = {
    section.id: tuple(run.id for run in section.runs)
    for section in SECTIONS
    if section.runs
}
# Sections under "Advanced Training Parameters", including ones made only of
# bespoke widgets, which the panel's search predicate reports.
ADVANCED_SECTIONS = tuple(
    section.id for section in SECTIONS if section.id not in ("basic_params", "advanced_params")
)
SEARCHABLE_SECTIONS = ("basic_params",) + ADVANCED_SECTIONS
SEARCH_VISIBILITY_MODEL_KEYS = tuple(
    f"pv_section_{section_id}_visible" for section_id in SEARCHABLE_SECTIONS
) + ("pv_section_advanced_params_visible",)

LEARNING_RATES = list(LEARNING_RATE_RUNS[0].prop_ids)

_ENUM_OPTION_TOOLTIP_KEYS = {
    ("mask_mode", 0): "training.tooltip.opt.mask_mode.none",
    ("mask_mode", 1): "training.tooltip.opt.mask_mode.segment",
    ("mask_mode", 2): "training.tooltip.opt.mask_mode.ignore",
    ("mask_mode", 3): "training.tooltip.opt.mask_mode.segment_and_ignore",
    ("mask_mode", 4): "training.tooltip.opt.mask_mode.alpha_consistent",
    ("densify_error_map", 0): "training.tooltip.opt.densify_error_map.ssim",
    ("densify_error_map", 1): "training.tooltip.opt.densify_error_map.ssim_cs",
    ("bg_mode", 0): "training.tooltip.opt.bg_mode.color",
    ("bg_mode", 1): "training.tooltip.opt.bg_mode.modulation",
    ("bg_mode", 2): "training.tooltip.opt.bg_mode.image",
    ("bg_mode", 3): "training.tooltip.opt.bg_mode.random",
    ("bg_mode", 4): "training.tooltip.opt.bg_mode.skybox",
}

_INT_INPUT_RE = re.compile(r"^\s*[+-]?\d[\d,]*\s*$")

_FLOAT_INPUT_RE = re.compile(
    r"""
    ^\s*
    [+-]?
    (?:
        (?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?
        |
        \.\d+
    )
    (?:[eE][+-]?\d+)?
    \s*$
    """,
    re.VERBOSE,
)


def format_number(value, *, is_int=False, precision=None):
    """Format a property value using the retained training-panel rules."""
    if is_int:
        return f"{int(value):,}"
    if precision is None:
        precision = 3
    return f"%.{int(precision)}f" % float(value)


def parse_number(value, dtype):
    """Validate and normalize numeric text without changing comma rules."""
    text = str(value).strip()
    if dtype == int:
        if not _INT_INPUT_RE.fullmatch(text):
            raise ValueError(f"invalid integer input: {value!r}")
        return text.replace(",", "")

    if not _FLOAT_INPUT_RE.fullmatch(text):
        raise ValueError(f"invalid numeric input: {value!r}")
    return text.replace(",", "")


def parse_clamped_number(value, *, is_int, min_value=None, max_value=None):
    """Parse numeric text and clamp it to registry bounds."""
    dtype = int if is_int else float
    parsed = dtype(parse_number(value, dtype))
    if min_value is not None:
        parsed = max(parsed, dtype(min_value))
    if max_value is not None:
        parsed = min(parsed, dtype(max_value))
    return parsed


def _params_value(params, prop_id):
    if params is None:
        raise RuntimeError("optimization parameters are unavailable")
    if hasattr(params, "has_params") and not params.has_params():
        raise RuntimeError("optimization parameters are unavailable")
    if isinstance(params, dict):
        return params[prop_id]
    getter = getattr(params, "get", None)
    if callable(getter):
        return getter(prop_id)
    return getattr(params, prop_id)


def _set_params_value(params, prop_id, value):
    if params is None:
        raise RuntimeError("optimization parameters are unavailable")
    if hasattr(params, "has_params") and not params.has_params():
        raise RuntimeError("optimization parameters are unavailable")
    if isinstance(params, dict):
        params[prop_id] = value
        return
    setter = getattr(params, "set", None)
    if callable(setter):
        setter(prop_id, value)
        return
    setattr(params, prop_id, value)


def _row_kind(meta):
    prop_type = str(meta.get("type", ""))
    if prop_type == "bool":
        return "checkbox"
    if prop_type == "enum":
        return "select"
    if prop_type == "float":
        return "number"
    if prop_type in {"int", "size_t"}:
        return "number"
    return None


def canonical_strategy_name(strategy):
    strategy = str(strategy or "")
    if strategy in {"mrnf", "mnrf", "lfs"}:
        return "mrnf"
    return strategy


def auto_advanced_prop_ids(group_info):
    """Return declaration-ordered scalar properties omitted from curated layout."""
    placed = {
        prop_id
        for run in RUNS
        if run.id != AUTO_ADVANCED_RUN_ID
        for prop_id in run.prop_ids
    }
    return tuple(
        str(meta["id"])
        for meta in group_info.get("properties", [])
        if str(meta["id"]) not in placed
        and str(meta["id"]) not in BESPOKE_OR_HIDDEN
        and _row_kind(meta) is not None
    )


def resolve_runs(group_info):
    """Resolve dynamic schema runs against one immutable registry snapshot."""
    advanced_ids = auto_advanced_prop_ids(group_info)
    placed = {prop_id for prop_ids in REGISTRY_PLACEMENT.values() for prop_id in prop_ids}

    def run_prop_ids(run):
        if run.id in REGISTRY_PLACEMENT:
            return tuple(
                prop_id for prop_id in advanced_ids if prop_id in REGISTRY_PLACEMENT[run.id]
            )
        if run.id == AUTO_ADVANCED_RUN_ID:
            return tuple(prop_id for prop_id in advanced_ids if prop_id not in placed)
        return run.prop_ids

    return tuple(
        SectionRunSpec(
            run.id,
            run_prop_ids(run),
            run.visibility_condition_id,
            run.disabled_condition_id,
        )
        for run in RUNS
    )


def row_matches_query(prop_id, localized_label, query):
    normalized = str(query or "").strip().casefold()
    if not normalized:
        return True
    return normalized in str(prop_id).casefold() or normalized in str(
        localized_label
    ).casefold()


def _localized(key, fallback):
    if not key:
        return fallback
    value = lf.ui.tr(key)
    return value if value and value != key else fallback


def _active_strategy(params):
    try:
        return canonical_strategy_name(_params_value(params, "strategy"))
    except (
        AttributeError,
        KeyError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        try:
            return canonical_strategy_name(getattr(params, "strategy"))
        except (AttributeError, TypeError, ValueError):
            return ""


def build_rows(group_info, prop_ids, params_accessor):
    """Build ordered property-row metadata from a property-group snapshot."""
    properties = {
        str(meta["id"]): meta for meta in group_info.get("properties", [])
    }
    params = params_accessor() if callable(params_accessor) else params_accessor
    rows = []
    for prop_id in prop_ids:
        if prop_id not in properties:
            raise KeyError(f"property group is missing {prop_id!r}")
        meta = properties[prop_id]
        prop_type = str(meta.get("type", ""))
        is_int = prop_type in {"int", "size_t"}
        kind = _row_kind(meta)
        if kind is None:
            raise ValueError(f"property {prop_id!r} has no retained-mode row kind")
        precision = meta.get("precision")
        if kind == "number" and prop_type == "float" and precision is None:
            precision = 3
        items = []
        for item in meta.get("items", []):
            value = int(item["value"])
            items.append(
                {
                    **item,
                    "value": value,
                    "tooltip_key": _ENUM_OPTION_TOOLTIP_KEYS.get(
                        (prop_id, value), ""
                    ),
                }
            )
        row = {
            "id": prop_id,
            "kind": kind,
            "label_key": str(meta.get("locale_key", "")),
            "tooltip_key": str(meta.get("tooltip_key", "")),
            "precision": int(precision) if precision is not None else None,
            "step": meta.get("step", 1.0),
            "min": meta.get("min"),
            "max": meta.get("max"),
            "is_int": is_int,
            "name": str(meta.get("name", prop_id)),
            "items": items,
            "strategies": tuple(
                str(strategy) for strategy in meta.get("strategies", ())
            ),
        }
        if row["kind"] == "number":
            try:
                row["text"] = format_number(
                    _params_value(params, prop_id),
                    is_int=is_int,
                    precision=row["precision"],
                )
            except (
                AttributeError,
                KeyError,
                OverflowError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                row["text"] = ""
        rows.append(row)
    return rows


class SectionBinding:
    """Own draft buffers and record arrays for one generated row run."""

    def __init__(
        self,
        section_id,
        rows,
        params_accessor,
        text_bufs,
        publisher: Callable,
        value_setter: Optional[Callable] = None,
        search_accessor: Optional[Callable] = None,
        visibility_condition_id: Optional[str] = None,
        visibility_predicate: Optional[Callable] = None,
    ):
        self.section_id = str(section_id)
        self.rows = tuple(rows)
        self.model_key = f"pv_{self.section_id}_rows"
        self.options_model_key = f"pv_{self.section_id}_options"
        self._rows_by_id = {row["id"]: row for row in self.rows}
        self._params_accessor = params_accessor
        self._text_bufs = text_bufs
        if not callable(publisher):
            raise TypeError("SectionBinding requires a deferred publisher callback")
        self._publisher = publisher
        self._value_setter = value_setter
        self._search_accessor = search_accessor
        self._visibility_condition_id = visibility_condition_id
        self._visibility_predicate = visibility_predicate
        self._handle = None
        self._edit_snapshots = {}
        self._cancelled_edits = set()
        self._last_native_text = {}
        self.sync_text_bufs(publish=False)

    def input_key(self, prop_id):
        return f"pv_{self.section_id}_{prop_id}_str"

    def attach_handle(self, handle):
        self._handle = handle
        self.publish()

    def _params(self):
        return (
            self._params_accessor()
            if callable(self._params_accessor)
            else self._params_accessor
        )

    def _request_publish(self):
        self._publisher(self)

    def _search_query(self):
        if not callable(self._search_accessor):
            return ""
        return str(self._search_accessor() or "").strip()

    def _condition_visible(self):
        if not self._visibility_condition_id:
            return True
        if not callable(self._visibility_predicate):
            return True
        return bool(self._visibility_predicate(self._visibility_condition_id))

    def _write_value(self, prop_id, value):
        try:
            if callable(self._value_setter):
                result = self._value_setter(prop_id, value)
                return result is not False
            _set_params_value(self._params(), prop_id, value)
            return True
        except (
            AttributeError,
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            return False

    def canonical_text(self, prop_id):
        row = self._rows_by_id[str(prop_id)]
        try:
            value = _params_value(self._params(), row["id"])
        except (
            AttributeError,
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            return ""
        return format_number(
            value,
            is_int=row["is_int"],
            precision=row["precision"],
        )

    def sync_text_bufs(self, publish=True, *, properties=None, preserve_active=False,
                       only_changed=False):
        changed = False
        affected = False
        for row in self.rows:
            if properties is not None and row["id"] not in properties:
                continue
            affected = True
            if row["kind"] != "number":
                continue
            prop_id = row["id"]
            canonical = self.canonical_text(prop_id)
            previous = self._last_native_text.get(prop_id)
            self._last_native_text[prop_id] = canonical
            if only_changed and previous == canonical:
                continue
            if prop_id in self._edit_snapshots:
                if preserve_active or self._edit_snapshots[prop_id] == canonical:
                    continue
                self._edit_snapshots[prop_id] = canonical
            key = self.input_key(prop_id)
            changed |= self._text_bufs.get(key) != canonical
            self._text_bufs[key] = canonical
        if publish and affected:
            self._request_publish()
        return changed

    def update_draft(self, prop_id, value):
        prop_id = str(prop_id)
        row = self._rows_by_id.get(prop_id)
        if row is None or row["kind"] != "number":
            return False
        self._text_bufs[self.input_key(prop_id)] = str(value)
        return True

    def capture(self, prop_id):
        return self.canonical_text(prop_id)

    def begin_edit(self, prop_id):
        prop_id = str(prop_id)
        self._cancelled_edits.discard(prop_id)
        row = self._rows_by_id.get(prop_id)
        if row is None or row["kind"] != "number":
            return False
        self._edit_snapshots[prop_id] = self.capture(prop_id)
        return True

    def finish_edit(self, prop_id):
        self._edit_snapshots.pop(str(prop_id), None)
        self._cancelled_edits.discard(str(prop_id))

    def cancel_edit(self, prop_id):
        prop_id = str(prop_id)
        if prop_id not in self._rows_by_id:
            return False
        snapshot = self._edit_snapshots.pop(prop_id, None)
        if snapshot is None:
            snapshot = self.capture(prop_id)
        self.restore(prop_id, snapshot)
        self._cancelled_edits.add(prop_id)
        return True

    def restore(self, prop_id, snapshot):
        prop_id = str(prop_id)
        if prop_id not in self._rows_by_id:
            return
        self._text_bufs[self.input_key(prop_id)] = str(snapshot or "")
        self._request_publish()

    def commit(self, prop_id):
        prop_id = str(prop_id)
        if prop_id in self._cancelled_edits:
            self.restore(prop_id, self.capture(prop_id))
            return False
        row = self._rows_by_id.get(prop_id)
        if row is None or row["kind"] != "number":
            return False

        key = self.input_key(prop_id)
        original = self._text_bufs.get(key)
        updated = False
        if original is not None and str(original).strip():
            try:
                value = parse_clamped_number(
                    original,
                    is_int=row["is_int"],
                    min_value=row["min"],
                    max_value=row["max"],
                )
                updated = self._write_value(prop_id, value)
            except (TypeError, ValueError):
                pass

        self._text_bufs[key] = self.canonical_text(prop_id)
        if prop_id in self._edit_snapshots:
            self._edit_snapshots[prop_id] = self._text_bufs[key]
        self._request_publish()
        return updated

    def step(self, prop_id, direction):
        prop_id = str(prop_id)
        row = self._rows_by_id.get(prop_id)
        if row is None or row["kind"] != "number":
            return False
        dtype = int if row["is_int"] else float
        try:
            current = _params_value(self._params(), prop_id)
            value = dtype(current + float(row["step"]) * int(direction))
            if row["min"] is not None:
                value = max(value, dtype(row["min"]))
            if row["max"] is not None:
                value = min(value, dtype(row["max"]))
        except (
            AttributeError,
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            return False
        if not self._write_value(prop_id, value):
            return False

        self._text_bufs[self.input_key(prop_id)] = self.canonical_text(prop_id)
        if prop_id in self._edit_snapshots:
            self._edit_snapshots[prop_id] = self._text_bufs[self.input_key(prop_id)]
        self._request_publish()
        return True

    def set_value(self, prop_id, value):
        prop_id = str(prop_id)
        row = self._rows_by_id.get(prop_id)
        if row is None:
            return False
        if row["kind"] == "checkbox":
            # Only the click binding produces booleans. String payloads are
            # creation-time change echoes from the row template's data-if'd
            # select element carrying this row's id; committing them corrupts
            # the parameter (e.g. normal_auto_generate flipped off at startup).
            if not isinstance(value, bool):
                return False
        elif row["kind"] == "select":
            try:
                value = int(value)
            except (TypeError, ValueError):
                return False
            if value not in {int(item["value"]) for item in row["items"]}:
                return False
            try:
                current = int(_params_value(self._params(), prop_id))
            except (
                AttributeError,
                KeyError,
                OverflowError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                return False
            # Rebuilding a restored row can echo its existing selection.
            # Only a different value is a parameter edit.
            if value == current:
                return True
        else:
            return False
        updated = self._write_value(prop_id, value)
        self._request_publish()
        return updated

    def _records(self):
        records = []
        query = self._search_query()
        if query and not self._condition_visible():
            return records
        params = self._params()
        active_strategy = _active_strategy(params)
        for row in self.rows:
            allowed_strategies = row.get("strategies", ())
            if allowed_strategies and active_strategy not in allowed_strategies:
                continue
            prop_condition = PROP_VISIBILITY_CONDITION_IDS.get(row["id"])
            if prop_condition and callable(self._visibility_predicate):
                if not bool(self._visibility_predicate(prop_condition)):
                    continue
            label = _localized(row["label_key"], row["name"])
            search_id = "bg_mode bg_color bg_image" if row["id"] == "bg_mode" else row["id"]
            if not row_matches_query(search_id, label, query):
                continue
            record = {
                "id": row["id"],
                "kind": row["kind"],
                "label": label,
                "tooltip_key": row["tooltip_key"],
                "text": "",
                "checked": False,
                "value": "",
            }
            if row["kind"] == "number":
                record["text"] = str(
                    self._text_bufs.get(self.input_key(row["id"]), "")
                )
            else:
                try:
                    value = _params_value(params, row["id"])
                    if row["kind"] == "checkbox":
                        record["checked"] = bool(value)
                    elif row["kind"] == "select":
                        record["value"] = str(int(value))
                except (
                    AttributeError,
                    KeyError,
                    OverflowError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ):
                    pass
            records.append(record)
        return records

    def _option_records(self):
        records = []
        for row in self.rows:
            if row["kind"] != "select":
                continue
            for item in row["items"]:
                records.append(
                    {
                        "prop_id": row["id"],
                        "value": str(int(item["value"])),
                        "label": _localized(
                            str(item.get("locale_key", "")),
                            str(item.get("name", item["value"])),
                        ),
                        "tooltip_key": str(item.get("tooltip_key", "")),
                    }
                )
        return records

    def is_visible(self):
        if not self.rows:
            return False
        return not self._search_query() or bool(self._records())

    def publish(self):
        """Replace bound arrays; callers must not invoke this in event dispatch."""
        if self._handle is None:
            return
        self._handle.update_record_list(self.model_key, self._records())
        self._handle.update_record_list(
            self.options_model_key, self._option_records()
        )


def bind_headers(model):
    for section in SECTIONS:
        model.bind_func(
            section.header_model_key,
            lambda key=section.header_locale_key: _localized(key, key),
        )


def bind_run(
    model,
    run_spec,
    params_accessor,
    text_bufs,
    publisher,
    value_setter=None,
    group_info=None,
    search_accessor=None,
    visibility_predicate=None,
):
    """Bind one ordered registry-backed row run and return its runtime state."""
    if group_info is None:
        group_info = lf.ui.property_group_info("optimization")
    rows = build_rows(group_info, run_spec.prop_ids, params_accessor)
    binding = SectionBinding(
        run_spec.id,
        rows,
        params_accessor,
        text_bufs,
        publisher,
        value_setter,
        search_accessor,
        run_spec.visibility_condition_id,
        visibility_predicate,
    )
    model.bind_record_list(binding.model_key)
    model.bind_record_list(binding.options_model_key)
    return binding


def section_is_visible(bindings, section_id, bespoke_predicate=None):
    if section_id == "advanced_params":
        return any(section_is_visible(bindings, section, bespoke_predicate)
                   for section in ADVANCED_SECTIONS)
    if callable(bespoke_predicate) and bespoke_predicate(section_id):
        return True
    run_ids = set(SEARCH_SECTION_RUN_IDS.get(str(section_id), ()))
    selected = [binding for binding in bindings if binding.section_id in run_ids]
    return any(binding.is_visible() for binding in selected)


def _bind_search_visibility(model, bindings, search_accessor, bespoke_predicate=None):
    for section_id in SEARCHABLE_SECTIONS:
        model.bind_func(
            f"pv_section_{section_id}_visible",
            lambda section=section_id: section_is_visible(bindings, section, bespoke_predicate),
        )

    advanced_sections = ADVANCED_SECTIONS
    model.bind_func(
        "pv_section_advanced_params_visible",
        lambda: (
            not str(search_accessor() or "").strip()
            or any(section_is_visible(bindings, section, bespoke_predicate) for section in advanced_sections)
        ),
    )


def bind_sections(
    model,
    params_accessor,
    text_bufs,
    publisher,
    value_setter=None,
    search_accessor=None,
    visibility_predicate=None,
    bespoke_predicate=None,
):
    """Bind the complete training property-view schema."""
    bind_headers(model)
    group_info = lf.ui.property_group_info("optimization")
    bindings = tuple(
        bind_run(
            model,
            run,
            params_accessor,
            text_bufs,
            publisher,
            value_setter,
            group_info,
            search_accessor,
            visibility_predicate,
        )
        for run in resolve_runs(group_info)
    )
    if not callable(search_accessor):
        search_accessor = lambda: ""
    _bind_search_visibility(model, bindings, search_accessor, bespoke_predicate)
    return bindings
