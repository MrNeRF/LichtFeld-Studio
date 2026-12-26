from typing import Any
import re
from dataclasses import dataclass
from typing import Callable, Optional
import lichtfeld as lf

@dataclass(frozen=True)
class SectionRunSpec:
    id: str
    prop_ids: tuple[str, ...]
    visibility_condition_id: Optional[str] = ...
    disabled_condition_id: Optional[str] = ...

@dataclass(frozen=True)
class SectionSpec:
    id: str
    header_locale_key: str
    runs: tuple[SectionRunSpec, ...] = ...

    @property
    def header_model_key(self):
        ...
POPSPA_PROPS = ('popspa_target_count', 'popspa_first_prune_count', 'popspa_sparsify_steps', 'popspa_refine_steps', 'popspa_projection_interval', 'popspa_seed', 'popspa_rho', 'popspa_erank_weight', 'popspa_thin_scale_weight', 'popspa_erank_epsilon', 'popspa_means_lr', 'popspa_scales_lr', 'popspa_opacities_lr', 'popspa_quaternions_lr', 'popspa_sh0_lr', 'popspa_shn_lr', 'popspa_ssim_weight')
NUMBER_PROPS: Any
BOOL_PROPS = ('keep_all_checkpoints', 'session_colors', 'use_exposure_correction', 'use_bilateral_grid', 'invert_masks', 'use_alpha_as_mask', 'use_depth_loss', 'use_lidar_priors', 'lidar_solid_field', 'depth_auto_generate', 'use_normal_loss', 'normal_auto_generate', 'flat_init', 'enable_sparsity', 'gut', 'undistort', 'mip_filter', 'export_sky_shell', 'ppisp', 'ppisp_exposure_from_exif', 'ppisp_use_controller', 'ppisp_freeze_from_sidecar', 'ppisp_freeze_gaussians', 'pose_opt', 'calibration_correction', 'random', 'enable_eval', 'eval_all', 'eval_flip', 'eval_green_infill')
SELECT_PROPS = ('mask_mode', 'bg_mode', 'normal_loss_space', 'eval_space', 'eval_bit_depth')
MIGRATED_PROP_IDS: Any
BESPOKE_OR_HIDDEN = {'sh_degree': 'finite-value select with bespoke labels and tooltips', 'lambda_dssim': 'scrub slider', 'init_opacity': 'scrub slider', 'depth_loss_mode': 'bespoke fixed-value string select', 'training_profile': 'bespoke profile preset select', 'strategy': 'strategy conflict-confirmation select', 'ppisp_controller_activation_step': 'derived -1 schedule semantics', 'bg_modulation': 'legacy mirror controlled by bg_mode', 'headless': 'runtime-only read-only flag', 'steps_scaler': 'driven by set_scaled_iterations via the iterations lock; raw edits desync step counts', 'eval_mask': 'mesh file browser and path display', 'noise_infill_mesh': 'mesh file browser and path display', 'eval_mask_report': 'headline set select and also-score checkboxes'}
AUTO_ADVANCED_RUN_ID = 'advanced_registry'
PROP_VISIBILITY_CONDITION_IDS = {'ppisp_reg_weight': 'dep_show_ppisp_reg_weight'}

def _run(run_id, *prop_ids, visibility_condition_id=None, disabled_condition_id=None):
    ...
BASIC_RUNS: Any
APPEARANCE_RUNS: Any
REFINEMENT_RUNS: Any
LEARNING_RATE_RUNS: Any
LOSS_RUNS: Any
INIT_RUNS: Any
EVALUATION_RUNS: Any
REGISTRY_PLACEMENT = {'ppisp_registry': ('ppisp_lr', 'ppisp_reg_weight', 'ppisp_warmup_steps', 'ppisp_holdout_appearance'), 'refinement_registry': ('min_opacity', 'grow_fraction', 'cropbox_growth_inside', 'opacity_decay', 'opacity_decay_rendered_only', 'scale_decay', 'means_noise_weight', 'bounds_percentile', 'use_error_map', 'densify_error_map', 'use_edge_map', 'densify_structure_weight', 'max_screen_share', 'screen_share_penalty', 'morton_reorder_interval'), 'learning_rates_registry': ('means_lr_end', 'ray_depth_lr', 'scaling_lr_end', 'late_lr_anneal', 'cropbox_lr_scale'), 'losses_registry': ('color_variance_weight', 'color_variance_warmup_iters', 'scale_reg_decay_power', 'erank_reg', 'dc_reg', 'sh_rest_reg', 'thin_structure_weight', 'gradient_loss_weight', 'cropbox_loss_weight')}
SECTIONS: Any
RUNS: Any
SEARCH_SECTION_RUN_IDS: Any
SEARCH_VISIBILITY_MODEL_KEYS: Any
LEARNING_RATES: Any

def format_number(value, *, is_int=False, precision=None):
    ...

def parse_number(value, dtype):
    ...

def parse_clamped_number(value, *, is_int, min_value=None, max_value=None):
    ...

def _params_value(params, prop_id):
    ...

def _set_params_value(params, prop_id, value):
    ...

def _row_kind(meta):
    ...

def canonical_strategy_name(strategy):
    ...

def auto_advanced_prop_ids(group_info):
    ...

def resolve_runs(group_info):
    ...

def row_matches_query(prop_id, localized_label, query):
    ...

def _localized(key, fallback):
    ...

def _active_strategy(params):
    ...

def build_rows(group_info, prop_ids, params_accessor):
    ...

class SectionBinding:

    def __init__(self, section_id, rows, params_accessor, text_bufs, publisher: Callable, value_setter: Optional[Callable]=None, search_accessor: Optional[Callable]=None, visibility_condition_id: Optional[str]=None, visibility_predicate: Optional[Callable]=None):
        ...

    def input_key(self, prop_id):
        ...

    def attach_handle(self, handle):
        ...

    def _params(self):
        ...

    def _request_publish(self):
        ...

    def _search_query(self):
        ...

    def _condition_visible(self):
        ...

    def _write_value(self, prop_id, value):
        ...

    def canonical_text(self, prop_id):
        ...

    def sync_text_bufs(self, publish=True, *, properties=None, preserve_active=False):
        ...

    def update_draft(self, prop_id, value):
        ...

    def capture(self, prop_id):
        ...

    def begin_edit(self, prop_id):
        ...

    def finish_edit(self, prop_id):
        ...

    def cancel_edit(self, prop_id):
        ...

    def restore(self, prop_id, snapshot):
        ...

    def commit(self, prop_id):
        ...

    def step(self, prop_id, direction):
        ...

    def set_value(self, prop_id, value):
        ...

    def _records(self):
        ...

    def _option_records(self):
        ...

    def is_visible(self):
        ...

    def publish(self):
        ...

def bind_headers(model):
    ...

def bind_run(model, run_spec, params_accessor, text_bufs, publisher, value_setter=None, group_info=None, search_accessor=None, visibility_predicate=None):
    ...

def section_is_visible(bindings, section_id):
    ...

def _bind_search_visibility(model, bindings, search_accessor):
    ...

def bind_sections(model, params_accessor, text_bufs, publisher, value_setter=None, search_accessor=None, visibility_predicate=None):
    ...
