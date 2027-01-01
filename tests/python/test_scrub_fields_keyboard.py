# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyboard editing through the shared scrub controller's mounted listeners."""

import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mounted_scrubs():
    from lfs_plugins.scrub_fields import ScrubFieldController, ScrubFieldSpec

    focused = []

    def element():
        node = MagicMock()
        node.attrs = {}
        node.listeners = {}
        node.get_attribute.side_effect = lambda name, default="": node.attrs.get(name, default)
        node.set_attribute.side_effect = node.attrs.__setitem__
        node.add_event_listener.side_effect = node.listeners.__setitem__
        node.append_child.side_effect = lambda _: element()
        node.focus.side_effect = lambda: focused.append(node)
        node.blur.side_effect = lambda: node.listeners.get("blur", lambda _: None)(None)
        return node

    props = ("histogram_bin_count", "compare_x_bin_count", "compare_y_bin_count")
    values = dict.fromkeys(props, 32)
    committed = []
    controller = ScrubFieldController(
        {prop: ScrubFieldSpec(16 if prop == props[0] else 8, 128 if prop == props[0] else 48, 1, "%d", int)
         for prop in props},
        values.__getitem__, values.__setitem__,
        commit_value=lambda prop, value: committed.append((prop, value)),
    )
    doc = element()
    doc.create_element.side_effect = lambda _: element()
    ranges = [element() for _ in props]
    for prop, node in zip(props, ranges):
        node.attrs["data-value"] = prop
    doc.query_selector_all.return_value = ranges
    controller.mount(doc)
    return controller, values, committed, focused


def key_event(key):
    return SimpleNamespace(get_parameter=lambda name, default="": key if name == "key_identifier" else default,
                           stop_propagation=MagicMock())


@pytest.mark.parametrize("prop", ["histogram_bin_count", "compare_x_bin_count", "compare_y_bin_count"])
@pytest.mark.parametrize("activation", ["KI_RETURN", "KI_SPACE"])
def test_keyboard_can_open_commit_cancel_and_tab_between_bin_scrubs(mounted_scrubs, prop, activation):
    from lfs_plugins import rml_keys as keys

    controller, values, committed, focused = mounted_scrubs
    state = controller._fields[prop]
    activate = key_event(getattr(keys, activation))
    state.field.listeners["keydown"](activate)
    assert state.editing
    assert focused[-1] is state.input_el
    state.input_el.select.assert_called()
    activate.stop_propagation.assert_called_once()

    state.input_el.attrs["value"] = "40"
    change = SimpleNamespace(get_bool_parameter=lambda name, default=False: name == "linebreak")
    state.input_el.listeners["change"](change)
    assert values[prop] == 40
    assert committed == [(prop, 40)]
    assert not state.editing
    assert focused[-1] is state.field

    state.field.listeners["keydown"](key_event(keys.KI_RETURN))
    state.input_el.attrs["value"] = "45"
    state.input_el.listeners["escapecancel"](key_event(keys.KI_ESCAPE))
    state.input_el.blur()  # Native text input blurs after escapecancel.
    assert values[prop] == 40
    assert not state.editing
    assert focused[-1] is state.field

    state.field.listeners["keydown"](key_event(keys.KI_SPACE))
    state.input_el.attrs["value"] = "36"
    tab = key_event(keys.KI_TAB)
    controller._on_keydown(tab)
    tab.stop_propagation.assert_not_called()
    focused.clear()
    state.input_el.blur()  # Tab moves focus to the next control.
    assert values[prop] == 36
    assert not state.editing
    assert focused == []
    assert committed == [(prop, 40), (prop, 36)]


def test_other_keys_and_editor_keydown_do_not_reopen_scrubs(mounted_scrubs):
    from lfs_plugins import rml_keys as keys

    controller, _, _, _ = mounted_scrubs
    state = controller._fields["histogram_bin_count"]
    state.field.listeners["keydown"](key_event(keys.KI_A))
    assert not state.editing
    state.field.listeners["keydown"](key_event(keys.KI_SPACE))
    state.input_el.attrs["value"] = "42"
    state.field.listeners["keydown"](key_event(keys.KI_SPACE))
    assert state.input_el.attrs["value"] == "42"


def test_mouse_drag_does_not_leave_the_scrub_field_with_keyboard_focus(mounted_scrubs):
    controller, values, committed, focused = mounted_scrubs
    state = controller._fields["histogram_bin_count"]

    def mouse(x):
        params = {"button": "0", "mouse_x": str(x)}
        return SimpleNamespace(get_parameter=lambda name, default="": params.get(name, default),
                               get_bool_parameter=lambda name, default=False: default,
                               stop_propagation=MagicMock())

    state.field.listeners["mousedown"](mouse(10))
    controller._on_body_mousemove(mouse(60))
    controller._on_body_mouseup(mouse(60))
    assert values["histogram_bin_count"] != 32
    assert committed == [("histogram_bin_count", values["histogram_bin_count"])]
    assert not state.editing
    # The press focused the field; Space after the drag belongs to the viewport.
    assert focused[-1] is controller._doc


def test_committed_reset_discards_stale_text_before_blur(mounted_scrubs):
    controller, values, _committed, _focused = mounted_scrubs
    prop = "histogram_bin_count"
    state = controller._fields[prop]
    controller._enter_edit(state)
    state.input_el.set_attribute("value", "120")
    controller.prepare_reset(prop)
    values[prop] = 56
    controller.sync_all()
    controller._on_input_blur(prop, None)
    assert values[prop] == 56 and not state.editing


def test_focus_distance_fill_is_visible_and_tracks_large_and_small_distances(mounted_scrubs):
    from lfs_plugins.scrub_fields import ScrubFieldSpec

    controller, values, _, _ = mounted_scrubs
    prop = "histogram_bin_count"
    values[prop] = 3.0
    controller.set_spec(prop, ScrubFieldSpec(0.01, 100000.0, 0.01, "%.2f", logarithmic=True))
    fill = controller._fields[prop].fill
    default_width = float(fill.attrs["data-fill-width"].rstrip("%"))
    assert 20.0 < default_width < 50.0

    values[prop] = 30.0
    controller.sync_all()
    assert default_width < float(fill.attrs["data-fill-width"].rstrip("%")) < 100.0

    values[prop] = 100000.0
    controller.sync_all()
    assert fill.attrs["data-fill-width"] == "100.000%"



def test_focus_distance_drag_scales_with_the_current_distance(mounted_scrubs):
    from lfs_plugins.scrub_fields import ScrubFieldSpec

    controller, values, _, _ = mounted_scrubs
    prop = "histogram_bin_count"
    state = controller._fields[prop]
    state.field.absolute_width = 300.0
    controller.set_spec(prop, ScrubFieldSpec(0.01, 100000.0, 0.01, "%.2f", logarithmic=True))

    def drag(start, pixels):
        values[prop] = start
        state.drag_value = start
        state.drag_last_mouse_x = 0.0
        event = SimpleNamespace(get_bool_parameter=lambda name, default=False: default)
        controller._apply_drag_position(state, pixels, event)
        return values[prop]

    near = drag(3.0, 20.0)
    far = drag(30.0, 20.0)
    assert 4.0 < near < 5.0
    assert far == pytest.approx(near * 10, abs=0.1)
    assert drag(near, -20.0) == pytest.approx(3.0, abs=0.01)
    assert drag(30.0, 1_000_000.0) == pytest.approx(100000.0)

    # Camera atmosphere starts at zero but needs the same precision near the camera.
    controller.set_spec(prop, ScrubFieldSpec(0.0, 100000.0, 0.01, "%.2f", logarithmic=True))
    start = drag(0.0, 120.0)
    assert 0.01 < start < 0.2
    assert 10 < float(state.fill.attrs["data-fill-width"].rstrip("%")) < 20
    assert drag(start, -180.0) == 0.0


@pytest.mark.parametrize("low,high,step,start", [
    (0.7, 64.0, 0.1, 4.0),
    (0.01, 100000.0, 0.01, 5.0),
    (0.001, 1000.0, 0.001, 1.0),
])
def test_log_drag_can_track_pointer_in_both_directions(mounted_scrubs, low, high, step, start):
    from lfs_plugins.scrub_fields import ScrubFieldSpec

    controller, values, _, _ = mounted_scrubs
    prop = "histogram_bin_count"
    values[prop] = start
    controller.set_spec(prop, ScrubFieldSpec(low, high, step, "%.3f", logarithmic=True, log_drag_widths=1.0))
    state = controller._fields[prop]
    state.field.absolute_width = 300.0
    state.drag_value = start
    state.drag_last_mouse_x = 100.0
    event = SimpleNamespace(get_bool_parameter=lambda name, default=False: default)

    def fill_px():
        return float(state.fill.attrs["data-fill-width"].rstrip("%")) * 3.0

    initial = fill_px()
    controller._apply_drag_position(state, 130.0, event)
    assert fill_px() == pytest.approx(initial + 30.0, abs=1.0)
    controller._apply_drag_position(state, 100.0, event)
    assert fill_px() == pytest.approx(initial, abs=1.0)


def test_wheel_steps_commit_at_bounds_and_preserve_an_active_text_edit(mounted_scrubs):
    controller, values, committed, focused = mounted_scrubs
    prop = "histogram_bin_count"
    field = controller._fields[prop]

    def wheel(direction):
        event = SimpleNamespace(
            get_parameter=lambda key, default="": direction if key == "direction" else default,
            stop_propagation=MagicMock(),
        )
        field.field.listeners["numericstep"](event)
        return event.stop_propagation

    values[prop] = 127
    wheel(1).assert_called_once()
    wheel(1).assert_called_once()
    wheel(-1).assert_called_once()
    assert values[prop] == 127
    assert committed == [(prop, 128), (prop, 127)]
    assert not focused

    controller._enter_edit(field)
    field.input_el.attrs["value"] = "23"
    wheel(-1).assert_not_called()
    assert values[prop] == 127
    assert field.input_el.attrs["value"] == "23"


@pytest.mark.parametrize("step, steps_to_zero, fmt, zero", [
    (0.01, 9, "%.2f", "0.00"),
    (0.1, 1, "%.1f", "0.0"),
])
def test_wheel_return_to_zero_hides_negative_rounding_residue(mounted_scrubs, step, steps_to_zero, fmt, zero):
    from lfs_plugins.scrub_fields import ScrubFieldSpec

    controller, values, _, _ = mounted_scrubs
    prop = "histogram_bin_count"
    state = controller._fields[prop]
    values[prop] = struct.unpack("f", struct.pack("f", -steps_to_zero * step))[0]
    controller.set_spec(prop, ScrubFieldSpec(-6.0, 6.0, step, fmt))

    def set_float32(key, value):
        values[key] = struct.unpack("f", struct.pack("f", value))[0]

    controller._set_value = set_float32
    listener = state.field.listeners["numericstep"]

    def wheel(direction):
        listener(SimpleNamespace(get_parameter=lambda name, default="": direction,
                                 stop_propagation=MagicMock()))

    state.display.set_text.assert_called_with(fmt % (-steps_to_zero * step))
    for _ in range(steps_to_zero):
        wheel(1)
    assert values[prop] < 0
    state.display.set_text.assert_called_with(zero)
