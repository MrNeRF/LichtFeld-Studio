---
sidebar_position: 2
---

# Selection And Gaussians

Use this flow when the task is to select visible Gaussians, confirm the result, and then inspect or edit the selected data.

## Sequence

1. Read `lichtfeld://selection/current`.
2. Use one of the `selection_*` tools.
3. Confirm with `selection_get` or `lichtfeld://selection/current`.
4. Use `gaussians_read`, `gaussians_write`, `transform_*`, or `operator_invoke` as the next step.

## Rectangle Selection

```json
{
  "tool": "selection_rect",
  "arguments": {
    "x0": 100,
    "y0": 120,
    "x1": 420,
    "y1": 360,
    "mode": "replace",
    "camera_index": 0
  }
}
```

For the displayed viewer, use `camera_index: -1`. Rectangle, brush, polygon and lasso
coordinates are logical pixels relative to the focused viewport panel, excluding the
surrounding UI. The service applies render scale and pixel ratio using the displayed
panel's actual render resolution. In split view, focus the intended panel first.
For an existing dataset camera, coordinates remain pixels in that camera's image.

Other supported selection entry points:

- `selection_click`
- `selection_brush`
- `selection_lasso`
- `selection_polygon`
- `selection_ring`
- `selection_by_description`

## Animated splats

Pause playback and select in the displayed pose. In a temporal PLY, TRiGS or Animated SOG
asset, a selected row follows its trajectory. Deleting the selection removes those rows
for their duration. In a PLY frame sequence, each frame owns its Gaussian rows.
A selection made on one frame does not identify corresponding rows in another file.

Use **Select > Isolate Selected Gaussians** to inspect selected rows in the main
editing viewport. The preview follows committed selection changes and scrubbing.
Clearing the selection turns isolation off and restores the full viewport.
Select All and Invert Selection operate within the usual selection scope, including
rows hidden by isolation. To toggle this preview through MCP, call
`render.settings.set` with `isolate_selected_gaussians`. The preview does not edit
the project or affect asset export.

## Confirm The Result

```json
{
  "tool": "selection_get",
  "arguments": {
    "max_indices": 1024
  }
}
```

## Read Gaussian Fields

```json
{
  "tool": "gaussians_read",
  "arguments": {
    "fields": ["means", "opacities"],
    "limit": 16
  }
}
```

## Write Gaussian Fields

Use this only after confirming the target node, indices, and field width:

```json
{
  "tool": "gaussians_write",
  "arguments": {
    "field": "opacities",
    "indices": [0, 1],
    "values": [0.5, 0.75]
  }
}
```

## Notes

- `mode` is `replace`, `add`, `remove`, or `intersect`
- `selection_by_description` is higher-latency because it uses an LLM vision round-trip
- after writes, re-read `lichtfeld://selection/current` or `gaussians_read` instead of assuming the mutation landed
