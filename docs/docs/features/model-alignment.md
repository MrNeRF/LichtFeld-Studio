---
title: Align two models
---

# Align two models

Two trained models of the same place rarely share a position, rotation or scale. **Align models** moves one onto the other, either automatically or from matching points that you pick.

## Start

1. Make both models visible and select both of them in the scene graph.
2. Right-click the model that should stay in place and choose **Align models (keep this one fixed)**.

The fixed model appears in the left view and the moving model in the right view.

## Align automatically

Choose **Align automatically** (the magnet) in the toolbar. No starting position is needed: rotation, position and scale are all found from the shapes of the two models. The search runs in the background and takes a few seconds. Choose the button again to stop it.

When it finds a reliable match, the preview opens with the scale, the shared surface and the remaining error. Compare the models in the overlay or with the wipe, then apply the alignment or leave the preview. Nothing in the scene changes until you apply it, and you can undo it afterwards.

Applying is blocked while the search runs. If a model is edited or replaced after the search started, the result is dropped and you are asked to align again. While any model in the scene is training, automatic alignment is not available; pause or stop the training first.

Check the parts closest to the cameras before you apply. A small remaining error shows there first, as double edges.

### When there is no reliable match

The search reports this instead of guessing. The usual reasons are:

- The models share too little. In tests on one indoor scan, the search found every match when the captures had half of the scene in common, most at 40%, and few at 30%.
- The place repeats itself, such as a row of identical rooms, so several positions fit about equally well.
- The shared part does not hold the pose in every direction, such as open ground, a bare wall or a plain corridor. One model could slide along it without looking wrong.

Pick three matching pairs by hand, then choose **Align automatically** again. With three or more pairs it does not search: it starts from your points and refines their fit on the surfaces around them.

## Method

Both models are sampled by surface area, so that large and small Gaussians count alike. Local shape descriptors are matched over a range of scales, and groups of three matches that agree on one scale propose a pose. Each pose is judged by the surface that both models share, relative to everything they cover, and the best ones are refined on the surfaces. A last step aligns the Gaussians themselves from coarse to fine, which makes the fit as precise as the fine detail close to the cameras. Colors help to decide between similar poses and to hold the last step in place. A difference in exposure is estimated and removed.

The method builds on:

- H. Lim et al., [KISS-Matcher: Fast and Robust Point Cloud Registration Revisited](https://arxiv.org/abs/2409.15615)
- [Sim(3)-TurboReg: Robust and Efficient Scale-Aware Registration via Tri-Scale Consistency](https://arxiv.org/abs/2611.14135)
- S. Rusinkiewicz, [A Symmetric Objective Function for ICP](https://pixl.cs.princeton.edu/pubs/Rusinkiewicz_2019_ASO/index.php), SIGGRAPH 2019

## Python

```python
import lichtfeld as lf

lf.ui.toggle_auto_model_alignment()     # Start, or stop a running search
lf.ui.get_model_alignment_state()       # .auto_running, .preview, .can_apply
lf.ui.apply_model_alignment()
```

These calls need an open alignment session.
