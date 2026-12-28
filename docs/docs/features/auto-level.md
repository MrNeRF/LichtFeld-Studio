---
title: Auto level
---

# Auto level

A camera solve without GPS, gravity or control points has no idea which way is down, so a scanned room often arrives lying on its side or upside down. **Auto level** finds the floor, turns the scene upright and puts the floor at height zero.

## Use it

1. Select the dataset in the scene graph, so that its cameras turn with it. A trained model or a point cloud works as well.
2. Open the **Align** tool and choose **Auto level** (the magnet).
3. Check the preview. If a wall or the ceiling ended up at the bottom, choose **Auto level** again to try the next direction.
4. Choose **Apply** to keep the result, or cancel to restore the original. Nothing is saved to the scene before you apply, and you can undo it afterwards.

The message in the view tells how sure the result is:

- **Floor found.** Surfaces and photos agree.
- **Best guess.** The direction may be right, but the scene does not prove it. Look before you apply.
- **Some photos are upside down against the others.** Part of the photos was placed wrongly by the camera solve. Turning the scene cannot repair that; align the photos again.

## What it looks at

Floors and ceilings are level and walls are upright. The tool searches for the direction that explains most flat surfaces this way, close to the direction in which the photos were held. The floor is the lowest clear level surface below the cameras, so a table does not count.

Photos taken with a phone are often stored lying on their side, with a rotation tag in the file. The tool reads that tag. If the photos have none, as with video frames or files that lost their metadata, the result is never reported as certain.

## Limits

- Without cameras, as for a model that was opened on its own, the floor and the ceiling look alike. The right direction is among the six that the button steps through.
- A sloping street is leveled as if it were flat.
- Photos that all look steeply down from one side, about 55 degrees or more, can make the first direction wrong. Another one of the six is right then.
- A capture of a single bare wall does not fix the tilt toward or away from the wall. Pick three points on the floor with the **Align** tool instead.
