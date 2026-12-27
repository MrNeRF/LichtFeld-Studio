# Collision

Tools > Collision generates a voxel child from one selected loaded splat, even if hidden.
The source stays unchanged; the collider follows its source and has an editable transform.
Cell size uses scene units. Auto reports its size and targets 8M surface samples, leaving
headroom without guaranteeing exportability. Opacity and cleanup/area filters control occupancy.

Visible colliders preview regardless of selection. Rendering > Collision controls preview
opacity (40% by default) and live Walk settings. Enter Walk from either camera toolbar;
hidden loaded colliders still participate. Spawns need clearance and supporting ground.
Movement stops at unsupported ledges.

File > Export > Collision or the collider context menu exports the selected format.
Replacing existing files requires approval; cancelling the picker writes nothing.

**SuperSplat** writes a v1.1 pair: `.voxel.json` metadata and `.voxel.bin` occupancy. Keep both
files together. It supports uniform scale and signed-axis rotations/reflections, not arbitrary
rotation, shear or nonuniform scale: align the source and regenerate first.

**Wavefront OBJ** writes the exposed faces of the voxels, including those around enclosed cavities,
as one quad mesh for physics engines and other 3D software. Coplanar faces are joined, so neighboring quads can meet partway along an edge.
Face normals are included, so voxels keep their flat sides when imported.
The collider's transform is baked in, including rotation and nonuniform scale. Coordinates use the
same axes as an exported splat PLY, so both line up when imported with the same settings.

**Low poly**, an option of the OBJ export, writes a simplified triangle mesh instead of the exact faces.
It is a closed surface that cuts the corners of the voxels. **Preview in scene** adds the mesh to the scene
with its triangle count and hides the voxels that would cover it; Walk still uses them. Exporting with the
same settings reuses the mesh. The preview is a snapshot: it does
not follow later edits of the collider. Rendering > Mesh > Wireframe shows its triangles.

- **Tolerance** is the average distance the surface may move, in cells. It is not a maximum.
- **Keep thin parts** (on by default) never lets the surface cross the center of a cell. Every occupied
  center stays inside the mesh and every empty one outside, so one-cell walls and gaps survive. Turning it
  off gives fewer triangles, but thin parts can shrink or vanish.
- **Smallest piece** drops separate pieces whose longest side is shorter. Scans often contain thousands of
  floating fragments, but small real objects can go with them, so it is off by default.
  It also fills enclosed cavities shorter than this, which **Keep thin parts** would otherwise keep.
- **Target triangles** keeps simplifying past the two rules above. The result can stay above the target
  when there are many pieces or holes.

For the smallest files, also increase the cell size and regenerate. Physics engines have their own limits:
Bullet, which Blender uses, accepts up to 2,097,152 triangles per mesh. The mesh is one concave surface, for
static colliders; engines usually need convex shapes for moving objects.

Generation allows 64 million sparse records; GPU memory and the SuperSplat pair's 24-bit indices
can impose lower limits. Increase cell size after a limit error; explicit sizes are never
silently changed. See [Command line](../cli.md#voxel-collision) for CLI and Python APIs.
