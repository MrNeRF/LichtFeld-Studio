# Camera RAW input

Camera RAW photos are decoded through LibRaw in the shared image-codec library
and can be used directly as dataset images. Extensions: CR2, CR3, CRW, ARW, SRF,
SR2, NEF, NRW, RAF, RW2, ORF, DNG, RWL, PEF, 3FR, FFF and IIQ. The extension
selects the decoder because many of these files are TIFF containers. Which camera
models work depends on LibRaw; DNG files with lossy JPEG or JPEG XL compression
are not supported.

## Pixel contract

- Output is UInt16 RGB with sRGB primaries and the sRGB transfer curve, using the
  camera's white balance and color matrix. At 16 bits this curve is finer than a
  14-bit linear sensor step everywhere, so tonal steps are kept.
- Values above sensor white after white balance are clipped. Scene-linear or
  ACES output is not provided yet.
- There is no automatic brightening and no per-photo white scaling, so equal
  exposures stay equal across a dataset.
- Pixels keep the sensor's row order; EXIF orientation is not applied, as for JPEG
  datasets. The camera's own JPEG crop is used when the file records one. Other
  cameras decode a few border pixels more, and COLMAP import warns about that.
- The white level is fixed per camera setting: the linear limit that Canon and Sony
  record, a fixed estimate for Nikon, or LibRaw's level for the camera model.
- A file that ends before its sensor data does is rejected.
- Lens corrections that a camera applies to its JPEGs are not applied to the RAW.
- To bound memory use, RAW photos are decoded in at most a quarter as many threads
  as the machine has, between two and eight.
- Thumbnails use the embedded JPEG preview when it is large enough.

## Training

A dataset with at least one camera RAW image always trains with 16-bit color.
Cameras are usually solved on JPEGs: when a COLMAP model names `IMG_1.JPG` and
the images folder only has `IMG_1.CR2`, the RAW photo is used. An existing JPEG
always wins over the RAW next to it. OPF and transforms.json datasets have to
name the RAW file itself.

Masks, depth and normal maps have to match the decoded RAW size. Maps made for the
camera's JPEG are rejected when the RAW keeps extra border pixels. The project
thumbnail cannot be taken from a RAW photo embedded in a project file.

Demosaicing a 50-megapixel photo takes several seconds. With CUDA and a
working nvImageCodec the result is cached losslessly and spilled to disk, so this
happens once per photo; without nvImageCodec every visit decodes again and a
warning is logged. Other
backends cache it only when images are undistorted.
