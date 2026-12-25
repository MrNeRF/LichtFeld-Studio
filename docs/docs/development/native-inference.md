# Native model inference on GPU backends

LPIPS, DA3 Metric Large, AnyCalib and SAM2 use the native `.lfw` weight files on the CUDA,
Vulkan and Metal tensor backends. Select Vulkan before loading the model and creating
its input tensors:

```sh
./build/LichtFeld-Studio
```

The C++ equivalent is `GpuBackendScope{GpuBackend::Vulkan}` around weight loading
and input creation. Model execution follows the backend of its input and weights;
mixing CUDA and Vulkan tensors in a model call is rejected. The preprocessing
path and the Python SAM2 bindings also accept the Vulkan backend. Vulkan inference
does not require an available CUDA device.

Standalone preprocessing also follows this selection:

```sh
./build/LichtFeld-Studio preprocess /path/to/dataset
```

It writes depth and normal maps on Vulkan. The optional depth-anchor sidecar uses
CUDA training kernels, so Vulkan preprocessing leaves that cache for training
startup to generate. Downloading model weights does not require a GPU.

The Vulkan implementation uses the tensor backend's existing device, memory pool,
and command recorder. Weight uploads use owned staging memory, and inference uses
Vulkan tensor programs plus shaders for image sampling, convolution packing,
pooling, activation functions, and coordinate grids. It does not transfer the
model to CUDA for execution. The Metal backend runs the same portable operations
with its own kernels.

FP32 and FP16 model storage are supported. Vulkan computes these native inference
operations in FP32 and converts their outputs to the model's storage dtype.
FP16 outputs can therefore differ from CUDA's specialized FP16 kernels. Attention
processes queries in tiles with an 8 MiB score target, and ordinary convolution
packs at most a 16 MiB target of columns per tile; these targets do not include
model weights, activations, or every temporary tensor.

The existing LPIPS reference tests can be run against either backend with the test
runner argument `--tensor-backend=vulkan`. The DA3 and AnyCalib reference tests run on
CUDA and skip when their weights are not in the local model cache. SAM2 fixture tests
require the fixtures described in `tests/test_sam2.cpp`. Keep fixture comparisons separate
from direct comparisons between CUDA and Vulkan model outputs.

This support covers inference. The application's training path still requires
CUDA, and Vulkan inference currently uses the general tensor GEMM implementation.
