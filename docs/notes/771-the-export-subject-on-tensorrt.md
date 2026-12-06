# §771. The export's Subject on TensorRT

2026-12-06

Once the finish stopped doing nothing (§769), a batch of 6 MP camera
JPEGs with Subject masks was bound by the Subject model on WebGPU:
286 ms a frame on an RTX 5070, the card busy 66% of the time. Two
sessions at once crashed in NVIDIA's Vulkan driver, with one WebGPU
context or two, so the model had to get quicker rather than doubled.

**The library.** A process loads one ONNX Runtime, and greycard's own
(pyke's archive, linked by `scripts/ort-dylib.sh`) has WebGPU and no
NVIDIA provider. Microsoft's NVIDIA build of the same version, 1.28.0
(the `onnxruntime-gpu` wheel, for CUDA 13, which knows the 5070's
sm_120), has TensorRT and CUDA and no WebGPU. So the export worker
alone takes it: the editor points the worker at it
(`GREYCARD_ORT_DYLIB`, the folder on `LD_LIBRARY_PATH`) when
`~/.local/share/greycard/nvidia` holds it, with the CUDA, cuDNN and
TensorRT libraries it loads (NVIDIA's wheels; of TensorRT's builder
resources only the card's own and PTX), 3.4 GB in all. The window keeps
greycard's library and WebGPU. Each kind of library is offered only
the providers it carries (`runtime::for_library`), which the NVIDIA
build is told apart by: its CUDA provider beside it.

**The provider.** TensorRT at fp16, CUDA registered under it for what
it leaves, on the WebGPU rewrite of BiRefNet lite (the same function).
The engine is compiled for the card on the first load, 252 s here, and
kept in `tensorrt/` beside the model; read back, 3 s.

**What it measured** (one picture, the whole call, planes included):

| | A matte | Against the CPU, pixels across one half |
|---|---|---|
| WebGPU | 257 ms | 0.018 to 0.41% on eight frames |
| CUDA | 175 ms | 0.016% |
| TensorRT | 36 ms | 0.003 to 0.09%, nearer than WebGPU on every frame |

In the export, 240 frames at 3024 × 2016: the matte 286 → 28 ms, the
batch 75.4 → 70.9 s. The batch is bound by the processor now (84%
busy, the finish of each frame slower with more of them at once), and
the card is 11% busy at 48 W where it was 66% at 139 W. The exports
differ by 0.017 of a level on average, an edge of the mask moved;
TensorRT's is the nearer the CPU's.

**Left open.** The first export after a new card, driver or TensorRT
waits minutes for its engine with nothing said; a command to build it
ahead would say it. The libraries are not packaged: the folder is put
there by hand. The time is now the processor's, which is where the
next step goes.
