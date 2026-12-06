# Overlap Subject mask inference with JPEG export

The export worker already writes one file while developing the next (§762).
For a batch of JPEGs with Subject and Background masks, it can now prepare
and render up to six photos at once. Each photo runs the normal decode,
develop, mask cache, and finish path. A dedicated thread owns the shared
WebGPU session and runs every inference. The pipeline uses the GPU by default
to resize the preview sent to the model and to refine the resulting mask.
Each of those operations falls back to the CPU when the GPU path is unavailable.

The worker still resolves filenames, submits writes, and reports completion
in set order. An export using the pipeline needs a discrete GPU, the WebGPU
Subject model, and at least 6 GiB of available RAM for photos up to 24 MP.
Retouches, other learned shapes, and stages that need the engine's device
use the ordinary export path. If a speculative render cannot be used, the
worker releases the shared session before retrying through the ordinary path.
The worker checks the source's file identity when it takes a rendered result.
Different spellings or versions of the same source run one at a time because
they can write the same mask cache slot.

The first comparison used 100 camera JPEGs at roughly 6 MP, a preset with Subject
and its inverse, and full-size JPEG exports at quality 78. On a Ryzen 9 5950X
with an RTX 5070, the original export worker took 80.87 s. Three pipeline runs
took 47.19 s, 46.31 s, and 46.34 s with fresh mask caches. The decoded JPEGs and
the masks matched the original worker pixel for pixel in all three runs.
