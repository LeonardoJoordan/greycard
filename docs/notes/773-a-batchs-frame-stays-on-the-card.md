# §773. A batch's frame stays on the card

2026-12-06

After §772, a batch of 6 MP camera JPEGs with Subject and Background
masks took 34.4 s for 240 frames. The processor was 64% busy, which
on the 5950X is its sixteen cores about full, since Linux gives each
core one thread before it doubles any up. The card was 30% busy.
Three things held a frame up:

- the model's preview, finished on the CPU (§769);
- the preview's resize, one at a time on one device;
- the copies around both: the develop went up to the card as 72 MB
  of floats, came back as 33 MB, and went up again twice.

**The preview on the shader.** The preview the Subject model sees is
drawn by the export's shader (`GpuFinish::model_preview`). Two
things made it the CPU's:

- **The curves.** A model's input keeps the curves' round trip
  through their encoding at every pixel. The shader always takes
  that trip, so it draws a model's input as the CPU does.
- **The hue's mean box.** On a picture made smaller, the CPU scales
  the box to the scene's pixels (`local_ab_at`'s reach). The shader
  now does the same, reading the reach from `minify.w`.

A whole frame made smaller is taken only where nothing is placed on
it. A local's mask, the vignette, the grain, the output sharpen, the
guide or the detail planes would land elsewhere on the smaller
picture. The model's view has none of these.

**Three renderers.** The export keeps three of the shader's renderers
(`GREYCARD_EXPORT_GPU_FINISHERS`, 1 to 8), and a frame takes whichever
is free. A frame's upload, read back and the copies on either side
take longer than its draw, so one frame's overlap another's. Each
wait is for its own submission (`PollType::Wait` with its index), not
for everything on the queue.

**Kept pages.** The export worker's allocator is jemalloc, set to
keep what it frees:

- `dirty_decay_ms:-1` and `muzzy_decay_ms:-1`, so freed pages are
  not handed back to the system;
- `oversize_threshold:0`, so large pictures are not sent to an arena
  that purges them;
- four arenas, so frame threads that live a frame each do not spread
  over 128 arenas.

glibc handed every 70 MB picture back and faulted it in again on the
next one: 18 million page faults over 240 frames. A zeroed
allocation of a megabyte or more is filled in place, because
jemalloc's own zeroing purges the pages and faults them again on
first use. With both, 1.2 million faults. The worker's resident size
stays where it was, since the next frame reuses the same pages. It
is the command-line binary's allocator, which the window runs an
export in, everywhere but on MSVC, which jemalloc does not build for.

**The preview made smaller on the card and drawn there.** The resize
and the preview's draw are one job on a renderer
(`Finisher::draw_resized`):

1. The develop goes up once, as floats.
2. The two Lanczos passes run with the CPU's weights.
3. A third pass packs the result into the texture the renderer
   draws from.
4. Only the 2048-pixel preview's eight bits come back.

The pack lets samples in as `Halves::from_image` does: a NaN becomes
0, anything past a half's largest is held there, and alpha is 0. It
rounds to the nearest half, ties to even, by hand, because the
RTX 5070's own conversion on a store cuts toward zero. Its test
checks both textures against the CPU's conversion bit for bit,
subnormals included. The preview is within 0.021 of a level of the
CPU's, at most 1.

**The finish draws from the same upload.** Beside the preview, the
same pass packs the whole develop into a half-float texture at its
full size. The frame's finish draws from it (`Finisher::draw_resident`)
with no half floats made on the processor and no upload. The walk
hands it on only where the picture the masks were made on is the
picture the walk ends at, checked two ways:

- `Arc::ptr_eq` on the two pictures;
- the samples' address recorded at the preview.

The walk holds that picture from the preview to the finish, so the
address cannot be another picture's. Every frame of the batch passed
the check. Anything else is uploaded as before. The finish drawn from
the kept texture is the uploaded one's bit for bit, on its renderer
or another.

**What it measured** (240 frames, 5950X, RTX 5070, the batch's edit):

| 240 frames | Batch | Processor | Card |
|---|---|---|---|
| §772 | 34.4 s | 64% | 30% |
| Preview on the shader | 27.0 s | 41% | 42% |
| And three renderers | 26.1 s | | |
| And kept pages | 24.2 s | | |
| And the preview made smaller on the card | 21.5 s | 44% | 43% |
| And the finish from the same upload | 19.4 s | 41% | 44% |

Per frame, the preview took 58 ms to resize plus 48 ms to finish,
and waited behind one lock; it now takes 41 ms in all. The finish's
draw went from 96 ms to 44 ms among nine frames.

**What it changes in the files.** The last two steps change no
pixel: their files are the step before's to the level. Against
§772, the masks move where the preview's rounding moves the model's
input: 0.004 of a level on average over the batch, 0.013 in the worst
file, up to 23 levels at a few pixels on a mask's edge, with no bias.

**Tried and left out.**

- **A device of the finish's own**, so its queue does not wait on
  the develop's work: 21.7 s against 21.4 s. The queue was not the
  bound, and the TensorRT Subject has its own context already.
- **Twelve or sixteen frames in flight**: no better than nine, since
  the frames' pixel budget holds about eleven.
- **Sixteen threads for rayon in place of 32**: about 4% here, where
  the spare threads spin. On a CPU-bound raw export the same cap
  cost 27%, so it waits for a pool of the pipelined path's own.

`GREYCARD_EXPORT_FAULTS` adds each span's page faults to the export's
diagnostics, and `a_frames_finish_timed` (ignored) times a frame's
finish on the card phase by phase.

**Left open.** The processor is the bound now, through its memory
more than its cores. A frame's develop takes 160 ms alone and 360 ms
among nine frames, and the decode and the encode stretch with it.
The Subject's inference is one session, 40 ms a frame and 45% busy,
and frames queue for it in bursts. Encoding the JPEGs on the card
(nvJPEG) would take the encode's 137 ms a frame off the processor, at
the cost of a second library and a second encoder whose files differ
from the CPU's.
