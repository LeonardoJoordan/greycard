# §775. Unfocused frames into their own folder

2026-12-06

A street race shot by day gives thousands of frames, and the sites that
sell them mark a gallery down for soft ones. A soft frame there is
usually very soft: the camera held focus on a runner behind, or on no
one. The batch export can now put each such frame's exported copy
under `desfocadas/` in the export folder instead of beside the others,
for a person to look through. The original is never touched, and
nothing is deleted.

**When it runs.** It is a switch in the batch export ("Separate photos
for focus review") with a strictness from 0 to 100, 50 by default, and
`--separate-unfocused <0-100>` on the command line. With the switch off
no model is loaded and no frame is read: the export runs as before. A
frame with stars, given in the camera or in greycard, is always
exported with the rest, even with no person found in it. This replaces
the earlier review folder ("Revisar foco"), which grouped bursts by a
whole-frame score; that score could not tell a sharp crowd from a soft
runner.

**Who is in the frame.** The people come from EoMT-S trained on COCO
panoptic, the model the Sky mask already ships (`ai::people`). A query
is kept when its person class reads 0.5 or more, and each cell of the
model's grid goes to the kept query with the highest class times mask
score, only where its own mask score is 0.5 or more (the Mask2Former
rule). The model takes the developed picture letterboxed to 640, read
two by two at the middle of each block and encoded through a table, so
its input costs no resize.

**How sharp a person is.** The reblur ratio (Crété et al., 2007) on
luma at about 1512 pixels on the long side (`sharpness::region_focus`):
the person's region, eroded 6 pixels at its edge so the outline against
the background does not count, is cut into 32-pixel tiles of the
picture's own grid. A tile counts when half its pixels are inside and
its mean step is over 1.5 levels. Each tile reads how much a 9-pixel
box blur takes from its steps, and the person reads the median of the
tiles, times 100. On the tester's frames a person in focus read 55 to
75, a soft one 20 to 53. It does not move with contrast, and only the
person counts, not the sharp crowd around them.

**The rule.** The line is `sharp = 34 + 0.4 × strictness`, 54 at 50.

- No person, or the largest one covers under 1% of the frame:
  unfocused.
- The largest person reads `sharp` or more: kept. The other people are
  not measured.
- Otherwise, among the up to eight largest people covering 0.5% or
  more, the frame is kept when those reading 15 above the line cover
  15% or more of what the soft ones cover. A small runner in focus
  behind a large soft one in front keeps the frame; a sharp spectator
  at the side of a soft pack does not.

**On the tester's 50 frames** (a Nikon Z6 II at a street race, 14 of
them rejects by the photographer's eye): 12 of the 14 go to
`desfocadas`, and no frame the photographer keeps does. The two that
stay are a sharp runner behind (74), large enough to keep the frame,
whose face a soft one in front (35) covers, which the rule cannot see;
and a frame whose one runner reads 64, as high as frames that are kept.
The numbers were fitted on these same frames, so a race of its own
should be read before the line is trusted; the strictness moves it.

**Its cost.** 240 FX small frames export in 19.9 s with the switch off
and 22.2 s with it on, about 12% more, through TensorRT. A frame's
reading runs on its own thread after the develop, beside the finish and
the encode, and only the writer waits for its answer: about 30 ms to
make the model's input, 70 ms in the model and 30 ms to measure, on
the CPU otherwise left to the other frames. Two WebGPU sessions running
at once crashed Dawn, so a process-wide turn (`runtime::webgpu_turn`)
lets one WebGPU model build or run at a time; TensorRT and CUDA do not
take it.
