# §774. A preset's masks keep their place on another shape

2026-12-06

A mask's shapes are placed in units of the picture's width, on both
axes (`mask::Pos`). On the frame they were drawn on that is exact. A
preset laid on a frame of another shape takes the same numbers, and
there they land elsewhere: a radial centred 0.855 widths from the top
of a 2:3 portrait sits at 57% of its height, and on a 3:2 landscape at
128%, below the picture. A preset with a radial around the subject
then makes a gradient rising from the bottom on every horizontal
frame.

**The rule.** A shape carried onto a picture of another shape
(`mask::Reframed`):

- keeps its place as a fraction of the width and of the height;
- keeps its size in pixels, measured against the short side, so it
  grows only where the picture is bigger, not where it is turned;
- keeps its angle.

The same holds for a linear gradient's ends, a brush stroke's points
and radius, and a sky or object pick's point. Repair patches are not
moved: they belong to the frame they were made on. A 90° turn
(`Turned`) is the case where the picture's shape follows the frame's,
and both go through one `Carry`.

**What a preset knows.** A preset now records the width over height of
the picture its masks were drawn on (`Preset::aspect`), taken from the
frame as shown, after its turn. It is written only when some
adjustment has a mask, and left out of the file otherwise, so a build
before this one reads the file and lays the masks as it always did.
A preset without it is laid as before. `Preset::reframed` moves the
masks to a frame's shape when the two differ by more than a
thousandth.

**Where it applies.** Everywhere a preset or a clipboard is laid on
another frame:

- saving a preset, and sync between frames (the source's shape);
- copy and paste of an edit, and of one mask;
- a preset at import, the startup preset and the headless `--preset`
  (`preset_at_start`, the frame's shape read from the file's header,
  with no decode);
- `greycard presets --apply`.

A frame edited before this keeps the masks it was given; laying the
preset again moves them. A preset saved before this has no shape to
start from: it is laid unmoved until it is saved again from a frame,
or the field is written in by hand.
