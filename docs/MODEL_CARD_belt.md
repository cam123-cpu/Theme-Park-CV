# Model card: belt classifier

**There is no trained belt model yet.** This page records the limits of the synthetic crops it will start from
(`training/synth/belt_synth.py`). Synthetic data proves the code runs; it does not prove the model works.

## Limits of the synthetic crops
* **Side views prove nothing.** A side view is never BUCKLED (the latch cannot be checked), and in practice almost
  every side view ends up NOT_VISIBLE. A model can learn "side view = NOT_VISIBLE" from the angle alone.
* **Near misses** (`belt_mode` = `near_miss`): the tongue stops 0.1 to 1.5 strap widths short of the housing. The label
  is UNBUCKLED only when the gap can be read, otherwise NOT_VISIBLE, never BUCKLED. Good scores on wide gaps say
  nothing about these, so report their error rate separately. A tongue that is partly inserted is not drawn.
* **Few BUCKLED crops.** BUCKLED needs a metal tongue that stands out from its surroundings, its strap and the
  housing, and covers at least 16 source pixels. Most fastened belts we draw fail that and become NOT_VISIBLE.
* Labels, limits and drawings come from the same program. Only real, human-labelled crops can show accuracy.
