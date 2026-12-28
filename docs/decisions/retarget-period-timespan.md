# retarget-period-timespan

Status: current
Symbols: `retarget_bits`; `get_next_work_required`

## Choice

A difficulty retarget divides by the full period timespan. The measured span runs from the block `interval - 1` before the parent to the parent, which is one fewer interval than that divisor.

## Because

`required_bits` sets `first_height` to `parent_height - (interval - 1)` and passes `params.timespan` into `retarget_bits`. For the networks that retarget, that timespan is `DIFFICULTY_ADJUSTMENT_INTERVAL * TARGET_TIME_PER_BLOCK`. `retarget_bits` clamps the signed difference of the two timestamps to a quarter and four times that timespan, then multiplies the old target by the clamped span and divides by the timespan.

`get_next_work_required` uses the same divisor on its uncorrected path. It does not use `(prev_headers.len() - 1) * TARGET_TIME_PER_BLOCK`. The corrected helper does, and only when asked. Connect does not call the corrected helper.

## Rejected

Dividing by the number of intervals actually measured, including through `get_next_work_required_corrected`, on a network that must track Bitcoin. That changes the target on every retarget.

## Falsify

`retarget_bits` dividing by `(interval - 1) * spacing`, or connect calling `get_next_work_required_corrected`.

## Anchors

`retarget_bits` and `required_bits` in `src/pow.rs`. The uncorrected branch of `get_next_work_required_internal` in the same file.
