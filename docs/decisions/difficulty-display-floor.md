# difficulty-display-floor

Status: current
Symbols: `difficulty_from_bits`

## Choice

Displayed difficulty is at least 1. A zero target is difficulty 1, not zero and not infinity.

## Because

The function expands the compact bits and divides the genesis target by that target in `f64`. The genesis target is the value of compact `0x1d00ffff`. A zero expanded target returns `Ok(1.0)` before the division. A target whose `f64` conversion is `0.0` returns `Ok(1.0)` as well. Any smaller ratio is raised with `.max(1.0)`.

A target easier than the genesis target would otherwise display below 1. The floor keeps that display at 1. The genesis compact value itself is about 1.

## Rejected

Returning the raw ratio, including a fraction below 1. Also rejected: returning `0.0` or infinity for a zero target. Callers that print difficulty would show a value this function never returns.

## Falsify

`difficulty_from_bits` returning a value below 1, or returning an error for a zero expanded target instead of `Ok(1.0)`.

## Anchors

`difficulty_from_bits` in `src/pow.rs`.
