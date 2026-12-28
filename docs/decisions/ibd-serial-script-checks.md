# ibd-serial-script-checks

Status: current
Symbols: `use_serial_path`; `SMALL_BLOCK_THRESHOLD`

## Choice

Script checks run on the calling thread unless the block is in IBD, `collect_threads` is at least 2, and the block has at least 32 inputs.

## Because

`use_serial_path` is `(ibd_mode && ecdsa_collect_n < 2) || total_inputs < 32`. `collect_threads` reads `BLVM_ECDSA_COLLECT_THREADS`, defaults to 0, and clamps to `0..=8`. The serial arm calls `process_check` on this thread.

The other IBD arm runs only when that predicate is false, so the collect count is already at least 2. It splits the checks into that many chunks on `collect_pool`. A non-IBD block with at least 32 inputs uses the global pool's `par_iter`.

A per-block `par_iter` during IBD would share that global pool with the other block workers. The serial default keeps those workers on their own threads.

## Rejected

Always using `par_iter` for the block's script checks. Also rejected: an unbounded `par_iter` on the IBD arm. That arm is width-limited to the collect-thread count.

## Falsify

An IBD block with `collect_threads` below 2, or any block with fewer than 32 inputs, that takes the pool arm. Or an IBD block with at least 32 inputs and `collect_threads` at least 2 that stays on the calling thread.

## Anchors

`use_serial_path` and `SMALL_BLOCK_THRESHOLD` in `src/block/connect.rs`. `collect_threads` and `collect_pool` in `src/ecdsa_timers.rs`.
