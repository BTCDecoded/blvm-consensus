# block-script-flags-not-paper

Status: current
Symbols: `get_block_script_verify_flags_core`; `get_block_script_flags`

## Choice

Connect uses one block-level mask from `get_block_script_verify_flags_core`. A script-flag exception replaces that mask. It is not the Orange Paper per-transaction function.

## Because

The core function starts from `SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_TAPROOT`. `SCRIPT_VERIFY_WITNESS_PUBKEYTYPE` is not in that base. If `script_flag_exceptions_lookup` returns a value, that value replaces the base. It is not ORed onto it. Active deployment bits are ORed afterward, including `DERSIG`, `CHECKLOCKTIMEVERIFY`, `CHECKSEQUENCEVERIFY`, and `NULLDUMMY`.

`get_block_script_flags` is the paper's piecewise rule: the exception, or else per-transaction `CalculateScriptFlags`. Connect does not use that function for the production mask. One mask is passed to every non-coinbase script check in the block.

## Rejected

ORing an exception onto the base three flags, or switching connect over to `get_block_script_flags` so each transaction computes its own mask. An exception block would keep witness and taproot bits the exception had cleared.

## Falsify

An exception lookup that leaves `SCRIPT_VERIFY_P2SH`, `SCRIPT_VERIFY_WITNESS`, or `SCRIPT_VERIFY_TAPROOT` set when the table value cleared them, or connect taking its mask from `get_block_script_flags`.

## Anchors

`get_block_script_verify_flags_core` and `get_block_script_flags` in `src/block/script_cache.rs`.
