# sighash-undefined-is-all

Status: current
Symbols: `SighashType::from_byte`; `SighashType::is_all`

## Choice

Every sighash byte is kept. A base type other than NONE (`2`) or SINGLE (`3`) has ALL behavior. The block script mask does not set `SCRIPT_VERIFY_STRICTENC`.

## Because

`from_byte` stores the byte unchanged. The preimage is hashed with that same byte. `base_type` is `byte & 0x1f`. `is_all` is true when that base is not `0x02` and not `0x03`, so `0x00`, `0x01`, and any other base sign every output. ANYONECANPAY is bit 7 (`0x80`) and does not change the base.

`calculate_base_script_flags_for_block` adds `SCRIPT_VERIFY_DERSIG` when BIP66 is active. It does not add `SCRIPT_VERIFY_STRICTENC` or `SCRIPT_VERIFY_LOW_S`. The script check that rejects an undefined type runs only when STRICTENC is set. A block built from this mask does not take that branch.

## Rejected

Rejecting every byte other than `0x01`, `0x02`, `0x03`, and the ANYONECANPAY forms of those three. Also rejected: treating BIP66 as if it turned STRICTENC on. Legacy blocks contain signatures whose sighash byte is outside that set, including the legacy ALL byte `0x00`.

## Falsify

`is_all` returning false for a base other than 2 or 3, or the block flag builder setting `SCRIPT_VERIFY_STRICTENC`.

## Anchors

`SighashType` in `src/transaction_hash.rs`. `calculate_base_script_flags_for_block` in `src/block/script_cache.rs`. The STRICTENC branch is in `src/script/mod.rs` and runs only when that flag is set.
