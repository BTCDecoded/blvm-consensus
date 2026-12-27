# hashstone-enables-hashcover

Status: current
Symbols: `ForkActivationTable::is_hashcover_active`; `hashstone_script_flags`; `panic_script_flags`

## Choice

An active Hashstone height turns on BIP360 P2MR and tapscript leaf `0xc2`. It does not turn Hashcover `OP_CHECKSHRINCS*` on. An active PANIC height does not turn `SCRIPT_VERIFY_CHECKSHRINCS` on.

## Because

`bip-tapscript-c2` leaves leaf `0xc0` unchanged and puts SHRINCS and P-521 keys in leaf `0xc2`. Hashstone’s flags are `SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_TAPSCRIPT_C2`. Hashcover remains the separate `0xc0` deployment: `SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS`.

`is_hashcover_active` is true only when the Hashcover height is set and the block is at or above it. `is_panic_active` reads only the PANIC height. `panic_script_flags` sets `SCRIPT_VERIFY_P2MR`, `SCRIPT_VERIFY_CSMUX`, and `SCRIPT_VERIFY_PANIC`. It does not set `SCRIPT_VERIFY_CHECKSHRINCS`. The table stores both Hashstone and PANIC as `u64::MAX` until an override.

When Hashstone and Delving or CHECKSIGMUX are both active, leaf `0xc2` follows `bip-tapscript-c2`. The draft says implementations of that document do not follow SHRINCSnet’s current `0xc2` rules.

## Rejected

Treating Hashstone as the old Hashcover-plus-P-521-on-`0xc0` deployment. Also rejected: adding `SCRIPT_VERIFY_CHECKSHRINCS` to the PANIC mask because PANIC already sets `SCRIPT_VERIFY_P2MR`.

## Falsify

`is_hashcover_active` true solely because Hashstone is active, `hashstone_script_flags` omitting `SCRIPT_VERIFY_TAPSCRIPT_C2`, or `panic_script_flags` including `SCRIPT_VERIFY_CHECKSHRINCS`.

## Anchors

`is_hashcover_active` in `src/activation.rs`. `hashcover_script_flags`, `hashstone_script_flags`, and `panic_script_flags` in `src/block/script_cache.rs`.
