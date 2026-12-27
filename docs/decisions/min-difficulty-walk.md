# min-difficulty-walk

Status: current
Symbols: `required_bits`; `PowParams::allow_min_difficulty`; `PowParams::enforce_bip94`

## Choice

A min-difficulty block is not the difficulty the next block inherits, except when that next block is itself still inside the exception.

## Because

Off a retarget boundary, when `allow_min_difficulty` is set and the block timestamp is later than the parent time plus two spacings, the required bits are `limit_bits`. Otherwise the function walks backward while the header's bits are still the limit and the height is not a boundary. It returns the first bits that are not the limit. Testnet and regtest set `allow_min_difficulty`. Mainnet does not, and off-boundary bits are the parent's bits.

On a boundary, `enforce_bip94` retargets from the first block of the period. The parent is the last block of the previous period and may itself be a min-difficulty exception. Testnet4 sets `enforce_bip94`. Mainnet, testnet, and signet retarget from the parent bits. Regtest returns the parent bits without calling `retarget_bits`.

## Rejected

Always copying the parent bits, including a min-difficulty parent, into the next block or into the retarget base. The exception would become the permanent difficulty until the next boundary, or the retarget would start from the easiest target.

## Falsify

An off-boundary block, more than two spacings after a real-difficulty parent, that does not get `limit_bits` on a network with the exception. Or a BIP94 boundary retarget whose base bits are the parent's.

## Anchors

The `allow_min_difficulty` walk and the `enforce_bip94` base selection in `required_bits` in `src/pow.rs`. `pow_params` in the same file.
