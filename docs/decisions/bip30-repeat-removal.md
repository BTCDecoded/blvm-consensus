# bip30-repeat-removal

Status: current
Symbols: `take_outputs_for_txid`; `is_bip30_repeat_block`

## Choice

On the two historical BIP30 repeats, every still-unspent output of that coinbase txid is removed before the new coinbase is inserted.

## Because

`connect_block_inner_with_tx_ids` calls `take_outputs_for_txid` only when the transaction is the coinbase and `is_bip30_repeat_block` is true. That predicate is height 91,842 or 91,880 with the known block hash.

The removal walks every outpoint whose hash is that txid, not the output indexes the new coinbase happens to recreate. Each removed coin becomes an undo entry with `new_utxo: None`. The BIP30 index entry for that txid is cleared. The following insert records only the new outputs. The coinbase size check reads the set length after this removal, so the removed coins are not reported as a shrinking coinbase.

## Rejected

Overwriting only the output indexes the new coinbase writes. An earlier output the new coinbase does not recreate would stay spendable under the same txid.

## Falsify

A BIP30 repeat height whose block hash does not match and is still stripped, or a matching block that leaves an old output of that txid in the set.

## Anchors

`take_outputs_for_txid` in `src/block/apply.rs`. The call in `connect_block_inner_with_tx_ids` in `src/block/connect.rs`. `is_bip30_repeat_block` in `src/bip_validation.rs`.
