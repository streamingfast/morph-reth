//! StreamingFast Firehose tracing hooks for Morph block execution on `evm2`.
//!
//! `reth-firehose` derives the post-transaction `GasRefund` and `RewardTransactionFee` balance
//! changes from Ethereum gas rules because `evm2` settles gas after the root frame returns without
//! firing inspector hooks. [`MorphPostTxExtras`] supplies Morph's gas accounting and receipt
//! metadata (`MorphTrxOutput`) for both the live engine path (`FirehoseLiveHooks`) and staged sync
//! (`LiveChainHooks`).
//!
//! Tracing is only active once the process-wide tracer is initialized; otherwise every path runs
//! identically to untraced execution.

use crate::{MorphEvmConfig, evm::MorphEvm};
use alloy_primitives::U256;
use evm2::TxResult;
use firehose_tracer::{
    pb::sf::ethereum::r#type::v2::{BigInt, MorphTrxOutput},
    types::{BlockData, ReceiptData, TxType},
};
use morph_primitives::Block;
use morph_revm::MorphEvmTypes;
use reth_firehose::{
    FirehoseInspector, FirehoseLiveHooks, NoPreTxAdjust, PostTxExtras, PostTxGasAccounting,
};
use reth_primitives_traits::SealedBlock;
use std::ops::DerefMut;

fn u256_to_pb(value: U256) -> Option<BigInt> {
    (!value.is_zero()).then(|| BigInt {
        bytes: value.to_be_bytes_trimmed_vec(),
    })
}

/// Applies Morph's gas-fee rules and receipt metadata to Firehose traces.
///
/// - An L1 message has its gas paid on L1, so nothing is refunded or rewarded on L2 and no
///   `MorphTrxOutput` is emitted.
/// - A MorphTx paying its fee in an ERC-20 token moves no native balance for gas.
/// - Every other transaction is refunded at its effective gas price, and the fee recipient
///   (`BlockFees::coinbase`, which comes from `MorphEvmConfig::evm_env` and equals the configured
///   fee vault) receives the whole effective gas price of the consumed gas (Morph does not burn the
///   base fee) plus the L1 data fee, in one `RewardTransactionFee` change.
#[derive(Debug, Clone, Copy, Default)]
pub struct MorphPostTxExtras;

impl<'a> PostTxExtras<MorphEvm<'a>> for MorphPostTxExtras {
    fn emit_post_tx_extras<G: DerefMut<Target = firehose_tracer::Tracer>>(
        &self,
        _evm: &mut MorphEvm<'a>,
        _inspector: &FirehoseInspector<G>,
        _gas_used: u64,
        _base_fee: u64,
    ) {
    }

    fn gas_accounting_for_tx(
        &self,
        _evm: &mut MorphEvm<'a>,
        tx_result: &TxResult<MorphEvmTypes>,
        tx_type: TxType,
        ethereum: PostTxGasAccounting,
    ) -> PostTxGasAccounting {
        if tx_type == TxType::MorphL1Message || tx_result.ext.token_fee_info.is_some() {
            return PostTxGasAccounting::none();
        }

        PostTxGasAccounting {
            refund_gas_price: ethereum.refund_gas_price,
            reward_gas_price: ethereum.refund_gas_price,
            extra_reward: tx_result.ext.l1_data_fee,
        }
    }

    fn capture_receipt_extras(
        &self,
        tx_result: &TxResult<MorphEvmTypes>,
        tx_type: TxType,
    ) -> Option<Box<dyn FnOnce(&mut ReceiptData) + Send>> {
        if tx_type == TxType::MorphL1Message {
            return None;
        }

        let l1_fee = u256_to_pb(tx_result.ext.l1_data_fee);
        let fee_rate = tx_result
            .ext
            .token_fee_info
            .and_then(|info| u256_to_pb(info.price_ratio));
        let token_scale = tx_result
            .ext
            .token_fee_info
            .and_then(|info| u256_to_pb(info.scale));

        if l1_fee.is_none() && fee_rate.is_none() && token_scale.is_none() {
            return None;
        }

        let output = MorphTrxOutput {
            l1_fee,
            fee_rate,
            token_scale,
        };
        Some(Box::new(move |receipt: &mut ReceiptData| {
            receipt.morph_trx_output = Some(output);
        }))
    }
}

impl FirehoseLiveHooks for MorphEvmConfig {
    type PreTxAdjust = NoPreTxAdjust;
    type PostTxExtras = MorphPostTxExtras;

    fn adjust_block_data(&self, block: &SealedBlock<Block>, block_data: &mut BlockData) {
        block_data.morph_next_l1_msg_index = Some(block.header().next_l1_msg_index);
    }
}
