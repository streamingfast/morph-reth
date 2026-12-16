//! StreamingFast Firehose tracing hooks for Morph block execution on `evm2`.
//!
//! `reth-firehose` derives the post-transaction `GasRefund` and `RewardTransactionFee` balance
//! changes from Ethereum gas rules because `evm2` settles gas after the root frame returns without
//! firing inspector hooks. [`MorphPreTxAdjust`] and [`MorphPostTxExtras`] supply Morph's multi-call
//! ERC-20 token-fee layout (Call Mode and Slot Mode), gas accounting, and receipt metadata
//! (`MorphTrxOutput`) for both the live engine path (`FirehoseLiveHooks`) and staged sync
//! (`LiveChainHooks`).
//!
//! Tracing is only active once the process-wide tracer is initialized; otherwise every path runs
//! identically to untraced execution.

use crate::{MorphEvmConfig, evm::MorphEvm};
use alloy_primitives::{Address, Log, U256};
use evm2::{
    Inspector, InspectorConfig, TxResult,
    interpreter::{Interpreter, Message, MessageKind, MessageResult},
};
use firehose_tracer::{
    pb::sf::ethereum::r#type::v2::{BigInt, MorphTrxOutput},
    types::{BlockData, Opcode, ReceiptData, TxEvent, TxType},
};
use morph_primitives::Block;
use morph_revm::{MorphEvmExt, MorphEvmTypes, SlotFeeTransfer};
use reth_firehose::{
    FirehoseInspector, FirehoseLiveHooks, PostTxExtras, PostTxGasAccounting, PreTxAdjust,
    ReceiptAdjust, WrapperRootCall,
};
use reth_primitives_traits::SealedBlock;
use std::ops::DerefMut;

fn u256_to_pb(value: U256) -> Option<BigInt> {
    (!value.is_zero()).then(|| BigInt {
        bytes: value.to_be_bytes_trimmed_vec(),
    })
}

/// Builds the 64-byte Solidity mapping preimage `left_pad_32(account) || balance_slot_be32` whose
/// `keccak256` hash equals the account's ERC-20 balance storage slot.
#[inline]
fn mapping_slot_preimage(account: Address, balance_slot: U256) -> [u8; 64] {
    let mut preimage = [0u8; 64];
    preimage[12..32].copy_from_slice(account.as_slice());
    preimage[32..64].copy_from_slice(&balance_slot.to_be_bytes::<32>());
    preimage
}

/// Emits a synthetic depth-1 child call (`executed_code == false`) representing a Slot-Mode ERC-20
/// fee deduction or refund transfer, recording both balance slots' `storage_changes` and their
/// 64-byte mapping `keccak_preimages`. Returns the 1-based `Call.index` of the synthetic call.
fn emit_slot_fee_call(tracer: &mut firehose_tracer::Tracer, transfer: &SlotFeeTransfer) -> u32 {
    tracer.on_call_enter(
        1,
        Opcode::Call as u8,
        transfer.from,
        transfer.token,
        &[],
        0,
        U256::ZERO,
    );
    let call_index = tracer.active_call_index().unwrap_or(0);

    if transfer.from_old != transfer.from_new {
        let from_preimage = mapping_slot_preimage(transfer.from, transfer.balance_slot);
        tracer.on_keccak_preimage(transfer.from_slot, &from_preimage);
        tracer.on_storage_change(
            transfer.token,
            transfer.from_slot,
            transfer.from_old,
            transfer.from_new,
        );
    }
    if transfer.to_old != transfer.to_new {
        let to_preimage = mapping_slot_preimage(transfer.to, transfer.balance_slot);
        tracer.on_keccak_preimage(transfer.to_slot, &to_preimage);
        tracer.on_storage_change(
            transfer.token,
            transfer.to_slot,
            transfer.to_old,
            transfer.to_new,
        );
    }

    tracer.on_call_exit(1, &[], 0, None, false);
    call_index
}

/// Adapts [`FirehoseInspector`] to Morph's protocol fee-token execution:
///
/// - Installs directly on the inner `evm2` instance (bypassing `FeeFrameFilter`) so real Call-Mode
///   ERC-20 `transfer` frames and their `Transfer` logs are traced.
/// - Suppresses read-only `STATICCALL balanceOf` fee checks (`message.ext.fee_frame &&
///   message.kind == MessageKind::StaticCall`) and any nested proxy calls beneath them.
/// - Emits pre-execution Slot-Mode fee deductions as synthetic depth-1 calls right before entering
///   the user's main call, advancing the journal cursor to the pre-nonce snapshot so sender nonce
///   changes and EIP-7702 authorizations stay on `calls[0]`.
/// - Records `fee_deduction_call_index`, `main_call_index`, and `fee_refund_call_index` on
///   `host.ext`, and discards failed post-execution Call-Mode refund subtrees swallowed by the
///   protocol.
struct MorphFirehoseInspector<G: DerefMut<Target = firehose_tracer::Tracer>> {
    inner: FirehoseInspector<G>,
    suppress_depth: usize,
}

impl<G: DerefMut<Target = firehose_tracer::Tracer>> MorphFirehoseInspector<G> {
    const fn new(inner: FirehoseInspector<G>) -> Self {
        Self {
            inner,
            suppress_depth: 0,
        }
    }

    fn flush_pending_slot_deduct(&self, host: &mut morph_revm::MorphEvm<'_>) {
        let Some((deduct, journal_end)) = host.ext_mut().pending_slot_deduct.take() else {
            return;
        };
        if host.ext().wrapped_token_fee_root {
            let idx = emit_slot_fee_call(&mut self.inner.tracer_mut(), &deduct);
            host.ext_mut().fee_deduction_call_index = idx;
            self.inner.advance_journal_cursor(journal_end);
        }
    }
}

impl<G: DerefMut<Target = firehose_tracer::Tracer>> Inspector<MorphEvmTypes>
    for MorphFirehoseInspector<G>
{
    #[inline]
    fn inspector_config(&self) -> InspectorConfig {
        if self.suppress_depth > 0 {
            InspectorConfig::without_steps()
        } else {
            <FirehoseInspector<G> as Inspector<MorphEvmTypes>>::inspector_config(&self.inner)
        }
    }

    fn initialize_interp(&mut self, interp: &mut Interpreter<'_, '_, MorphEvmTypes>) {
        if self.suppress_depth == 0 {
            self.inner.initialize_interp(interp);
        }
    }

    fn step(&mut self, interp: &mut Interpreter<'_, '_, MorphEvmTypes>) {
        if self.suppress_depth == 0 {
            self.inner.step(interp);
        }
    }

    fn step_end(&mut self, interp: &mut Interpreter<'_, '_, MorphEvmTypes>) {
        if self.suppress_depth == 0 {
            self.inner.step_end(interp);
        }
    }

    fn log(&mut self, log: &Log, host: &mut morph_revm::MorphEvm<'_>) {
        if self.suppress_depth == 0 {
            <FirehoseInspector<G> as Inspector<MorphEvmTypes>>::log(&mut self.inner, log, host);
        }
    }

    fn call(
        &mut self,
        interp: &mut Interpreter<'_, '_, MorphEvmTypes>,
        message: &mut Message<MorphEvmTypes>,
    ) -> Option<MessageResult<MorphEvmTypes>> {
        if self.suppress_depth > 0 {
            self.suppress_depth += 1;
            return None;
        }
        let is_top_level = message.depth == interp.host().initial_call_depth();
        if is_top_level && message.ext.fee_frame && message.kind == MessageKind::StaticCall {
            self.suppress_depth = 1;
            return None;
        }
        if is_top_level && !message.ext.fee_frame {
            self.flush_pending_slot_deduct(interp.host());
        }

        let out = self.inner.call(interp, message);

        if is_top_level && interp.host().ext().wrapped_token_fee_root {
            let idx = self.inner.tracer_mut().active_call_index().unwrap_or(0);
            let ext = interp.host().ext_mut();
            if message.ext.fee_frame {
                if ext.main_call_index == 0 {
                    ext.fee_deduction_call_index = idx;
                } else {
                    ext.fee_refund_call_index = idx;
                }
            } else {
                ext.main_call_index = idx;
            }
        }
        out
    }

    fn call_end(
        &mut self,
        interp: &mut Interpreter<'_, '_, MorphEvmTypes>,
        message: &Message<MorphEvmTypes>,
        result: &mut MessageResult<MorphEvmTypes>,
    ) {
        if self.suppress_depth > 0 {
            self.suppress_depth -= 1;
            if self.suppress_depth == 0 {
                self.inner
                    .advance_journal_cursor(interp.host().state().journal().len());
            }
            return;
        }

        let is_top_level = message.depth == interp.host().initial_call_depth();
        self.inner.call_end(interp, message, result);

        if is_top_level
            && message.ext.fee_frame
            && interp.host().ext().wrapped_token_fee_root
            && interp.host().ext().main_call_index > 0
            && !result.stop.is_success()
        {
            let failed_idx = std::mem::take(&mut interp.host().ext_mut().fee_refund_call_index);
            if failed_idx > 0 {
                self.inner
                    .tracer_mut()
                    .discard_completed_calls_from(failed_idx);
            }
        }
    }

    fn create(
        &mut self,
        interp: &mut Interpreter<'_, '_, MorphEvmTypes>,
        message: &mut Message<MorphEvmTypes>,
    ) -> Option<MessageResult<MorphEvmTypes>> {
        if self.suppress_depth > 0 {
            self.suppress_depth += 1;
            return None;
        }
        let is_top_level = message.depth == interp.host().initial_call_depth();
        if is_top_level && !message.ext.fee_frame {
            self.flush_pending_slot_deduct(interp.host());
        }

        let out = self.inner.create(interp, message);

        if is_top_level && !message.ext.fee_frame && interp.host().ext().wrapped_token_fee_root {
            interp.host().ext_mut().main_call_index =
                self.inner.tracer_mut().active_call_index().unwrap_or(0);
        }
        out
    }

    fn create_end(
        &mut self,
        interp: &mut Interpreter<'_, '_, MorphEvmTypes>,
        message: &Message<MorphEvmTypes>,
        result: &mut MessageResult<MorphEvmTypes>,
    ) {
        if self.suppress_depth > 0 {
            self.suppress_depth -= 1;
            return;
        }
        self.inner.create_end(interp, message, result);
    }

    fn selfdestruct(
        &mut self,
        contract: &Address,
        target: &Address,
        value: &U256,
        host: &mut morph_revm::MorphEvm<'_>,
    ) {
        if self.suppress_depth == 0 {
            <FirehoseInspector<G> as Inspector<MorphEvmTypes>>::selfdestruct(
                &mut self.inner,
                contract,
                target,
                value,
                host,
            );
        }
    }
}

/// Installs [`MorphFirehoseInspector`] without `FeeFrameFilter` and wraps ERC-20 token-fee
/// `MorphTx` executions in a synthetic root call (`calls[0]`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MorphPreTxAdjust;

impl<'a> PreTxAdjust<MorphEvm<'a>> for MorphPreTxAdjust {
    fn adjust_tx_event<G: DerefMut<Target = firehose_tracer::Tracer>>(
        &self,
        evm: &mut MorphEvm<'a>,
        inspector: &FirehoseInspector<G>,
        tx_event: &mut TxEvent,
        _sender: Address,
    ) {
        let uses_token_fee = tx_event.tx_type == TxType::Morph
            && tx_event
                .morph_trx_input
                .as_ref()
                .is_some_and(|input| input.fee_token_id != 0);

        *evm.ext_mut() = MorphEvmExt {
            wrapped_token_fee_root: uses_token_fee,
            ..MorphEvmExt::default()
        };

        if uses_token_fee {
            inspector.wrap_in_root_call(WrapperRootCall::from_tx_event(tx_event));
        }
    }

    fn install_inspector<G: DerefMut<Target = firehose_tracer::Tracer> + 'static>(
        &self,
        evm: &mut MorphEvm<'a>,
        inspector: FirehoseInspector<G>,
    ) {
        evm.set_unfiltered_inspector(MorphFirehoseInspector::new(inspector));
    }
}

/// Applies Morph's gas-fee rules, Slot-Mode post-tx fee refunds, and receipt metadata to Firehose
/// traces.
///
/// - An L1 message has its gas paid on L1, so nothing is refunded or rewarded on L2 and no
///   `MorphTrxOutput` is emitted.
/// - A MorphTx paying its fee in an ERC-20 token moves no native balance for gas and links its
///   executed fee deduction, main call, and fee refund child calls on `MorphTrxOutput`.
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

    fn emit_post_tx_extras_for_tx<G: DerefMut<Target = firehose_tracer::Tracer>>(
        &self,
        evm: &mut MorphEvm<'a>,
        inspector: &FirehoseInspector<G>,
        _tx_type: TxType,
        _tx_result: &TxResult<MorphEvmTypes>,
        _gas_used: u64,
        _base_fee: u64,
    ) {
        if evm.ext().wrapped_token_fee_root
            && let Some(refund) = evm.ext_mut().slot_fee_refund.take()
        {
            let idx = emit_slot_fee_call(&mut inspector.tracer_mut(), &refund);
            evm.ext_mut().fee_refund_call_index = idx;
        }
    }

    fn gas_accounting_for_tx(
        &self,
        _evm: &mut MorphEvm<'a>,
        tx_type: TxType,
        tx_result: &TxResult<MorphEvmTypes>,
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
        evm: &mut MorphEvm<'a>,
        tx_type: TxType,
        tx_result: &TxResult<MorphEvmTypes>,
    ) -> Option<ReceiptAdjust> {
        let ext = std::mem::take(evm.ext_mut());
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

        let (fee_deduction_call_index, main_call_index, fee_refund_call_index) =
            if ext.wrapped_token_fee_root {
                (
                    ext.fee_deduction_call_index,
                    ext.main_call_index,
                    ext.fee_refund_call_index,
                )
            } else {
                (0, 0, 0)
            };

        if l1_fee.is_none()
            && fee_rate.is_none()
            && token_scale.is_none()
            && fee_deduction_call_index == 0
            && main_call_index == 0
            && fee_refund_call_index == 0
        {
            return None;
        }

        let output = MorphTrxOutput {
            l1_fee,
            fee_rate,
            token_scale,
            fee_deduction_call_index,
            main_call_index,
            fee_refund_call_index,
        };
        Some(Box::new(move |receipt: &mut ReceiptData| {
            receipt.morph_trx_output = Some(output);
            // Chain-agnostic hint for the tracer: which child of the synthetic wrapper root
            // is the main call. Only set for the token-fee wrapper layout.
            receipt.wrapped_main_call_index = (main_call_index > 0).then_some(main_call_index);
        }))
    }
}

impl FirehoseLiveHooks for MorphEvmConfig {
    type PreTxAdjust = MorphPreTxAdjust;
    type PostTxExtras = MorphPostTxExtras;

    fn adjust_block_data(&self, block: &SealedBlock<Block>, block_data: &mut BlockData) {
        block_data.morph_next_l1_msg_index = Some(block.header().next_l1_msg_index);
    }
}
