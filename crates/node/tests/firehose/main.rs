//! Firehose output of a Morph node driven through the Engine API and staged sync.
//!
//! The tracer is process-wide, so every test in this binary writes to one in-memory buffer and
//! finds its own blocks by hash.

use alloy_consensus::{BlockHeader, proofs, transaction::TxHashRef};
use alloy_eips::eip2718::Decodable2718;
use alloy_primitives::{Address, B256, Bytes, Sealable, U256, address, b256};
use alloy_rpc_types_engine::PayloadAttributes;
use alloy_signer_local::PrivateKeySigner;
use base64::Engine as _;
use firehose_tracer::pb::sf::ethereum::r#type::v2::{
    BigInt, Block as FireBlock, TransactionTrace, TransactionTraceStatus, balance_change::Reason,
    transaction_trace::Type as FireTxType,
};
use firehose_tracer_test::BlockInvariants;
use jsonrpsee::core::client::ClientT;
use morph_evm::{MorphEvmConfig, MorphEvmFactory};
use morph_node::test_utils::{
    L1MessageBuilder, MorphTestNode, MorphTxBuilder, TestNodeBuilder, sign_authorization,
    wallet_at_index,
};
use morph_payload_types::{
    AssembleL2BlockParams, ExecutableL2Data, MorphBuiltPayload, MorphPayloadAttributes,
    MorphPayloadTypes, SafeL2Data,
};
use morph_primitives::{MorphHeader, MorphTxEnvelope};
use prost::Message as _;
use reth_evm::{ConfigureEvm, database::StateProviderDatabase, execute::Executor};
use reth_node_api::{PayloadKind, PayloadTypes};
use reth_payload_builder::BuildNewPayload;
use reth_payload_primitives::BuiltPayload;
use reth_primitives_traits::SealedBlock;
use reth_provider::{
    BlockReader, BlockReaderIdExt, ChainSpecProvider, ReceiptProvider, StateProvider,
    StateProviderFactory, TransactionsProvider,
};
use reth_transaction_pool::TransactionPool;
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

/// Chain ID of `tests/assets/test-genesis.json`.
const TEST_CHAIN_ID: u64 = 2910;

/// Fee vault configured in `tests/assets/test-genesis.json`; the block beneficiary during execution.
const FEE_VAULT: Address = address!("0x530000000000000000000000000000000000000a");

const POLL_BUDGET: Duration = Duration::from_secs(10);

fn signer(index: u32) -> PrivateKeySigner {
    wallet_at_index(index, TEST_CHAIN_ID)
}

/// Installs the process-wide tracer on first use. Must run before a node is built, since the node
/// decides at build time whether built payloads may skip execution on import.
fn tracer_output() -> &'static firehose_tracer::InMemoryBuffer {
    static OUTPUT: OnceLock<firehose_tracer::InMemoryBuffer> = OnceLock::new();
    OUTPUT.get_or_init(|| {
        reth_firehose::init_tracer_with_buffer(TEST_CHAIN_ID, Some(0), Some(0), Some(0))
    })
}

/// Every `FIRE BLOCK` emitted so far with the given hash.
fn fire_blocks_with_hash(hash: B256) -> Vec<FireBlock> {
    let output = tracer_output().get_bytes();
    let text = String::from_utf8(output).expect("tracer output is UTF-8");
    text.lines()
        .filter(|line| line.starts_with("FIRE BLOCK "))
        .map(|line| {
            let payload = line.rsplit(' ').next().expect("FIRE BLOCK payload");
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(payload)
                .expect("FIRE BLOCK payload is base64");
            FireBlock::decode(bytes.as_slice()).expect("FIRE BLOCK payload is a block")
        })
        .filter(|block| block.hash == hash.as_slice())
        .collect()
}

/// Waits for the block with `hash` to be emitted once, validates Firehose block invariants, and
/// returns it.
async fn traced_block(hash: B256) -> eyre::Result<FireBlock> {
    let deadline = Instant::now() + POLL_BUDGET;
    loop {
        let mut blocks = fire_blocks_with_hash(hash);
        match blocks.len() {
            0 if Instant::now() < deadline => tokio::time::sleep(Duration::from_millis(25)).await,
            0 => return Err(eyre::eyre!("block {hash} was never traced")),
            1 => {
                let block = blocks.remove(0);
                BlockInvariants::assert(&block)
                    .map_err(|err| eyre::eyre!("Firehose block invariants violated:\n{err}"))?;
                return Ok(block);
            }
            n => return Err(eyre::eyre!("block {hash} was traced {n} times")),
        }
    }
}

async fn start_node() -> eyre::Result<MorphTestNode> {
    tracer_output();
    let (mut nodes, _wallet) = TestNodeBuilder::new().build().await?;
    Ok(nodes.pop().expect("one node"))
}

async fn send_to_pool(node: &MorphTestNode, raw: Bytes) -> eyre::Result<B256> {
    let hash: B256 = node
        .rpc_client()
        .ok_or_else(|| eyre::eyre!("node has no RPC client"))?
        .request("eth_sendRawTransaction", (raw,))
        .await?;
    let deadline = Instant::now() + POLL_BUDGET;
    while !node.inner.pool.contains(&hash) {
        if Instant::now() > deadline {
            return Err(eyre::eyre!("transaction {hash} never reached the pool"));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    Ok(hash)
}

async fn assemble_and_import(
    node: &MorphTestNode,
    params: AssembleL2BlockParams,
) -> eyre::Result<ExecutableL2Data> {
    let client = node.auth_server_handle().http_client();
    let data: ExecutableL2Data = client.request("engine_assembleL2Block", (params,)).await?;
    let _: MorphHeader = client
        .request("engine_newL2BlockV2", (data.clone(),))
        .await?;
    Ok(data)
}

fn big(value: &Option<BigInt>) -> U256 {
    value
        .as_ref()
        .map(|value| U256::from_be_slice(&value.bytes))
        .unwrap_or_default()
}

/// `(address, increase, decrease)` of every balance change of `trace` with `reason`.
fn balance_deltas(trace: &TransactionTrace, reason: Reason) -> Vec<(Address, U256, U256)> {
    trace
        .calls
        .iter()
        .flat_map(|call| &call.balance_changes)
        .filter(|change| change.reason == reason as i32)
        .map(|change| {
            let (old, new) = (big(&change.old_value), big(&change.new_value));
            (
                Address::from_slice(&change.address),
                new.saturating_sub(old),
                old.saturating_sub(new),
            )
        })
        .collect()
}

fn eip1559_call(
    signer: &PrivateKeySigner,
    nonce: u64,
    to: Address,
    value: u64,
    gas_limit: u64,
) -> eyre::Result<Bytes> {
    use alloy_consensus::{SignableTransaction, TxEip1559};
    use alloy_eips::eip2718::Encodable2718;
    use alloy_primitives::TxKind;
    use alloy_signer::SignerSync;

    let tx = TxEip1559 {
        chain_id: TEST_CHAIN_ID,
        nonce,
        gas_limit,
        max_fee_per_gas: 20_000_000_000,
        max_priority_fee_per_gas: 1_000_000_000,
        to: TxKind::Call(to),
        value: U256::from(value),
        access_list: Default::default(),
        input: Bytes::new(),
    };
    let signature = signer.sign_hash_sync(&tx.signature_hash())?;
    Ok(MorphTxEnvelope::Eip1559(tx.into_signed(signature))
        .encoded_2718()
        .into())
}

/// A block the node assembles itself is inserted into the engine tree before it is imported, which
/// would skip the execution that tracing observes. The node must execute it on import instead.
#[tokio::test(flavor = "multi_thread")]
async fn assembled_block_is_traced_once_on_import() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let tx_hash = send_to_pool(
        &node,
        eip1559_call(&signer(0), 0, Address::with_last_byte(0x10), 101, 21_000)?,
    )
    .await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    assert_eq!(data.transactions.len(), 1, "the pooled transfer is included");

    let block = traced_block(data.hash).await?;
    assert_eq!(block.number, 1);
    assert_eq!(
        block.header.as_ref().expect("header").morph_next_l1_msg_index,
        Some(0)
    );
    assert_eq!(block.transaction_traces.len(), 1);
    assert_eq!(block.transaction_traces[0].hash, tx_hash.as_slice());
    Ok(())
}

/// Morph credits the beneficiary the whole effective gas price of the consumed gas plus the L1
/// data fee, refunds unused gas at the effective gas price, and records `l1_fee` on the receipt.
#[tokio::test(flavor = "multi_thread")]
async fn eth_fee_balance_changes_follow_morph_fee_rules() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let signer = signer(1);
    let sender = signer.address();
    // Leaves unused gas to refund and a fee cap above base fee plus tip, so the effective price
    // differs from both the cap and the base fee.
    let tx_hash = send_to_pool(
        &node,
        eip1559_call(&signer, 0, Address::with_last_byte(0x42), 100, 60_000)?,
    )
    .await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    let block = traced_block(data.hash).await?;
    let trace = &block.transaction_traces[0];

    let receipt = node
        .inner
        .provider
        .receipt_by_hash(tx_hash)?
        .ok_or_else(|| eyre::eyre!("missing receipt"))?;
    let l1_fee = receipt.l1_fee();
    assert!(!l1_fee.is_zero(), "the test genesis charges an L1 data fee");

    let price = big(&trace.gas_price);
    let gas_limit = U256::from(trace.gas_limit);
    let gas_used = U256::from(trace.gas_used);

    assert_eq!(
        balance_deltas(trace, Reason::GasBuy),
        vec![(sender, U256::ZERO, gas_limit * price + l1_fee)],
        "the gas buy includes the L1 data fee"
    );
    assert_eq!(
        balance_deltas(trace, Reason::GasRefund),
        vec![(sender, (gas_limit - gas_used) * price, U256::ZERO)],
    );
    assert_eq!(
        balance_deltas(trace, Reason::RewardTransactionFee),
        vec![(FEE_VAULT, gas_used * price + l1_fee, U256::ZERO)],
        "one reward carries the full execution fee and the L1 data fee"
    );

    let morph_output = trace
        .receipt
        .as_ref()
        .expect("receipt")
        .morph_trx_output
        .as_ref()
        .expect("ETH tx with L1 fee emits morph_trx_output");
    assert_eq!(big(&morph_output.l1_fee), l1_fee);
    assert!(morph_output.fee_rate.is_none());
    assert!(morph_output.token_scale.is_none());
    Ok(())
}

/// L1 messages pay for gas on L1: they emit `TrxTypeMorphL1Message` + `MorphL1MessageTrxInput`,
/// advance `BlockHeader.morph_next_l1_msg_index`, bump the sender nonce, and move no L2 gas fee.
#[tokio::test(flavor = "multi_thread")]
async fn l1_messages_trace_morph_metadata_and_move_no_gas_fees() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let sender = address!("0x00000000000000000000000000000000000fee01");
    let messages = (0..2)
        .map(|queue_index| {
            L1MessageBuilder::new(queue_index)
                .with_sender(sender)
                .with_target(Address::with_last_byte(0x12))
                .build_encoded()
        })
        .collect();
    let data = assemble_and_import(
        &node,
        AssembleL2BlockParams {
            number: 1,
            transactions: messages,
            timestamp: None,
        },
    )
    .await?;
    let block = traced_block(data.hash).await?;
    assert_eq!(
        block.header.as_ref().expect("header").morph_next_l1_msg_index,
        Some(2)
    );
    assert_eq!(block.transaction_traces.len(), 2);

    for (index, trace) in block.transaction_traces.iter().enumerate() {
        assert_eq!(trace.r#type, FireTxType::TrxTypeMorphL1Message as i32);
        assert_eq!(trace.nonce, 0);
        assert!(trace.gas_price.is_none());
        assert!(trace.v.is_empty());
        assert!(trace.r.is_empty());
        assert!(trace.s.is_empty());
        assert!(trace.morph_trx_input.is_none());
        assert_eq!(
            trace
                .morph_l1_message_trx_input
                .as_ref()
                .expect("morph_l1_message_trx_input")
                .queue_index,
            index as u64
        );
        assert!(
            trace
                .receipt
                .as_ref()
                .expect("receipt")
                .morph_trx_output
                .is_none(),
            "L1 message has no MorphTrxOutput"
        );

        for reason in [
            Reason::GasBuy,
            Reason::GasRefund,
            Reason::RewardTransactionFee,
        ] {
            assert!(
                balance_deltas(trace, reason).is_empty(),
                "L1 message {index} must not carry {reason:?}"
            );
        }
        let nonce_changes: Vec<_> = trace
            .calls
            .iter()
            .flat_map(|call| &call.nonce_changes)
            .map(|change| {
                (
                    Address::from_slice(&change.address),
                    change.old_value,
                    change.new_value,
                )
            })
            .collect();
        assert_eq!(
            nonce_changes,
            vec![(sender, index as u64, index as u64 + 1)]
        );
    }
    Ok(())
}

/// MorphTx V1 paying ETH (`fee_token_id == 0`) emits `TrxTypeMorph`, `MorphTrxInput` (version,
/// reference, memo), `MorphTrxOutput.l1_fee`, and Morph ETH gas accounting.
#[tokio::test(flavor = "multi_thread")]
async fn morph_tx_v1_eth_fee_traces_input_output_and_fees() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let signer = signer(0);
    let sender = signer.address();
    let reference = b256!("0x11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff");
    let memo = Bytes::from_static(b"morph-firehose-v1-eth");

    let raw = MorphTxBuilder::new(TEST_CHAIN_ID, signer, 0)
        .with_v1_eth_fee()
        .with_to(Address::with_last_byte(0x21))
        .with_value(U256::from(250))
        .with_gas_limit(60_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .with_reference(reference)
        .with_memo(memo.clone())
        .build_signed()?;

    let tx_hash = send_to_pool(&node, raw).await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    let block = traced_block(data.hash).await?;
    let trace = &block.transaction_traces[0];

    assert_eq!(trace.hash, tx_hash.as_slice());
    assert_eq!(trace.r#type, FireTxType::TrxTypeMorph as i32);
    assert!(trace.morph_l1_message_trx_input.is_none());

    let input = trace
        .morph_trx_input
        .as_ref()
        .expect("MorphTx carries morph_trx_input");
    assert_eq!(input.version, 1);
    assert_eq!(input.fee_token_id, 0);
    assert!(input.fee_limit.is_none());
    assert_eq!(input.reference, reference.as_slice());
    assert_eq!(input.memo, memo.as_ref());

    let receipt = node
        .inner
        .provider
        .receipt_by_hash(tx_hash)?
        .ok_or_else(|| eyre::eyre!("missing receipt"))?;
    let l1_fee = receipt.l1_fee();
    assert!(!l1_fee.is_zero());

    let output = trace
        .receipt
        .as_ref()
        .expect("receipt")
        .morph_trx_output
        .as_ref()
        .expect("morph_trx_output");
    assert_eq!(big(&output.l1_fee), l1_fee);
    assert!(output.fee_rate.is_none());
    assert!(output.token_scale.is_none());

    let price = big(&trace.gas_price);
    let gas_limit = U256::from(trace.gas_limit);
    let gas_used = U256::from(trace.gas_used);
    assert_eq!(
        balance_deltas(trace, Reason::GasBuy),
        vec![(sender, U256::ZERO, gas_limit * price + l1_fee)]
    );
    assert_eq!(
        balance_deltas(trace, Reason::GasRefund),
        vec![(sender, (gas_limit - gas_used) * price, U256::ZERO)]
    );
    assert_eq!(
        balance_deltas(trace, Reason::RewardTransactionFee),
        vec![(FEE_VAULT, gas_used * price + l1_fee, U256::ZERO)]
    );
    Ok(())
}

/// MorphTx V2 paying ETH (`fee_token_id == 0`) populates EIP-7702 `set_code_authorizations`,
/// distinguishes applied vs discarded tuples, and records `address_delegates_to` when calling the
/// delegated authority.
#[tokio::test(flavor = "multi_thread")]
async fn morph_tx_v2_eth_fee_traces_set_code_authorizations() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    tracer_output();

    // Minimal delegate contract: STOP (0x00)
    let delegate = address!("0x000000000000000000000000000000000000c0de");
    let (mut nodes, _wallet) = TestNodeBuilder::new()
        .with_account_code(delegate, "0x00")
        .build()
        .await?;
    let node = nodes.pop().expect("one node");

    let tx_signer = signer(1);
    let authority_signer = signer(2);
    let authority = authority_signer.address();

    let valid_auth = sign_authorization(&authority_signer, TEST_CHAIN_ID, delegate, 0)?;
    // Nonce mismatch so the second tuple must be discarded by EIP-7702 validation.
    let discarded_auth = sign_authorization(&authority_signer, TEST_CHAIN_ID, delegate, 99)?;

    let reference = b256!("0xabcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789");
    let memo = Bytes::from_static(b"morph-firehose-v2-auth");

    let raw = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer, 0)
        .with_v2_eth_fee()
        .with_to(authority)
        .with_gas_limit(120_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .with_reference(reference)
        .with_memo(memo.clone())
        .with_authorization_list(vec![valid_auth, discarded_auth])
        .build_signed()?;

    let tx_hash = send_to_pool(&node, raw).await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    let block = traced_block(data.hash).await?;
    let trace = &block.transaction_traces[0];

    assert_eq!(trace.hash, tx_hash.as_slice());
    assert_eq!(trace.r#type, FireTxType::TrxTypeMorph as i32);
    assert_eq!(trace.status, TransactionTraceStatus::Succeeded as i32);

    let input = trace.morph_trx_input.as_ref().expect("morph_trx_input");
    assert_eq!(input.version, 2);
    assert_eq!(input.fee_token_id, 0);
    assert_eq!(input.reference, reference.as_slice());
    assert_eq!(input.memo, memo.as_ref());

    assert_eq!(trace.set_code_authorizations.len(), 2);
    let first = &trace.set_code_authorizations[0];
    assert_eq!(first.authority.as_deref(), Some(authority.as_slice()));
    assert_eq!(first.address, delegate.as_slice());
    assert_eq!(first.nonce, 0);
    assert!(!first.discarded, "valid authorization must not be discarded");

    let second = &trace.set_code_authorizations[1];
    assert_eq!(second.authority.as_deref(), Some(authority.as_slice()));
    assert_eq!(second.nonce, 99);
    assert!(second.discarded, "wrong-nonce authorization must be discarded");

    let root = &trace.calls[0];
    assert_eq!(root.address, authority.as_slice());
    assert_eq!(
        root.address_delegates_to.as_deref(),
        Some(delegate.as_slice()),
        "calling the delegated authority resolves address_delegates_to"
    );
    Ok(())
}

/// A safe block is rebuilt by the payload builder before it is imported, so it takes the same
/// path as an assembled block and must be traced when imported.
#[tokio::test(flavor = "multi_thread")]
async fn safe_block_is_traced_on_import() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let genesis = node
        .inner
        .provider
        .sealed_header_by_number_or_tag(alloy_rpc_types_eth::BlockNumberOrTag::Latest)?
        .ok_or_else(|| eyre::eyre!("missing genesis header"))?;
    let raw = eip1559_call(&signer(2), 0, Address::with_last_byte(0x22), 102, 21_000)?;
    let tx: MorphTxEnvelope = Decodable2718::decode_2718(&mut raw.as_ref())?;
    let tx_hash = *tx.tx_hash();

    let safe = SafeL2Data {
        number: 1,
        gas_limit: genesis.gas_limit(),
        base_fee_per_gas: None,
        timestamp: genesis.timestamp() + 1,
        transactions: vec![raw],
        parent_hash: None,
    };
    let header: MorphHeader = node
        .auth_server_handle()
        .http_client()
        .request("engine_newSafeL2Block", (safe,))
        .await?;

    let block = traced_block(header.hash_slow()).await?;
    assert_eq!(block.number, 1);
    assert_eq!(block.transaction_traces.len(), 1);
    assert_eq!(block.transaction_traces[0].hash, tx_hash.as_slice());
    assert!(
        node.inner.provider.transaction_by_hash(tx_hash)?.is_some(),
        "the safe block was imported"
    );
    Ok(())
}

/// A block that executes but fails post-execution validation is discarded, and the next valid
/// block at the same height is still traced.
#[tokio::test(flavor = "multi_thread")]
async fn block_failing_validation_is_not_traced() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let payload = build_payload(&node).await?;
    let mut block = payload.block().clone_block();
    block.header.inner.state_root = B256::repeat_byte(0xff);
    block.header.inner.transactions_root =
        proofs::calculate_transaction_root(&block.body.transactions);
    let tampered = SealedBlock::seal_slow(block);
    let tampered_hash = tampered.hash();

    let status = node
        .inner
        .add_ons_handle
        .beacon_engine_handle
        .new_payload(MorphPayloadTypes::block_to_payload(tampered, None))
        .await?;
    assert!(
        status.is_invalid(),
        "tampered state root is rejected: {status:?}"
    );

    let valid_hash = payload.block().hash();
    let status = node
        .inner
        .add_ons_handle
        .beacon_engine_handle
        .new_payload(MorphPayloadTypes::block_to_payload(
            payload.block().clone(),
            None,
        ))
        .await?;
    assert!(
        status.is_valid(),
        "untampered block is accepted: {status:?}"
    );

    assert_eq!(traced_block(valid_hash).await?.number, 1);
    assert!(
        fire_blocks_with_hash(tampered_hash).is_empty(),
        "a block failing validation must not be emitted"
    );
    Ok(())
}

/// Morph replaces SELFDESTRUCT with an undefined instruction, so calling it halts the call without
/// destroying anything, and the trace must not report a self-destruct.
#[tokio::test(flavor = "multi_thread")]
async fn disabled_selfdestruct_is_not_reported() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    tracer_output();
    let target = address!("0x000000000000000000000000000000000000dead");
    // CALLER SELFDESTRUCT
    let (mut nodes, _wallet) = TestNodeBuilder::new()
        .with_account_code(target, "0x33ff")
        .build()
        .await?;
    let node = nodes.pop().expect("one node");

    let gas_limit = 100_000;
    let tx_hash = send_to_pool(&node, eip1559_call(&signer(3), 0, target, 100, gas_limit)?).await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    let block = traced_block(data.hash).await?;
    let trace = &block.transaction_traces[0];
    assert_eq!(trace.hash, tx_hash.as_slice());

    assert_eq!(trace.status, TransactionTraceStatus::Failed as i32);
    assert_eq!(trace.gas_used, gas_limit, "a halt consumes all the gas");
    let root = &trace.calls[0];
    assert!(root.status_failed);
    assert!(!root.suicide, "an undefined SELFDESTRUCT destroys nothing");
    assert!(
        balance_deltas(trace, Reason::SuicideWithdraw).is_empty()
            && balance_deltas(trace, Reason::SuicideRefund).is_empty()
    );
    Ok(())
}

/// Staged-sync batch execution (`MorphEvmConfig::batch_executor`) must produce the exact same
/// Firehose protobuf `Block` as live Engine API import for blocks combining L1 messages,
/// MorphTx (ETH-fee), and standard EIP-1559 transactions.
#[tokio::test(flavor = "multi_thread")]
async fn staged_sync_batch_executor_matches_live_import() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let l1_sender = address!("0x00000000000000000000000000000000000fee99");
    let l1_msg = L1MessageBuilder::new(0)
        .with_sender(l1_sender)
        .with_target(Address::with_last_byte(0x91))
        .build_encoded();

    let morph_tx = MorphTxBuilder::new(TEST_CHAIN_ID, signer(0), 0)
        .with_v1_eth_fee()
        .with_to(Address::with_last_byte(0x92))
        .with_value(U256::from(333))
        .with_gas_limit(60_000)
        .with_fees(20_000_000_000, 2_000_000_000)
        .with_reference(b256!(
            "0x99887766554433221100ffeeddccbbaa99887766554433221100ffeeddccbbaa"
        ))
        .with_memo(Bytes::from_static(b"staged-vs-live-parity"))
        .build_signed()?;

    let eth_tx = eip1559_call(&signer(1), 0, Address::with_last_byte(0x93), 444, 50_000)?;

    send_to_pool(&node, morph_tx).await?;
    send_to_pool(&node, eth_tx).await?;

    let data = assemble_and_import(
        &node,
        AssembleL2BlockParams {
            number: 1,
            transactions: vec![l1_msg],
            timestamp: None,
        },
    )
    .await?;
    assert_eq!(data.transactions.len(), 3);

    let live_block = traced_block(data.hash).await?;
    assert_eq!(live_block.transaction_traces.len(), 3);
    assert_eq!(
        live_block
            .header
            .as_ref()
            .expect("header")
            .morph_next_l1_msg_index,
        Some(1)
    );

    let recovered = node
        .inner
        .provider
        .recovered_block(data.hash.into(), Default::default())?
        .ok_or_else(|| eyre::eyre!("missing imported block"))?;

    let genesis_state = node.inner.provider.history_by_block_number(0)?;
    let db = StateProviderDatabase::new(genesis_state.into_evm_state_provider());
    let evm_config =
        MorphEvmConfig::new(node.inner.provider.chain_spec(), MorphEvmFactory::default());
    let mut batch_executor = evm_config.batch_executor(db);
    batch_executor.execute_and_trace_one(&recovered, None)?;
    let _ = batch_executor.into_state();

    let blocks = fire_blocks_with_hash(data.hash);
    assert_eq!(
        blocks.len(),
        2,
        "staged-sync replay must emit one additional block"
    );
    BlockInvariants::assert(&blocks[1])
        .map_err(|err| eyre::eyre!("staged-sync Firehose block invariants violated:\n{err}"))?;
    assert_eq!(
        blocks[1], live_block,
        "staged-sync trace must match live Engine API import identically"
    );
    Ok(())
}

async fn build_payload(node: &MorphTestNode) -> eyre::Result<MorphBuiltPayload> {
    let head = node
        .inner
        .provider
        .sealed_header_by_number_or_tag(alloy_rpc_types_eth::BlockNumberOrTag::Latest)?
        .ok_or_else(|| eyre::eyre!("missing head"))?;
    let attributes = MorphPayloadAttributes {
        inner: PayloadAttributes {
            timestamp: head.timestamp() + 1,
            prev_randao: B256::ZERO,
            suggested_fee_recipient: Address::ZERO,
            withdrawals: Some(vec![]),
            parent_beacon_block_root: Some(B256::ZERO),
            slot_number: None,
            target_gas_limit: None,
        },
        transactions: Some(vec![]),
        no_tx_pool: true,
        gas_limit: None,
        base_fee_per_gas: None,
    };
    let payload_id = node
        .inner
        .payload_builder_handle
        .send_new_payload(BuildNewPayload {
            attributes,
            parent_hash: head.hash(),
            resources: Default::default(),
        })
        .await?
        .map_err(|error| eyre::eyre!("payload build failed: {error}"))?;
    node.inner
        .payload_builder_handle
        .resolve_kind(payload_id, PayloadKind::WaitForPending)
        .await
        .ok_or_else(|| eyre::eyre!("no payload for {payload_id:?}"))?
        .map_err(|error| eyre::eyre!("payload build error: {error}"))
}
