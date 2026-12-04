//! Firehose output of a Morph node driven through the Engine API and staged sync.
//!
//! The tracer is process-wide, so every test in this binary writes to one in-memory buffer and
//! finds its own blocks by hash.

use alloy_consensus::{BlockHeader, proofs, transaction::TxHashRef};
use alloy_eips::eip2718::Decodable2718;
use alloy_primitives::{Address, B256, Bytes, Sealable, U256, address, b256, keccak256};
use alloy_rpc_types_engine::PayloadAttributes;
use alloy_signer_local::PrivateKeySigner;
use base64::Engine as _;
use firehose_tracer::pb::sf::ethereum::r#type::v2::{
    BigInt, Block as FireBlock, CallType, TransactionTrace, TransactionTraceStatus,
    balance_change::Reason, transaction_trace::Type as FireTxType,
};
use firehose_tracer_test::BlockInvariants;
use morph_evm::{MorphEvmConfig, MorphEvmFactory};
use morph_node::test_utils::{
    L1MessageBuilder, MorphTestNode, MorphTxBuilder, TEST_TOKEN_ADDRESS, TEST_TOKEN_ID,
    TestNodeBuilder, sign_authorization, wallet_at_index,
};
use morph_revm::{L2_TOKEN_REGISTRY_ADDRESS, compute_mapping_slot_for_address};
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
/// MorphTx (ETH-fee and ERC-20 token-fee), and standard EIP-1559 transactions.
#[tokio::test(flavor = "multi_thread")]
async fn staged_sync_batch_executor_matches_live_import() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    let node = start_node().await?;

    let l1_sender = address!("0x00000000000000000000000000000000000fee99");
    let l1_msg = L1MessageBuilder::new(0)
        .with_sender(l1_sender)
        .with_target(Address::with_last_byte(0x91))
        .build_encoded();

    let morph_eth_tx = MorphTxBuilder::new(TEST_CHAIN_ID, signer(0), 0)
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

    let morph_token_tx = MorphTxBuilder::new(TEST_CHAIN_ID, signer(0), 1)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_to(Address::with_last_byte(0x94))
        .with_gas_limit(80_000)
        .with_fees(20_000_000_000, 2_000_000_000)
        .build_signed()?;

    let eth_tx = eip1559_call(&signer(1), 0, Address::with_last_byte(0x93), 444, 50_000)?;

    send_to_pool(&node, morph_eth_tx).await?;
    send_to_pool(&node, morph_token_tx).await?;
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
    assert_eq!(data.transactions.len(), 4);

    let live_block = traced_block(data.hash).await?;
    assert_eq!(live_block.transaction_traces.len(), 4);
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

fn encode_erc20_transfer(to: Address, amount: U256) -> Bytes {
    let mut data = Vec::with_capacity(68);
    data.extend_from_slice(&[0xa9, 0x05, 0x9c, 0xbb]);
    data.extend_from_slice(&[0u8; 12]);
    data.extend_from_slice(to.as_slice());
    data.extend_from_slice(&amount.to_be_bytes::<32>());
    Bytes::from(data)
}

/// Call-Mode ERC-20 token-fee `MorphTx` wraps `[fee_deduction, main_call, fee_refund]` under a
/// non-reverted synthetic root call (`calls[0]`), filters out read-only `balanceOf` staticcalls,
/// preserves fee `Transfer` logs when the main call reverts, and patches `trace.to` on `CREATE`.
#[tokio::test(flavor = "multi_thread")]
async fn morph_tx_call_mode_token_fee_traces_wrapped_calls_revert_and_create() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    tracer_output();

    let delegate = address!("0x000000000000000000000000000000000000c0de");
    // Emits LOG0(0, 0), stores 0x2a at memory[0..32], and REVERT(0, 32).
    let revert_target = address!("0x000000000000000000000000000000000000beef");
    let (mut nodes, _wallet) = TestNodeBuilder::new()
        .with_account_code(delegate, "0x00")
        .with_account_code(revert_target, "0x5f5fa0602a5f5260205ffd")
        .build()
        .await?;
    let node = nodes.pop().expect("one node");

    let tx_signer = signer(0);
    let sender = tx_signer.address();
    let authority_signer = signer(2);
    let authority = authority_signer.address();
    let auth = sign_authorization(&authority_signer, TEST_CHAIN_ID, delegate, 0)?;

    // Tx 0: V2 token-fee call with EIP-7702 authorization (succeeds, unused gas refunded).
    let tx0 = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer.clone(), 0)
        .with_v2_token_fee(TEST_TOKEN_ID)
        .with_to(authority)
        .with_gas_limit(120_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .with_authorization_list(vec![auth])
        .build_signed()?;

    // Tx 1: V1 token-fee call whose main call emits a log and reverts with 32-byte payload.
    let tx1 = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer.clone(), 1)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_to(revert_target)
        .with_gas_limit(120_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .build_signed()?;

    // Tx 2: V1 token-fee CREATE deploying a 1-byte STOP contract (`0x00`).
    let init_code = Bytes::from_static(&[
        0x60, 0x01, 0x60, 0x0c, 0x60, 0x00, 0x39, 0x60, 0x01, 0x60, 0x00, 0xf3, 0x00,
    ]);
    let expected_created = sender.create(2);
    let tx2 = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer, 2)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_create(init_code)
        .with_gas_limit(150_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .build_signed()?;

    send_to_pool(&node, tx0).await?;
    send_to_pool(&node, tx1).await?;
    send_to_pool(&node, tx2).await?;

    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    assert_eq!(data.transactions.len(), 3);
    let block = traced_block(data.hash).await?;
    assert_eq!(block.transaction_traces.len(), 3);

    // --- Assert Tx 0 (succeeded V2 token-fee + EIP-7702) ---
    let trace0 = &block.transaction_traces[0];
    assert_eq!(trace0.status, TransactionTraceStatus::Succeeded as i32);
    for reason in [
        Reason::GasBuy,
        Reason::GasRefund,
        Reason::RewardTransactionFee,
    ] {
        assert!(
            balance_deltas(trace0, reason).is_empty(),
            "token-fee MorphTx must not emit native {reason:?} balance changes"
        );
    }
    assert_eq!(
        trace0.calls.len(),
        4,
        "read-only balanceOf staticcalls must be suppressed"
    );
    let root0 = &trace0.calls[0];
    assert_eq!((root0.index, root0.parent_index, root0.depth), (1, 0, 0));
    assert!(!root0.executed_code);
    assert!(!root0.status_failed && !root0.status_reverted && !root0.state_reverted);
    assert_eq!(root0.nonce_changes.len(), 2, "sender + EIP-7702 authority");
    assert_eq!(root0.code_changes.len(), 1, "EIP-7702 delegation code");

    let out0 = trace0
        .receipt
        .as_ref()
        .and_then(|r| r.morph_trx_output.as_ref())
        .expect("MorphTrxOutput present");
    assert!(!big(&out0.l1_fee).is_zero());
    assert_eq!(big(&out0.fee_rate), U256::from(10u64).pow(U256::from(18)));
    assert_eq!(
        big(&out0.token_scale),
        U256::from(10u64).pow(U256::from(18))
    );
    assert_eq!(
        (
            out0.fee_deduction_call_index,
            out0.main_call_index,
            out0.fee_refund_call_index
        ),
        (2, 3, 4)
    );
    assert_eq!(trace0.calls[1].address, TEST_TOKEN_ADDRESS.as_slice());
    assert_eq!(trace0.calls[1].caller, sender.as_slice());
    assert!(trace0.calls[1].executed_code);
    assert_eq!(trace0.calls[1].logs.len(), 1);
    assert_eq!(
        trace0.calls[2].address_delegates_to.as_deref(),
        Some(delegate.as_slice())
    );
    assert_eq!(trace0.calls[3].address, TEST_TOKEN_ADDRESS.as_slice());
    assert_eq!(trace0.calls[3].caller, FEE_VAULT.as_slice());
    assert!(trace0.calls[3].executed_code);
    assert_eq!(trace0.calls[3].logs.len(), 1);

    // --- Assert Tx 1 (reverted main call preserves deduction & refund Transfer logs) ---
    let trace1 = &block.transaction_traces[1];
    assert_eq!(trace1.status, TransactionTraceStatus::Reverted as i32);
    let mut expected_revert_word = [0u8; 32];
    expected_revert_word[31] = 0x2a;
    assert_eq!(trace1.return_data, expected_revert_word);
    assert_eq!(trace1.calls.len(), 4);
    assert!(
        !trace1.calls[0].status_failed
            && !trace1.calls[0].status_reverted
            && !trace1.calls[0].state_reverted
    );
    assert!(!trace1.calls[1].state_reverted, "fee deduction survives");
    assert!(
        trace1.calls[2].status_failed
            && trace1.calls[2].status_reverted
            && trace1.calls[2].state_reverted,
        "main call is reverted"
    );
    assert_eq!(
        trace1.calls[2].logs.len(),
        1,
        "reverted call keeps its reverted log with block_index cleared"
    );
    assert_eq!(trace1.calls[2].logs[0].block_index, 0);
    assert!(!trace1.calls[3].state_reverted, "fee refund survives");
    let receipt1 = trace1.receipt.as_ref().expect("receipt");
    assert_eq!(
        receipt1.logs.len(),
        2,
        "receipt carries deduction and refund Transfer logs only"
    );
    let out1 = receipt1.morph_trx_output.as_ref().expect("MorphTrxOutput");
    assert_eq!(
        (
            out1.fee_deduction_call_index,
            out1.main_call_index,
            out1.fee_refund_call_index
        ),
        (2, 3, 4)
    );

    // --- Assert Tx 2 (CREATE with token fee) ---
    let trace2 = &block.transaction_traces[2];
    assert_eq!(trace2.status, TransactionTraceStatus::Succeeded as i32);
    assert_eq!(trace2.to, expected_created.as_slice());
    assert_eq!(trace2.calls.len(), 4);
    assert_eq!(trace2.calls[2].call_type, CallType::Create as i32);
    assert_eq!(trace2.calls[2].address, expected_created.as_slice());
    let out2 = trace2
        .receipt
        .as_ref()
        .and_then(|r| r.morph_trx_output.as_ref())
        .expect("MorphTrxOutput");
    assert_eq!(
        (
            out2.fee_deduction_call_index,
            out2.main_call_index,
            out2.fee_refund_call_index
        ),
        (2, 3, 4)
    );
    Ok(())
}

/// When a Call-Mode post-execution fee refund reverts inside the token contract, the protocol
/// swallows the failure without reverting the transaction; the failed refund frame must not appear
/// in `TransactionTrace.calls` and `fee_refund_call_index` must remain `0`.
#[tokio::test(flavor = "multi_thread")]
async fn morph_tx_call_mode_failed_refund_is_discarded_from_calls() -> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    tracer_output();

    let token_addr_slot: B256 =
        "0x53bdca72fa8d2e145a1b3bd11cde5bd75428acd18eac3d6adf4e06e7e637706d".parse()?;
    let broken_token = Address::with_last_byte(0x99);
    // `balanceOf(address)` (`0x70a08231`) returns `U256::MAX` so pre-refund balance check passes,
    // while `transfer(address,uint256)` reverts inside `evm_call`.
    let broken_token_runtime = "0x5f3560e01c6370a08231146011575f5ffd5b5f195f5260205ff3";

    let (mut nodes, _wallet) = TestNodeBuilder::new()
        // Registry code: `CALLDATALOAD(0x20) CALLDATALOAD(0x00) SSTORE STOP`
        .with_account_code(L2_TOKEN_REGISTRY_ADDRESS, "0x6020355f355500")
        .with_account_code(broken_token, broken_token_runtime)
        .build()
        .await?;
    let node = nodes.pop().expect("one node");

    // Main call switches token 1's live `tokenAddress` in `L2TokenRegistry` to `broken_token`, so
    // deduction runs against `TEST_TOKEN_ADDRESS` (succeeds) and reimbursement runs against
    // `broken_token` (reverts during `transfer` and is swallowed).
    let mut broken_word = [0u8; 32];
    broken_word[12..].copy_from_slice(broken_token.as_slice());
    let mut calldata = Vec::with_capacity(64);
    calldata.extend_from_slice(token_addr_slot.as_slice());
    calldata.extend_from_slice(&broken_word);

    let raw = MorphTxBuilder::new(TEST_CHAIN_ID, signer(0), 0)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_to(L2_TOKEN_REGISTRY_ADDRESS)
        .with_data(calldata)
        .with_gas_limit(120_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .build_signed()?;

    send_to_pool(&node, raw).await?;
    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    let block = traced_block(data.hash).await?;
    let trace = &block.transaction_traces[0];

    assert_eq!(trace.status, TransactionTraceStatus::Succeeded as i32);
    assert_eq!(
        trace.calls.len(),
        3,
        "failed refund frame must be discarded: only [root, deduction, main_call] remain"
    );
    let receipt = trace.receipt.as_ref().expect("receipt");
    assert_eq!(receipt.logs.len(), 1, "only deduction Transfer log exists");
    let out = receipt.morph_trx_output.as_ref().expect("MorphTrxOutput");
    assert_eq!(
        (
            out.fee_deduction_call_index,
            out.main_call_index,
            out.fee_refund_call_index
        ),
        (2, 3, 0)
    );
    Ok(())
}

/// Slot-Mode ERC-20 token-fee `MorphTx` emits synthetic depth-1 fee calls (`executed_code ==
/// false`) carrying both balance slots' `storage_changes` and 64-byte mapping `keccak_preimages`,
/// chains cleanly across an in-transaction ERC-20 transfer, and survives main-call reverts.
#[tokio::test(flavor = "multi_thread")]
async fn morph_tx_slot_mode_token_fee_traces_synthetic_calls_preimages_and_revert()
-> eyre::Result<()> {
    reth_tracing::init_test_tracing();
    tracer_output();

    // Slot `base + 1` in `L2TokenRegistry` stores `balance_slot + 1`. `TEST_TOKEN_ADDRESS` keeps
    // its `balances` mapping at slot 1, so writing `2` activates Slot Mode on `TEST_TOKEN_ID`.
    let balance_slot_config_key: B256 =
        "0x53bdca72fa8d2e145a1b3bd11cde5bd75428acd18eac3d6adf4e06e7e637706e".parse()?;
    let revert_target = address!("0x000000000000000000000000000000000000cafe");
    let (mut nodes, _wallet) = TestNodeBuilder::new()
        .with_account_storage(
            L2_TOKEN_REGISTRY_ADDRESS,
            balance_slot_config_key,
            B256::from(U256::from(2).to_be_bytes::<32>()),
        )
        .with_account_code(revert_target, "0x5f5ffd")
        .build()
        .await?;
    let node = nodes.pop().expect("one node");

    let tx_signer = signer(0);
    let sender = tx_signer.address();
    let recipient = Address::with_last_byte(0x55);
    let balance_slot = U256::from(1);
    let sender_slot = B256::from(
        compute_mapping_slot_for_address(balance_slot, sender).to_be_bytes::<32>(),
    );
    let vault_slot = B256::from(
        compute_mapping_slot_for_address(balance_slot, FEE_VAULT).to_be_bytes::<32>(),
    );

    // Tx 0: Slot-Mode fee + main call also transfers 500 token units of `TEST_TOKEN_ADDRESS`.
    let tx0 = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer.clone(), 0)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_to(TEST_TOKEN_ADDRESS)
        .with_data(encode_erc20_transfer(recipient, U256::from(500)))
        .with_gas_limit(120_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .build_signed()?;

    // Tx 1: Slot-Mode fee whose main call reverts.
    let tx1 = MorphTxBuilder::new(TEST_CHAIN_ID, tx_signer, 1)
        .with_v1_token_fee(TEST_TOKEN_ID)
        .with_to(revert_target)
        .with_gas_limit(100_000)
        .with_fees(20_000_000_000, 1_000_000_000)
        .build_signed()?;

    send_to_pool(&node, tx0).await?;
    send_to_pool(&node, tx1).await?;

    let data = assemble_and_import(&node, AssembleL2BlockParams::empty(1)).await?;
    assert_eq!(data.transactions.len(), 2);
    let block = traced_block(data.hash).await?;
    assert_eq!(block.transaction_traces.len(), 2);

    let assert_slot_fee_call =
        |call: &firehose_tracer::pb::sf::ethereum::r#type::v2::Call,
         expected_caller: Address| {
            assert_eq!(call.parent_index, 1);
            assert_eq!(call.depth, 1);
            assert_eq!(call.caller, expected_caller.as_slice());
            assert_eq!(call.address, TEST_TOKEN_ADDRESS.as_slice());
            assert!(!call.executed_code, "Slot-Mode fee call is synthetic");
            assert!(!call.state_reverted);
            assert!(call.logs.is_empty(), "Slot-Mode fee call emits no logs");
            assert_eq!(call.storage_changes.len(), 2);
            assert_eq!(call.keccak_preimages.len(), 2);
            for slot in [sender_slot, vault_slot] {
                let slot_hex = alloy_primitives::hex::encode(slot);
                let preimage_hex = call
                    .keccak_preimages
                    .get(&slot_hex)
                    .expect("keccak preimage recorded for balance slot");
                let preimage = alloy_primitives::hex::decode(preimage_hex).expect("valid hex");
                assert_eq!(preimage.len(), 64, "mapping slot preimage is 64 bytes");
                assert_eq!(keccak256(&preimage), slot, "preimage hashes back to slot");
            }
        };

    // --- Assert Tx 0 (Slot-Mode deduction -> main ERC-20 transfer -> Slot-Mode refund) ---
    let trace0 = &block.transaction_traces[0];
    assert_eq!(trace0.status, TransactionTraceStatus::Succeeded as i32);
    assert_eq!(trace0.calls.len(), 4);
    assert_eq!(trace0.calls[0].nonce_changes.len(), 1);
    assert!(
        trace0.calls[0].storage_changes.is_empty(),
        "pre-exec slot deduction storage writes must live on calls[1], not calls[0]"
    );
    assert_slot_fee_call(&trace0.calls[1], sender);
    assert!(trace0.calls[2].executed_code);
    assert_eq!(trace0.calls[2].logs.len(), 1);
    assert_slot_fee_call(&trace0.calls[3], FEE_VAULT);

    // Verify sender balance-slot transition chain across deduction -> main call -> refund.
    let sender_change = |call: &firehose_tracer::pb::sf::ethereum::r#type::v2::Call| {
        let change = call
            .storage_changes
            .iter()
            .find(|c| c.key == sender_slot.as_slice())
            .expect("sender balance slot change");
        (change.old_value.clone(), change.new_value.clone())
    };
    let (_, deduct_new) = sender_change(&trace0.calls[1]);
    let (main_old, main_new) = sender_change(&trace0.calls[2]);
    let (refund_old, _) = sender_change(&trace0.calls[3]);
    assert_eq!(deduct_new, main_old);
    assert_eq!(main_new, refund_old);

    // --- Assert Tx 1 (Slot-Mode deduction & refund survive main-call revert) ---
    let trace1 = &block.transaction_traces[1];
    assert_eq!(trace1.status, TransactionTraceStatus::Reverted as i32);
    assert_eq!(trace1.calls.len(), 4);
    assert!(!trace1.calls[0].state_reverted);
    assert_slot_fee_call(&trace1.calls[1], sender);
    assert!(trace1.calls[2].status_reverted && trace1.calls[2].state_reverted);
    assert_slot_fee_call(&trace1.calls[3], FEE_VAULT);
    let receipt1 = trace1.receipt.as_ref().expect("receipt");
    assert!(receipt1.logs.is_empty());
    let out1 = receipt1.morph_trx_output.as_ref().expect("MorphTrxOutput");
    assert_eq!(
        (
            out1.fee_deduction_call_index,
            out1.main_call_index,
            out1.fee_refund_call_index
        ),
        (2, 3, 4)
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
