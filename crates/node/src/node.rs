//! Morph Node implementation.
//!
//! This module provides the core `MorphNode` type for assembling a Morph L2 node
//! using reth's node builder framework.
//!
//! # Components
//!
//! The node is assembled from the following builders:
//! - [`MorphPoolBuilder`]: Transaction pool with L1 fee validation
//! - [`MorphNetworkBuilder`]: P2P network that accepts transaction gossip from start-up
//! - [`MorphExecutorBuilder`]: EVM executor with Morph-specific logic
//! - [`MorphConsensusBuilder`]: Consensus validation for L2 blocks
//! - [`MorphPayloadBuilderBuilder`]: Block building with L1 message handling
//!

use super::{
    add_ons::MorphAddOns,
    args::MorphArgs,
    components::{
        MorphConsensusBuilder, MorphExecutorBuilder, MorphNetworkBuilder,
        MorphPayloadBuilderBuilder, MorphPoolBuilder,
    },
};
use alloy_consensus::BlockHeader;
use alloy_hardforks::EthereumHardforks;
use alloy_primitives::{Address, B256};
use alloy_rpc_types_engine::PayloadAttributes;
use morph_chainspec::{MorphChainSpec, MorphHardforks};
use morph_payload_builder::MorphBuilderConfig;
use morph_payload_types::{MorphPayloadAttributes, MorphPayloadTypes};
use morph_primitives::{Block, MorphHeader, MorphPrimitives, MorphReceipt, MorphTxEnvelope};
use reth_node_api::{FullNodeComponents, FullNodeTypes, NodeTypes, PayloadTypes};
use reth_node_builder::{
    DebugNode, Node, NodeAdapter,
    components::{BasicPayloadServiceBuilder, ComponentsBuilder},
};
use reth_payload_primitives::PayloadAttributesBuilder;
use reth_primitives_traits::SealedHeader;
use reth_provider::{
    BlockWriter, CanonChainTracker, DBProvider, DatabaseProviderFactory, EthStorage,
    providers::ProviderFactoryBuilder,
};
use std::sync::Arc;

/// Type configuration for a Morph L2 node.
///
/// `MorphNode` implements reth's [`NodeTypes`] trait, defining the core types
/// used throughout the node:
/// - Primitives: [`MorphPrimitives`] (block, header, transaction, receipt types)
/// - ChainSpec: [`MorphChainSpec`] (hardfork configuration)
/// - Payload: [`MorphPayloadTypes`] (payload building types)
#[derive(Debug, Default, Clone)]
#[non_exhaustive]
pub struct MorphNode {
    /// Morph-specific CLI arguments.
    pub args: MorphArgs,
}

impl MorphNode {
    /// Creates a new [`MorphNode`] with the given CLI arguments.
    pub const fn new(args: MorphArgs) -> Self {
        Self { args }
    }

    /// Instantiates a [`ProviderFactoryBuilder`] for a Morph node.
    pub fn provider_factory_builder() -> ProviderFactoryBuilder<Self> {
        ProviderFactoryBuilder::default()
    }

    /// Returns a [`ComponentsBuilder`] configured for a Morph node.
    pub fn components<N>(
        payload_builder_config: MorphBuilderConfig,
    ) -> ComponentsBuilder<
        N,
        MorphPoolBuilder,
        BasicPayloadServiceBuilder<MorphPayloadBuilderBuilder>,
        MorphNetworkBuilder,
        MorphExecutorBuilder,
        MorphConsensusBuilder,
    >
    where
        N: FullNodeTypes<Types = Self>,
    {
        ComponentsBuilder::default()
            .node_types::<N>()
            .pool(MorphPoolBuilder::default())
            .executor(MorphExecutorBuilder::default())
            .payload(BasicPayloadServiceBuilder::new(
                MorphPayloadBuilderBuilder::new(payload_builder_config),
            ))
            .network(MorphNetworkBuilder::default())
            .consensus(MorphConsensusBuilder::default())
    }
}

impl NodeTypes for MorphNode {
    type Primitives = MorphPrimitives;
    type ChainSpec = MorphChainSpec;
    type Storage = EthStorage<MorphTxEnvelope, MorphHeader>;
    type Payload = MorphPayloadTypes;
}

impl<N> Node<N> for MorphNode
where
    N: FullNodeTypes<Types = Self>,
    N::Provider: CanonChainTracker<Header = MorphHeader> + DatabaseProviderFactory,
    <N::Provider as DatabaseProviderFactory>::ProviderRW:
        BlockWriter<Block = Block, Receipt = MorphReceipt> + DBProvider,
{
    type ComponentsBuilder = ComponentsBuilder<
        N,
        MorphPoolBuilder,
        BasicPayloadServiceBuilder<MorphPayloadBuilderBuilder>,
        MorphNetworkBuilder,
        MorphExecutorBuilder,
        MorphConsensusBuilder,
    >;

    type AddOns = MorphAddOns<NodeAdapter<N>>;

    fn components_builder(&self) -> Self::ComponentsBuilder {
        let mut config = MorphBuilderConfig::default()
            // A block inserted straight from the payload builder skips execution on import, so it
            // would never be traced.
            .with_include_executed_block(!crate::firehose::is_enabled());
        if let Some(max_tx_payload_bytes) = self.args.max_tx_payload_bytes {
            config = config.with_max_da_block_size(max_tx_payload_bytes);
        }
        Self::components(config)
    }

    fn add_ons(&self) -> Self::AddOns {
        MorphAddOns::new()
    }
}

// =============================================================================
// DebugNode Implementation
// =============================================================================

impl<N> DebugNode<N> for MorphNode
where
    N: FullNodeComponents<Types = Self>,
    N::Provider: CanonChainTracker<Header = MorphHeader> + DatabaseProviderFactory,
    <N::Provider as DatabaseProviderFactory>::ProviderRW:
        BlockWriter<Block = Block, Receipt = MorphReceipt> + DBProvider,
{
    type RpcBlock = alloy_rpc_types_eth::Block<MorphTxEnvelope>;

    fn rpc_to_primitive_block(rpc_block: Self::RpcBlock) -> reth_node_api::BlockTy<Self> {
        // Convert RPC block to consensus block, mapping header to MorphHeader
        let block = rpc_block.into_consensus();
        alloy_consensus::Block {
            header: block.header.into(),
            body: alloy_consensus::BlockBody {
                transactions: block.body.transactions,
                ommers: block.body.ommers.into_iter().map(Into::into).collect(),
                withdrawals: block.body.withdrawals,
            },
        }
    }

    fn local_payload_attributes_builder(
        chain_spec: &Self::ChainSpec,
    ) -> impl PayloadAttributesBuilder<
        <<Self as NodeTypes>::Payload as PayloadTypes>::PayloadAttributes,
        MorphHeader,
    > {
        MorphPayloadAttributesBuilder::new(Arc::new(chain_spec.clone()))
    }
}

// =============================================================================
// Payload Attributes Builder
// =============================================================================

/// Builder for Morph payload attributes used in debug/local mining mode.
///
/// This creates payload attributes for local block building, primarily used
/// for testing and development purposes.
#[derive(Debug, Clone)]
pub struct MorphPayloadAttributesBuilder {
    chain_spec: Arc<MorphChainSpec>,
}

impl MorphPayloadAttributesBuilder {
    /// Creates a new builder with the given chain specification.
    pub const fn new(chain_spec: Arc<MorphChainSpec>) -> Self {
        Self { chain_spec }
    }
}

impl PayloadAttributesBuilder<MorphPayloadAttributes, MorphHeader>
    for MorphPayloadAttributesBuilder
{
    fn build(&self, parent: &SealedHeader<MorphHeader>) -> MorphPayloadAttributes {
        // Import rejects a block whose timestamp is ahead of the local clock. From Emerald a block
        // may share its parent's timestamp, so several blocks mined within one second never have
        // to run ahead of the clock.
        let now = unix_timestamp_now();
        let same_second = std::cmp::max(parent.timestamp(), now);
        let timestamp = if self.chain_spec.is_emerald_active_at_timestamp(same_second) {
            same_second
        } else {
            std::cmp::max(parent.timestamp().saturating_add(1), now)
        };

        MorphPayloadAttributes {
            inner: PayloadAttributes {
                timestamp,
                prev_randao: B256::random(),
                // The block header always carries a zero beneficiary, and without a fee vault
                // import execution credits fees to that header beneficiary. Any other recipient
                // would make the built block's state root disagree with its own import.
                suggested_fee_recipient: Address::ZERO,
                withdrawals: self
                    .chain_spec
                    .is_shanghai_active_at_timestamp(timestamp)
                    .then(Default::default),
                parent_beacon_block_root: self
                    .chain_spec
                    .is_cancun_active_at_timestamp(timestamp)
                    .then(B256::random),
                // Morph L2 has no PoS slot semantics; field added in alloy 2.0.
                slot_number: None,
                target_gas_limit: None,
            },
            // No L1 transactions in local mining mode
            transactions: None,
            // Local mining exists to produce blocks from the pool.
            no_tx_pool: false,
            gas_limit: None,
            base_fee_per_gas: None,
        }
    }
}

/// Returns the current unix timestamp in seconds.
fn unix_timestamp_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use morph_chainspec::MORPH_HOODI;
    use reth_payload_primitives::PayloadAttributesBuilder;

    #[test]
    fn payload_attributes_builder_produces_valid_attributes() {
        let chain_spec = MORPH_HOODI.clone();
        let builder = MorphPayloadAttributesBuilder::new(chain_spec);

        // Create a parent header at a known timestamp
        let parent_header = MorphHeader {
            inner: alloy_consensus::Header {
                timestamp: 1_000_000,
                ..Default::default()
            },
            ..Default::default()
        };
        let parent = reth_primitives_traits::SealedHeader::seal_slow(parent_header);

        let attrs = builder.build(&parent);

        // Timestamp should be at least parent + 1
        assert!(attrs.inner.timestamp > 1_000_000);
        // No L1 transactions in local mining mode
        assert!(attrs.transactions.is_none());
        assert!(attrs.gas_limit.is_none());
        assert!(attrs.base_fee_per_gas.is_none());
    }

    #[test]
    fn payload_attributes_builder_timestamp_uses_wall_clock_when_ahead() {
        let chain_spec = MORPH_HOODI.clone();
        let builder = MorphPayloadAttributesBuilder::new(chain_spec);

        // Use a parent header with timestamp = 0 (very old)
        let parent_header = MorphHeader {
            inner: alloy_consensus::Header {
                timestamp: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let parent = reth_primitives_traits::SealedHeader::seal_slow(parent_header);

        let attrs = builder.build(&parent);

        // When parent is very old, timestamp should be approximately wall clock time
        let now = unix_timestamp_now();
        assert!(attrs.inner.timestamp >= now.saturating_sub(2));
        assert!(attrs.inner.timestamp <= now.saturating_add(2));
    }

    #[test]
    fn node_types_check() {
        // Verify that MorphNode implements NodeTypes with the correct associated types
        fn assert_node_types<
            N: reth_node_api::NodeTypes<
                    Primitives = morph_primitives::MorphPrimitives,
                    ChainSpec = morph_chainspec::MorphChainSpec,
                    Payload = morph_payload_types::MorphPayloadTypes,
                >,
        >() {
        }
        assert_node_types::<MorphNode>();
    }
}
