//! StreamingFast Firehose output for the Morph node.
//!
//! When enabled, the node writes one `FIRE BLOCK` line to stdout for every block it executes and
//! validates, for a `fireeth reader-node` to consume. Blocks are traced while they execute: the
//! engine tree traces blocks imported through the Engine API and staged sync traces the blocks it
//! executes (see `morph_evm::firehose`).
//!
//! Following `streamingfast/reth-bsc#10`, initialization runs in the node builder's
//! `on_component_initialized` hook rather than an ExEx, avoiding ExEx WAL accumulation while
//! guaranteeing `FIRE INIT` and the genesis block precede any executed block.

use morph_chainspec::{MorphChainSpec, MorphHardfork, MorphHardforks};
use morph_primitives::Block;
use reth_chainspec::{EthChainSpec, EthereumHardfork, EthereumHardforks, ForkCondition};
use reth_provider::{BlockReader, ChainSpecProvider};

/// Client name announced in the `FIRE INIT` line.
const CLIENT_NAME: &str = "morph-reth";

/// Installs the process-wide tracer writing to stdout.
///
/// Must be called once before the node components are built so the payload builder disables
/// pre-inserting already-executed blocks.
pub fn init_tracer() {
    reth_firehose::init_tracer(firehose_tracer::config::Config {
        chain_client: firehose_tracer::config::ChainClient::Reth,
        ..Default::default()
    });
}

/// Builds the Firehose [`firehose_tracer::config::ChainConfig`] for a [`MorphChainSpec`].
///
/// Morph mainnet and Hoodi genesis files activate Shanghai/Cancun at Bernoulli (block 0) without
/// setting `shanghaiTime`/`cancunTime`, and activate Prague (EIP-7702) at Viridian
/// (`viridianTime`) rather than `pragueTime`. Reading the resolved hardfork schedule from
/// `chain_spec` ensures `firehose-tracer` enables Prague delegation tracking (`address_delegates_to`)
/// on mainnet and Hoodi as well as custom genesis files.
pub fn chain_config_from_spec(chain_spec: &MorphChainSpec) -> firehose_tracer::config::ChainConfig {
    let mut config = firehose_tracer::config::ChainConfig::from_genesis(chain_spec.genesis());
    let bernoulli_at_genesis = matches!(
        chain_spec.morph_fork_activation(MorphHardfork::Bernoulli),
        ForkCondition::Block(0) | ForkCondition::Timestamp(0)
    );
    if config.shanghai_time.is_none() && bernoulli_at_genesis {
        config.shanghai_time = Some(0);
    }
    if config.cancun_time.is_none() && bernoulli_at_genesis {
        config.cancun_time = Some(0);
    }
    if config.prague_time.is_none()
        && let ForkCondition::Timestamp(ts) =
            chain_spec.ethereum_fork_activation(EthereumHardfork::Prague)
    {
        config.prague_time = Some(ts);
    }
    config
}

/// Announces `FIRE INIT` and, on an empty chain, emits the genesis block with Morph's header
/// `next_l1_msg_index`.
///
/// Call once from the node builder's `on_component_initialized` hook so it runs before the
/// consensus engine can execute any block.
pub fn init_blockchain<P>(provider: &P) -> eyre::Result<()>
where
    P: BlockReader<Block = Block> + ChainSpecProvider<ChainSpec = MorphChainSpec>,
{
    let chain_spec = provider.chain_spec();
    let genesis = chain_spec.genesis();
    reth_firehose::tracer().on_blockchain_init(
        CLIENT_NAME,
        env!("CARGO_PKG_VERSION"),
        chain_config_from_spec(chain_spec.as_ref()),
    );
    reth_firehose::emit_genesis_block_on_empty_chain_with_adjust(
        provider,
        genesis,
        |block, block_data| {
            block_data.morph_next_l1_msg_index = Some(block.header().next_l1_msg_index);
        },
    )
}

/// Returns `true` once [`init_tracer`] (or a test tracer) has installed the process-wide tracer.
pub fn is_enabled() -> bool {
    reth_firehose::is_tracer_initialized()
}

#[cfg(test)]
mod tests {
    use super::*;
    use morph_chainspec::{MORPH_HOODI, MORPH_MAINNET};

    #[test]
    fn chain_config_maps_morph_forks_for_mainnet_and_hoodi() {
        let mainnet = chain_config_from_spec(MORPH_MAINNET.as_ref());
        assert_eq!(mainnet.chain_id, 2818);
        assert_eq!(mainnet.shanghai_time, Some(0));
        assert_eq!(mainnet.cancun_time, Some(0));
        assert_eq!(mainnet.prague_time, Some(1_762_149_600));

        let hoodi = chain_config_from_spec(MORPH_HOODI.as_ref());
        assert_eq!(hoodi.chain_id, 2910);
        assert_eq!(hoodi.shanghai_time, Some(0));
        assert_eq!(hoodi.cancun_time, Some(0));
        assert_eq!(hoodi.prague_time, Some(1_761_544_800));
    }
}
