//! Morph-Reth CLI
//!
//! This is the main entry point for the Morph L2 execution layer client.
//! It extends reth with Morph-specific functionality.

mod proofs;

#[global_allocator]
static ALLOC: reth_cli_util::allocator::Allocator = reth_cli_util::allocator::new_allocator();

// Required for `override_allocator_on_supported_platforms` — ensures the linker
// pulls in tikv_jemalloc_sys symbols so jemalloc takes over malloc/free.
#[cfg(all(feature = "jemalloc", unix))]
use reth_cli_util::allocator::tikv_jemalloc_sys as _;

#[cfg(all(feature = "jemalloc-prof", unix))]
#[unsafe(export_name = "malloc_conf")]
static MALLOC_CONF: &[u8] = b"prof:true,prof_active:true,lg_prof_sample:19\0";

use alloy_primitives::U256;
use clap::Parser;
use morph_chainspec::{
    MORPH_BASE_FEE, MORPH_DEFAULT_PRIORITY_FEE, MorphChainSpec, MorphChainSpecParser,
};
use morph_consensus::MorphConsensus;
use morph_evm::{MorphEvmConfig, evm::MorphEvmFactory};
use morph_node::{MorphAddOns, MorphArgs, MorphNode};
use morph_proofs::{MdbxProofsStorage, MorphProofsStorage, MorphProofsStore, ProofDbIdentity};
use morph_proofs_exex::MorphProofsExEx;
use proofs::MorphSubcommand;
use reth_chainspec::EthChainSpec;
use reth_cli_util::sigsegv_handler;
use reth_ethereum_cli::{Cli, Commands};
use reth_node_builder::Node;
use reth_node_core::args::{DefaultTxPoolValues, TxPoolArgs};
use reth_rpc_server_types::{RethRpcModule, RpcModuleSelection, RpcModuleValidator};
use std::{str::FromStr, sync::Arc};
use tracing::info;

/// Morph RPC module validator: accepts all standard Reth RPC modules plus the
/// Morph-specific `morph` namespace while rejecting any other unknown module name.
#[derive(Debug, Clone, Copy, Default)]
struct MorphRpcModuleValidator;

impl RpcModuleValidator for MorphRpcModuleValidator {
    fn parse_selection(s: &str) -> Result<RpcModuleSelection, String> {
        let selection = RpcModuleSelection::from_str(s)
            .map_err(|e| format!("Failed to parse RPC modules: {e}"))?;

        if let RpcModuleSelection::Selection(modules) = &selection {
            for module in modules {
                if let RethRpcModule::Other(name) = module
                    && name != "morph"
                {
                    return Err(format!("Unknown RPC module: '{name}'"));
                }
            }
        }

        Ok(selection)
    }
}

fn morph_default_suggested_fee() -> U256 {
    U256::from_limbs([MORPH_DEFAULT_PRIORITY_FEE, 0, 0, 0])
}

/// Set Morph's default txpool minimum protocol base fee before CLI parsing.
///
/// Morph fixes L2 `baseFee` at `MORPH_BASE_FEE` (0.001 Gwei = 1_000_000 wei),
/// so transactions with `maxFeePerGas < MORPH_BASE_FEE` can never be included
/// in a block. Raising the default from Ethereum L1's 7 wei prevents them from
/// parking indefinitely in `basefee_pool` and inflating `eth_getTransactionCount("pending")`,
/// while still allowing operators to override via `--txpool.minimal-protocol-fee`.
fn init_morph_txpool_defaults() {
    let _ = DefaultTxPoolValues::default()
        .with_minimal_protocol_basefee(MORPH_BASE_FEE)
        .try_init();
    debug_assert_eq!(
        TxPoolArgs::default().minimal_protocol_basefee,
        MORPH_BASE_FEE,
        "txpool defaults must be initialized before CLI parsing"
    );
}

fn apply_morph_cli_defaults(
    cli: &mut Cli<MorphChainSpecParser, MorphArgs, MorphRpcModuleValidator, MorphSubcommand>,
) {
    if let Commands::Node(command) = &mut cli.command {
        command
            .rpc
            .gas_price_oracle
            .default_suggested_fee
            .get_or_insert_with(morph_default_suggested_fee);
    }
}

fn main() {
    // Override reth's default version info with morph-reth's own version,
    // commit SHA, and build timestamp. Must be called before CLI parsing.
    morph_node::version::init_version_metadata();

    // Override reth's default minimal protocol base fee (7 wei on Ethereum L1)
    // with Morph's fixed base fee (0.001 Gwei). Must be called before CLI parsing.
    init_morph_txpool_defaults();

    // Install signal handler for segmentation faults
    sigsegv_handler::install();

    // Enable backtraces by default.
    // SAFETY: Called at process startup before any other threads are spawned,
    // so there are no concurrent readers of the environment.
    if std::env::var_os("RUST_BACKTRACE").is_none() {
        unsafe { std::env::set_var("RUST_BACKTRACE", "1") };
    }

    // Component builder: creates EVM config and consensus
    let components = |spec: Arc<MorphChainSpec>| {
        (
            MorphEvmConfig::new(spec.clone(), MorphEvmFactory::default()),
            MorphConsensus::new(spec),
        )
    };

    let mut cli =
        Cli::<MorphChainSpecParser, MorphArgs, MorphRpcModuleValidator, MorphSubcommand>::parse();
    apply_morph_cli_defaults(&mut cli);

    // Install the process-wide Firehose tracer by default before the node builds its components so
    // the payload builder disables pre-inserting already-executed blocks.
    if let Commands::Node(command) = &cli.command
        && !command.ext.no_firehose
    {
        morph_node::firehose::init_tracer();
    }

    // Run the node
    if let Err(err) =
        cli.run_with_components::<MorphNode>(components, async move |builder, morph_args| {
            info!(target: "morph::cli", "Starting Morph-Reth node");

            let chain_spec = builder.config().chain.clone();
            let datadir = builder.config().datadir();
            let chain_id = chain_spec.chain().id();
            let genesis_hash = chain_spec.genesis_hash();

            let proof_history = if morph_args.proofs_history {
                let path = morph_args
                    .proofs_history_storage_path
                    .clone()
                    .unwrap_or_else(|| datadir.data_dir().join("historical-proofs"));
                if !path.is_dir() {
                    return Err(eyre::eyre!(
                        "proof history directory {} does not exist; run `morph-reth proofs init` first, or check --proofs-history.storage-path",
                        path.display()
                    ));
                }
                info!(
                    target: "morph::proofs",
                    path = %path.display(),
                    chain_id,
                    "opening Morph historical proof database"
                );
                let storage: MorphProofsStorage<Arc<MdbxProofsStorage>> = Arc::new(
                    MdbxProofsStorage::open(
                        &path,
                        ProofDbIdentity::new(chain_id, genesis_hash),
                    )
                    .map_err(|error| {
                        eyre::eyre!(
                            "failed to open historical proof database at {}: {error}",
                            path.display()
                        )
                    })?,
                );
                if storage.get_earliest_block_number()?.is_none()
                    || storage.get_latest_block_number()?.is_none()
                {
                    return Err(eyre::eyre!(
                        "proof history is enabled but {} is not initialized; run `morph-reth proofs init` first",
                        path.display()
                    ));
                }
                Some((
                    storage,
                    morph_args.proofs_history_window,
                    morph_args.proofs_history_verification_interval,
                    morph_args.proofs_history_max_multi_proof_targets,
                ))
            } else {
                None
            };
            let firehose = !morph_args.no_firehose;
            let node = MorphNode::new(morph_args);

            let mut add_ons = MorphAddOns::new();
            if let Some((storage, _, _, max_multi_proof_targets)) = &proof_history {
                add_ons = add_ons.with_proof_history(storage.clone(), *max_multi_proof_targets);
            }

            let mut node_builder = builder
                .with_types::<MorphNode>()
                .with_components(node.components_builder())
                .with_add_ons(add_ons);

            if let Some((storage, window, verification_interval, _)) = proof_history {
                node_builder = node_builder.install_exex(
                    "morph-proof-history",
                    async move |ctx| {
                        let exex = MorphProofsExEx::builder(ctx, storage)
                            .with_proofs_history_window(window)
                            .with_verification_interval(verification_interval)
                            .build();
                        Ok(async move { exex.run().await })
                    },
                );
            }

            if firehose {
                node_builder = node_builder.on_component_initialized(|node| {
                    morph_node::firehose::init_blockchain(&node.provider)
                });
            }

            let handle = node_builder.launch_with_debug_capabilities().await?;

            info!(target: "morph::cli", "Node started successfully");

            // Wait for node exit
            handle.node_exit_future.await
        })
    {
        eprintln!("Error: {err:?}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type MorphCli = Cli<MorphChainSpecParser, MorphArgs, MorphRpcModuleValidator, MorphSubcommand>;

    fn parse_cli(args: impl IntoIterator<Item = &'static str>) -> MorphCli {
        init_morph_txpool_defaults();
        MorphCli::try_parse_from(args).expect("CLI arguments must parse")
    }

    #[test]
    fn parses_top_level_proofs_command() {
        let cli = parse_cli(["morph-reth", "proofs", "init", "--chain", "hoodi"]);
        assert!(matches!(
            cli.command,
            Commands::Ext(MorphSubcommand::Proofs(_))
        ));
    }

    #[test]
    fn disabled_mode_keeps_reth_historical_overlay_off() {
        let cli = parse_cli(["morph-reth", "node", "--chain", "hoodi"]);
        let Commands::Node(command) = cli.command else {
            panic!("expected node command")
        };
        assert!(!command.ext.proofs_history);
        assert_eq!(command.rpc.rpc_eth_proof_window, 0);
    }

    #[test]
    fn default_minimal_protocol_fee_matches_morph_base_fee() {
        let cli = parse_cli(["morph-reth", "node", "--chain", "hoodi"]);
        let Commands::Node(command) = cli.command else {
            panic!("expected node command")
        };
        assert_eq!(command.txpool.minimal_protocol_basefee, MORPH_BASE_FEE);
    }

    #[test]
    fn minimal_protocol_fee_cli_flag_overrides_default() {
        for expected in [0u64, 7, 2_000_000] {
            let value = expected.to_string();
            init_morph_txpool_defaults();
            let cli = MorphCli::try_parse_from([
                "morph-reth",
                "node",
                "--chain",
                "hoodi",
                "--txpool.minimal-protocol-fee",
                value.as_str(),
            ])
            .expect("node command with --txpool.minimal-protocol-fee must parse");
            let Commands::Node(command) = cli.command else {
                panic!("expected node command")
            };
            assert_eq!(command.txpool.minimal_protocol_basefee, expected);
        }
    }

    #[test]
    fn cli_rpc_module_validator_accepts_morph_on_http_ws_and_all() {
        let cli = parse_cli([
            "morph-reth",
            "node",
            "--chain",
            "hoodi",
            "--http",
            "--http.api",
            "eth,morph",
            "--ws",
            "--ws.api",
            "eth,morph",
        ]);
        let Commands::Node(command) = cli.command else {
            panic!("expected node command")
        };

        let http_api = command.rpc.http_api.as_ref().expect("http.api set");
        let ws_api = command.rpc.ws_api.as_ref().expect("ws.api set");
        assert!(http_api.contains(&RethRpcModule::Other("morph".into())));
        assert!(ws_api.contains(&RethRpcModule::Other("morph".into())));
        assert!(MorphRpcModuleValidator::validate_selection(http_api, "http.api").is_ok());
        assert!(MorphRpcModuleValidator::validate_selection(ws_api, "ws.api").is_ok());

        let all_cli = parse_cli([
            "morph-reth",
            "node",
            "--chain",
            "hoodi",
            "--http",
            "--http.api",
            "all",
        ]);
        let Commands::Node(all_cmd) = all_cli.command else {
            panic!("expected node command")
        };
        let all_api = all_cmd.rpc.http_api.as_ref().expect("http.api set");
        assert!(all_api.contains(&RethRpcModule::Other("morph".into())));
        assert!(MorphRpcModuleValidator::validate_selection(all_api, "http.api").is_ok());
    }

    #[test]
    fn cli_rpc_module_validator_rejects_unknown_module_names() {
        let cli = parse_cli([
            "morph-reth",
            "node",
            "--chain",
            "hoodi",
            "--http",
            "--http.api",
            "eth,unknown",
        ]);
        let Commands::Node(command) = cli.command else {
            panic!("expected node command")
        };

        let http_api = command.rpc.http_api.as_ref().expect("http.api set");
        let err = MorphRpcModuleValidator::validate_selection(http_api, "http.api")
            .expect_err("unknown RPC module must be rejected by MorphRpcModuleValidator");
        assert!(
            err.contains("Unknown RPC module: 'unknown'"),
            "unexpected validation error: {err}"
        );
    }
}
