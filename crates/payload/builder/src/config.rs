//! Configuration for the Morph payload builder.

use alloy_eips::eip1559::calculate_block_gas_limit;
use core::time::Duration;
use morph_chainspec::MINIMUM_GAS_LIMIT;
use reth_chainspec::MIN_TRANSACTION_GAS;
use reth_primitives_traits::FastInstant as Instant;

/// Minimal data bytes size per transaction.
/// This is a conservative estimate for the minimum encoded transaction size.
pub(crate) const MIN_TRANSACTION_DATA_SIZE: u64 = 115;

/// Settings for the Morph payload builder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphBuilderConfig {
    /// Optional gas limit for payload building.
    ///
    /// This is a soft limit that can be lower than the block gas limit.
    /// When set, the builder will stop adding transactions once this limit is approached.
    /// This allows operators to:
    /// - Reserve gas for specific transactions
    /// - Reduce payload building time
    /// - Control block utilization
    ///
    /// If `None`, the block gas limit from the EVM environment is used.
    pub gas_limit: Option<u64>,

    /// Time limit for payload building.
    ///
    /// The builder will stop adding pool transactions and return the current payload
    /// once this duration has elapsed since the start of building.
    /// This ensures timely block production even with large mempools.
    pub time_limit: Duration,

    /// Maximum total data availability size for a block.
    ///
    /// L2 transactions are published to L1 in EIP-4844 blobs. This limit is the
    /// uncompressed L2 tx payload (L1 messages excluded) that must fit in one
    /// 6-blob batch so the submitter never has to split a single L2 block.
    /// If `None`, no DA limit is enforced.
    ///
    /// This corresponds to the `--morph.max-tx-payload-bytes` CLI flag.
    pub max_da_block_size: Option<u64>,

    /// Sequencer target for the block header `gasLimit` (GasCeil).
    ///
    /// When set, and payload attributes do not override `gas_limit`, each assembled
    /// block ramps toward this value by at most ~1/1024 of the parent (Ethereum
    /// `CalcGasLimit`). When `None`, the header copies the parent `gasLimit`.
    ///
    /// Seeded from `--builder.gaslimit` / `--miner.gaslimit`.
    pub desired_gas_limit: Option<u64>,

    /// Whether a built payload carries its executed block.
    ///
    /// When it does, the node inserts the block into the engine tree as soon as it is built, so
    /// the later import of that block skips execution. Disable it when every imported block must
    /// be executed on import, as Firehose tracing requires.
    pub include_executed_block: bool,
}

impl Default for MorphBuilderConfig {
    fn default() -> Self {
        Self {
            gas_limit: None,
            // Default to 1 second - leaves time for consensus
            time_limit: Duration::from_secs(1),
            // No DA limit by default; the node wires the CLI default.
            max_da_block_size: None,
            // No header gas target: copy parent gasLimit
            desired_gas_limit: None,
            include_executed_block: true,
        }
    }
}

impl MorphBuilderConfig {
    /// Sets the gas limit.
    pub const fn with_gas_limit(mut self, gas_limit: u64) -> Self {
        self.gas_limit = Some(gas_limit);
        self
    }

    /// Sets the time limit.
    pub const fn with_time_limit(mut self, time_limit: Duration) -> Self {
        self.time_limit = time_limit;
        self
    }

    /// Sets the maximum DA block size.
    pub const fn with_max_da_block_size(mut self, max_da_block_size: u64) -> Self {
        self.max_da_block_size = Some(max_da_block_size);
        self
    }

    /// Sets the sequencer header `gasLimit` target.
    pub const fn with_desired_gas_limit(mut self, desired_gas_limit: u64) -> Self {
        self.desired_gas_limit = Some(desired_gas_limit);
        self
    }

    /// Sets whether built payloads carry their executed block.
    pub const fn with_include_executed_block(mut self, include_executed_block: bool) -> Self {
        self.include_executed_block = include_executed_block;
        self
    }

    /// Header `gasLimit` for the next block.
    ///
    /// Explicit payload-attribute overrides (safe/derivation import) win. Otherwise the
    /// configured GasCeil is applied with Ethereum 1/1024 elasticity, or the parent
    /// value is copied when no target is set.
    pub fn next_header_gas_limit(
        &self,
        parent_gas_limit: u64,
        attributes_gas_limit: Option<u64>,
    ) -> u64 {
        if let Some(explicit) = attributes_gas_limit {
            return explicit;
        }
        match self.desired_gas_limit {
            // A sub-minimum target is raised to `MINIMUM_GAS_LIMIT` before ramping,
            // mirroring go-ethereum's `CalcGasLimit` (`core/block_validator.go`).
            // `calculate_block_gas_limit` has no such floor on its own, so without
            // this the sequencer would ramp the header below the limit its own
            // header validation accepts and stop producing canonical blocks.
            Some(desired) => {
                calculate_block_gas_limit(parent_gas_limit, desired.max(MINIMUM_GAS_LIMIT))
            }
            None => parent_gas_limit,
        }
    }

    /// Creates a [`PayloadBuildingBreaker`] for this configuration.
    pub(crate) fn breaker(&self, block_gas_limit: u64) -> PayloadBuildingBreaker {
        // Use configured gas limit or fall back to block gas limit
        let effective_gas_limit = self.gas_limit.unwrap_or(block_gas_limit);
        PayloadBuildingBreaker::new(self.time_limit, effective_gas_limit, self.max_da_block_size)
    }
}

/// Used in the [`super::MorphPayloadBuilder`] to exit the transactions execution loop early.
///
/// The breaker checks three conditions:
/// 1. Time limit - stop if building takes too long
/// 2. Gas limit - stop if remaining gas is insufficient for any transaction
/// 3. DA limit - stop if data availability size limit is reached
#[derive(Debug, Clone)]
pub struct PayloadBuildingBreaker {
    /// When the payload building started.
    start: Instant,
    /// Maximum time allowed for building.
    time_limit: Duration,
    /// Gas limit for the payload.
    gas_limit: u64,
    /// Maximum DA block size.
    max_da_block_size: Option<u64>,
}

impl PayloadBuildingBreaker {
    /// Creates a new [`PayloadBuildingBreaker`].
    fn new(time_limit: Duration, gas_limit: u64, max_da_block_size: Option<u64>) -> Self {
        Self {
            start: Instant::now(),
            time_limit,
            gas_limit,
            max_da_block_size,
        }
    }

    /// Returns whether the payload building should stop.
    ///
    /// Returns `true` if any of the following conditions are met:
    /// - Time limit has been exceeded
    /// - Gas limit has been reached (leaving room for at least one minimal transaction)
    /// - DA size limit has been reached (leaving room for at least one minimal transaction)
    pub fn should_break(&self, gas_pool_used: u64, cumulative_da_size_used: u64) -> bool {
        // Check time limit
        if self.start.elapsed() >= self.time_limit {
            tracing::trace!(
                target: "payload_builder",
                elapsed = ?self.start.elapsed(),
                time_limit = ?self.time_limit,
                "time limit reached"
            );
            return true;
        }

        // Check gas limit - stop if remaining gas can't fit even the smallest transaction
        if gas_pool_used > self.gas_limit.saturating_sub(MIN_TRANSACTION_GAS) {
            tracing::trace!(
                target: "payload_builder",
                gas_pool_used,
                gas_limit = self.gas_limit,
                "gas limit reached"
            );
            return true;
        }

        // Check DA size limit if configured
        if let Some(max_size) = self.max_da_block_size
            && cumulative_da_size_used > max_size.saturating_sub(MIN_TRANSACTION_DATA_SIZE)
        {
            tracing::trace!(
                target: "payload_builder",
                cumulative_da_size_used,
                max_da_block_size = max_size,
                "DA size limit reached"
            );
            return true;
        }

        false
    }

    /// Returns the elapsed time since building started.
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = MorphBuilderConfig::default();
        assert_eq!(config.gas_limit, None);
        assert_eq!(config.time_limit, Duration::from_secs(1));
        assert_eq!(config.max_da_block_size, None);
        assert_eq!(config.desired_gas_limit, None);
    }

    #[test]
    fn test_config_builder_pattern() {
        // `gas_limit` is the soft packing cap, `desired_gas_limit` is the header
        // ceiling the sequencer ramps toward. Different dimensions, both set here.
        let config = MorphBuilderConfig::default()
            .with_gas_limit(20_000_000)
            .with_time_limit(Duration::from_millis(500))
            .with_max_da_block_size(720 * 1024)
            .with_desired_gas_limit(60_000_000);

        assert_eq!(config.gas_limit, Some(20_000_000));
        assert_eq!(config.time_limit, Duration::from_millis(500));
        assert_eq!(config.max_da_block_size, Some(720 * 1024));
        assert_eq!(config.desired_gas_limit, Some(60_000_000));
    }

    #[test]
    fn test_breaker_should_break_on_time_limit() {
        let breaker =
            PayloadBuildingBreaker::new(Duration::from_millis(100), 30_000_000, Some(720 * 1024));

        // Should not break immediately
        assert!(!breaker.should_break(0, 0));

        // Wait for time limit
        std::thread::sleep(Duration::from_millis(150));

        // Should break now
        assert!(breaker.should_break(0, 0));
    }

    #[test]
    fn test_breaker_should_break_on_gas_limit() {
        // Set gas_limit = 2 * MIN_TRANSACTION_GAS = 42000
        // Threshold = 42000 - 21000 = 21000
        // should_break returns true when gas_pool_used > threshold
        let gas_limit = 2 * MIN_TRANSACTION_GAS;
        let breaker = PayloadBuildingBreaker::new(Duration::from_secs(10), gas_limit, None);

        // At threshold (21000), should NOT break (21000 > 21000 is false)
        assert!(!breaker.should_break(MIN_TRANSACTION_GAS, 0));

        // Just over threshold, should break (21001 > 21000 is true)
        assert!(breaker.should_break(MIN_TRANSACTION_GAS + 1, 0));
    }

    #[test]
    fn test_breaker_should_break_on_da_limit() {
        // Set max_da = 2 * MIN_TRANSACTION_DATA_SIZE = 230
        // Threshold = 230 - 115 = 115
        let max_da_size = 2 * MIN_TRANSACTION_DATA_SIZE;
        let breaker =
            PayloadBuildingBreaker::new(Duration::from_secs(10), 30_000_000, Some(max_da_size));

        // At threshold (115), should NOT break (115 > 115 is false)
        assert!(!breaker.should_break(0, MIN_TRANSACTION_DATA_SIZE));

        // Just over threshold, should break (116 > 115 is true)
        assert!(breaker.should_break(0, MIN_TRANSACTION_DATA_SIZE + 1));
    }

    #[test]
    fn test_breaker_no_da_limit() {
        let breaker = PayloadBuildingBreaker::new(Duration::from_secs(10), 30_000_000, None);

        // Should not break even with huge DA size when no limit is set
        assert!(!breaker.should_break(0, u64::MAX));
    }

    #[test]
    fn test_config_breaker_uses_block_gas_limit_when_not_configured() {
        let config = MorphBuilderConfig::default();
        // When gas_limit is None, breaker uses block_gas_limit
        let block_gas_limit = 2 * MIN_TRANSACTION_GAS;

        let breaker = config.breaker(block_gas_limit);

        // Threshold = 42000 - 21000 = 21000
        // At threshold, should NOT break
        assert!(!breaker.should_break(MIN_TRANSACTION_GAS, 0));
        // Just over, should break
        assert!(breaker.should_break(MIN_TRANSACTION_GAS + 1, 0));
    }

    #[test]
    fn test_config_breaker_uses_configured_gas_limit() {
        // Configure a gas limit lower than block gas limit
        let configured_limit = 2 * MIN_TRANSACTION_GAS; // 42000
        let config = MorphBuilderConfig::default().with_gas_limit(configured_limit);
        let block_gas_limit = 30_000_000; // Much higher

        let breaker = config.breaker(block_gas_limit);

        // Should use configured_limit, not block_gas_limit
        // Threshold = 42000 - 21000 = 21000
        assert!(!breaker.should_break(MIN_TRANSACTION_GAS, 0));
        assert!(breaker.should_break(MIN_TRANSACTION_GAS + 1, 0));

        // Verify it's not using block_gas_limit
        // If using block_gas_limit, threshold would be ~29,979,000
        // and 21001 would NOT trigger the breaker
        // Since it does trigger, we know it's using configured_limit
    }

    /// Mainnet's genesis `gasLimit`, used as the parent value throughout these tests.
    const MAINNET_GAS_LIMIT: u64 = 30_000_000;

    #[test]
    fn next_header_gas_limit_copies_parent_without_target() {
        let config = MorphBuilderConfig::default();
        assert_eq!(
            config.next_header_gas_limit(MAINNET_GAS_LIMIT, None),
            MAINNET_GAS_LIMIT
        );
    }

    #[test]
    fn next_header_gas_limit_attributes_override_wins() {
        // Derivation imports (`newSafeL2Block`) carry the header's own value, which must
        // survive untouched even when the sequencer has a different target configured.
        let config = MorphBuilderConfig::default().with_desired_gas_limit(60_000_000);
        assert_eq!(
            config.next_header_gas_limit(MAINNET_GAS_LIMIT, Some(30_000_100)),
            30_000_100
        );
    }

    #[test]
    fn next_header_gas_limit_ramps_toward_desired_within_1024() {
        let parent = MAINNET_GAS_LIMIT;
        let config = MorphBuilderConfig::default().with_desired_gas_limit(60_000_000);

        // parent/1024 - 1 == 29_295, the largest step header validation accepts:
        // `validate_against_parent_gas_limit` rejects a diff of parent/1024 or more.
        assert_eq!(config.next_header_gas_limit(parent, None), 30_029_295);
        assert_eq!(
            config.next_header_gas_limit(parent, None) - parent,
            parent / 1024 - 1
        );
    }

    #[test]
    fn next_header_gas_limit_ramps_down_toward_lower_desired() {
        let parent = MAINNET_GAS_LIMIT;
        let config = MorphBuilderConfig::default().with_desired_gas_limit(20_000_000);

        assert_eq!(config.next_header_gas_limit(parent, None), 29_970_705);
        assert_eq!(
            parent - config.next_header_gas_limit(parent, None),
            parent / 1024 - 1
        );
    }

    #[test]
    fn next_header_gas_limit_converges_on_desired_and_stays() {
        for desired in [60_000_000u64, 10_000_000] {
            let config = MorphBuilderConfig::default().with_desired_gas_limit(desired);
            let mut gas_limit = MAINNET_GAS_LIMIT;

            // Ramping is bounded per block, so convergence takes hundreds of blocks.
            for _ in 0..4000 {
                gas_limit = config.next_header_gas_limit(gas_limit, None);
            }

            assert_eq!(gas_limit, desired, "should converge on {desired}");
            // Once reached, the target is a fixed point rather than oscillating.
            assert_eq!(config.next_header_gas_limit(gas_limit, None), desired);
        }
    }

    #[test]
    fn next_header_gas_limit_never_ramps_below_protocol_minimum() {
        // A target below `MINIMUM_GAS_LIMIT` (0 being the likeliest bad input) must be
        // raised to the floor, as go-ethereum's `CalcGasLimit` does. Ramping past it
        // would build headers the node's own validation rejects.
        let config = MorphBuilderConfig::default().with_desired_gas_limit(0);
        let mut gas_limit = MAINNET_GAS_LIMIT;

        for _ in 0..20_000 {
            gas_limit = config.next_header_gas_limit(gas_limit, None);
            assert!(
                gas_limit >= MINIMUM_GAS_LIMIT,
                "ramped to {gas_limit}, below the {MINIMUM_GAS_LIMIT} floor"
            );
        }

        assert_eq!(gas_limit, MINIMUM_GAS_LIMIT);
    }

    #[test]
    fn next_header_gas_limit_reaches_nearby_desired_in_one_step() {
        let parent = 30_000_000u64;
        let desired = parent + 100;
        let config = MorphBuilderConfig::default().with_desired_gas_limit(desired);
        assert_eq!(config.next_header_gas_limit(parent, None), desired);
    }
}
