#[cfg(feature = "std")]
use crate::MorphBlockAssembler;
use crate::{MorphEvmConfig, MorphEvmError, MorphNextBlockEnvAttributes};
use alloy_consensus::BlockHeader;
use alloy_primitives::{B256, U256};
use morph_chainspec::hardfork::MorphHardforks;
use morph_primitives::Block;
use morph_primitives::{MorphHeader, MorphPrimitives};
use morph_revm::{MorphBlockEnv, morph_evm_env};
use reth_chainspec::EthChainSpec;
use reth_evm::{ConfigureEvm, EvmEnvFor, ExecutionCtxFor};
use reth_evm_ethereum::EthBlockExecutionCtx;
use reth_primitives_traits::{SealedBlock, SealedHeader};
use std::borrow::Cow;

impl ConfigureEvm for MorphEvmConfig {
    type Primitives = MorphPrimitives;
    type Error = MorphEvmError;
    type NextBlockEnvCtx = MorphNextBlockEnvAttributes;
    type BlockExecutorFactory = Self;
    #[cfg(feature = "std")]
    type BlockAssembler = MorphBlockAssembler;

    #[cfg(feature = "std")]
    fn block_executor_factory(&self) -> &Self::BlockExecutorFactory {
        self
    }

    #[cfg(feature = "std")]
    fn block_assembler(&self) -> &Self::BlockAssembler {
        &self.block_assembler
    }

    fn evm_env(&self, header: &MorphHeader) -> Result<EvmEnvFor<Self>, Self::Error> {
        let spec = self
            .chain_spec()
            .morph_hardfork_at(header.number(), header.timestamp());

        let fee_recipient = self
            .chain_spec()
            .fee_vault_address()
            .unwrap_or_else(|| header.beneficiary());

        let block_env = MorphBlockEnv {
            number: U256::from(header.number()),
            beneficiary: fee_recipient,
            timestamp: U256::from(header.timestamp()),
            difficulty: header.difficulty(),
            prevrandao: header
                .mix_hash()
                .map(|hash| U256::from_be_bytes(hash.0))
                .unwrap_or_default(),
            gas_limit: U256::from(header.gas_limit()),
            basefee: U256::from(header.base_fee_per_gas().unwrap_or_default()),
            // Morph doesn't support EIP-4844 blob transactions; this is the minimum blob gas
            // price, which nothing observes because BLOBBASEFEE is disabled.
            blob_basefee: U256::ONE,
            ..Default::default()
        };

        Ok(morph_evm_env(
            spec,
            self.chain_spec().chain().id(),
            header.gas_limit(),
            block_env,
        ))
    }

    fn next_evm_env(
        &self,
        parent: &MorphHeader,
        attributes: &Self::NextBlockEnvCtx,
    ) -> Result<EvmEnvFor<Self>, Self::Error> {
        // Next block number is parent + 1
        let spec = self
            .chain_spec()
            .morph_hardfork_at(parent.number() + 1, attributes.timestamp);

        let fee_recipient = self
            .chain_spec()
            .fee_vault_address()
            .unwrap_or(attributes.suggested_fee_recipient);

        let block_env = MorphBlockEnv {
            number: U256::from(parent.number() + 1),
            beneficiary: fee_recipient,
            timestamp: U256::from(attributes.timestamp),
            difficulty: U256::ZERO,
            // Morph L2 follows geth's L2 path here: PREVRANDAO/mixHash is fixed to zero.
            prevrandao: U256::from_be_bytes(B256::ZERO.0),
            gas_limit: U256::from(attributes.gas_limit),
            basefee: U256::from(attributes.base_fee_per_gas.unwrap_or_else(|| {
                self.chain_spec()
                    .next_block_base_fee(parent, attributes.timestamp)
                    .unwrap_or_default()
            })),
            // See `evm_env`.
            blob_basefee: U256::ONE,
            ..Default::default()
        };

        Ok(morph_evm_env(
            spec,
            self.chain_spec().chain().id(),
            attributes.gas_limit,
            block_env,
        ))
    }

    fn context_for_block<'a>(
        &self,
        block: &'a SealedBlock<Block>,
    ) -> Result<ExecutionCtxFor<'a, Self>, Self::Error>
    where
        Self: 'a,
    {
        Ok(EthBlockExecutionCtx {
            parent_hash: block.header().parent_hash(),
            parent_beacon_block_root: block.header().parent_beacon_block_root(),
            ommers: &[],
            withdrawals: block
                .body()
                .withdrawals
                .as_ref()
                .map(|w| Cow::Borrowed(w.as_slice())),
            extra_data: block.extra_data().clone(),
            tx_count_hint: Some(block.body().transactions.len()),
            // Morph L2 has no PoS slot semantics; introduced upstream in alloy 2.0.
            slot_number: None,
        })
    }

    fn context_for_next_block(
        &self,
        parent: &SealedHeader<MorphHeader>,
        attributes: Self::NextBlockEnvCtx,
    ) -> Result<ExecutionCtxFor<'_, Self>, Self::Error> {
        Ok(EthBlockExecutionCtx {
            parent_hash: parent.hash(),
            parent_beacon_block_root: attributes.parent_beacon_block_root,
            ommers: &[],
            withdrawals: attributes
                .inner
                .withdrawals
                .map(|w| Cow::Owned(w.into_inner())),
            extra_data: attributes.inner.extra_data,
            tx_count_hint: None,
            // Morph L2 has no PoS slot semantics; introduced upstream in alloy 2.0.
            slot_number: None,
        })
    }

    #[cfg(feature = "firehose")]
    fn batch_executor<DB: reth_evm::Database>(
        &self,
        db: DB,
    ) -> impl reth_evm::execute::Executor<
        DB,
        Primitives = Self::Primitives,
        Error = reth_evm::execute::BlockExecutionError,
    > {
        reth_firehose::FirehoseBlockExecutor::new_with_chain_hooks(
            self.clone(),
            db,
            reth_firehose::LiveChainHooks,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_consensus::Header;
    use alloy_primitives::{B256, Bytes, U256};
    use morph_chainspec::MorphChainSpec;
    use reth_evm::{ConfigureEvm, NextBlockEnvAttributes};
    use std::sync::Arc;

    fn create_test_chainspec() -> Arc<MorphChainSpec> {
        let genesis_json = serde_json::json!({
            "config": {
                "chainId": 1337,
                "homesteadBlock": 0,
                "eip150Block": 0,
                "eip155Block": 0,
                "eip158Block": 0,
                "byzantiumBlock": 0,
                "constantinopleBlock": 0,
                "petersburgBlock": 0,
                "istanbulBlock": 0,
                "berlinBlock": 0,
                "londonBlock": 0,
                "mergeNetsplitBlock": 0,
                "terminalTotalDifficulty": 0,
                "terminalTotalDifficultyPassed": true,
                "shanghaiTime": 0,
                "cancunTime": 0,
                "bernoulliBlock": 0,
                "curieBlock": 0,
                "morph203Time": 0,
                "viridianTime": 0,
                "morph": {}
            },
            "alloc": {}
        });
        let genesis: alloy_genesis::Genesis = serde_json::from_value(genesis_json).unwrap();
        Arc::new(MorphChainSpec::from(genesis))
    }

    fn create_morph_header(number: u64, timestamp: u64) -> MorphHeader {
        MorphHeader {
            inner: Header {
                number,
                timestamp,
                gas_limit: 30_000_000,
                base_fee_per_gas: Some(1_000_000),
                ..Default::default()
            },
            next_l1_msg_index: 0,
        }
    }

    #[test]
    fn test_evm_env_sets_chain_id() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let header = create_morph_header(100, 1000);
        let env = config.evm_env(&header).unwrap();

        assert_eq!(env.version.chain_id, 1337);
    }

    #[test]
    fn test_evm_env_sets_block_env_fields() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let header = create_morph_header(100, 1000);
        let env = config.evm_env(&header).unwrap();

        assert_eq!(env.block.number, U256::from(100u64));
        assert_eq!(env.block.timestamp, U256::from(1000u64));
        assert_eq!(env.block.gas_limit, U256::from(30_000_000));
        assert_eq!(env.block.basefee, U256::from(1_000_000));
    }

    #[test]
    fn test_evm_env_blob_gas_placeholder() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let header = create_morph_header(100, 1000);
        let env = config.evm_env(&header).unwrap();

        // Morph uses a placeholder blob base fee
        assert_eq!(env.block.blob_basefee, U256::ONE);
    }

    #[test]
    fn test_evm_env_eip7623_disabled() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let header = create_morph_header(100, 1000);
        let env = config.evm_env(&header).unwrap();

        assert!(!env.version.feature(evm2::EvmFeatures::EIP7623));
    }

    #[test]
    fn test_next_evm_env_increments_block_number() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let parent = create_morph_header(99, 1000);
        let attrs = MorphNextBlockEnvAttributes {
            inner: NextBlockEnvAttributes {
                timestamp: 1001,
                suggested_fee_recipient: alloy_primitives::Address::ZERO,
                prev_randao: B256::repeat_byte(0xcc),
                gas_limit: 30_000_000,
                parent_beacon_block_root: None,
                withdrawals: None,
                extra_data: Bytes::new(),
                slot_number: None,
            },
            base_fee_per_gas: Some(500_000),
        };

        let env = config.next_evm_env(&parent, &attrs).unwrap();

        assert_eq!(env.block.number, U256::from(100u64));
        assert_eq!(env.block.timestamp, U256::from(1001u64));
        assert_eq!(env.block.basefee, U256::from(500_000));
    }

    #[test]
    fn test_context_for_block_populates_fields() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let header = create_morph_header(100, 1000);
        let block = morph_primitives::Block {
            header,
            body: morph_primitives::BlockBody {
                transactions: vec![],
                ommers: vec![],
                withdrawals: None,
            },
        };
        let sealed = SealedBlock::seal_slow(block);

        let ctx = config.context_for_block(&sealed).unwrap();
        assert_eq!(ctx.parent_hash, sealed.header().parent_hash());
        assert!(ctx.ommers.is_empty());
    }

    #[test]
    fn test_context_for_next_block_uses_parent_hash() {
        let chain_spec = create_test_chainspec();
        let config = MorphEvmConfig::new_with_default_factory(chain_spec);

        let parent = create_morph_header(99, 1000);
        let parent_sealed = SealedHeader::seal_slow(parent);

        let attrs = MorphNextBlockEnvAttributes {
            inner: NextBlockEnvAttributes {
                timestamp: 1001,
                suggested_fee_recipient: alloy_primitives::Address::ZERO,
                prev_randao: B256::ZERO,
                gas_limit: 30_000_000,
                parent_beacon_block_root: None,
                withdrawals: None,
                extra_data: Bytes::new(),
                slot_number: None,
            },
            base_fee_per_gas: None,
        };

        let ctx = config
            .context_for_next_block(&parent_sealed, attrs)
            .unwrap();
        assert_eq!(ctx.parent_hash, parent_sealed.hash());
    }
}
