//! Morph-specific EVM execution on top of evm2.
//!
//! This crate provides low-level EVM execution logic for Morph L2, including
//! custom transaction validation, fee handling, and L1 data fee calculation.
//!
//! # Main Components
//!
//! - [`MorphEvm`]: An evm2 EVM with the Morph type family and transaction handler
//! - [`handler`]: Transaction handler implementing fee deduction and reimbursement
//! - [`L1BlockInfo`]: L1 gas price oracle data for L1 data fee calculation
//! - [`TokenFeeInfo`]: Token registry data for Morph transaction fee support
//!
//! # Fee Handling
//!
//! Morph L2 has three types of fees:
//!
//! 1. **L2 Execution Fee**: Standard gas fee for EVM execution
//! 2. **L1 Data Fee**: Fee for posting transaction data to L1 (calculated from L1 gas price)
//! 3. **Morph Token Fee**: Optional ERC20 token payment instead of ETH
//!
//! # L1 Messages
//!
//! L1 message transactions (type `0x7E`) are special:
//! - No signature validation required
//! - No fee deduction (paid on L1)
//! - Sender is recovered from the transaction itself
//!
//! # Error Types
//!
//! - [`MorphInvalidTransaction`]: Invalid transaction errors, carried by
//!   [`evm2::registry::HandlerError::External`]

#![cfg_attr(not(test), warn(unused_crate_dependencies))]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod block;
pub mod error;
pub mod evm;
pub mod handler;
pub mod l1block;
pub mod precompiles;
pub mod token_fee;
mod tx;

pub use block::MorphBlockEnv;
pub use error::MorphInvalidTransaction;
pub use evm::{
    FeeFrameFilter, MorphEvm, MorphEvmEnv, MorphEvmExt, MorphEvmTypes, MorphMessageExt,
    MorphTxResultExt, SlotFeeTransfer, morph_evm, morph_evm_env, morph_version,
};
pub use l1block::{
    GPO_BLOB_SCALAR_SLOT,
    GPO_COMMIT_SCALAR_SLOT,
    GPO_IS_CURIE_SLOT,
    GPO_L1_BASE_FEE_SLOT,
    GPO_L1_BLOB_BASE_FEE_SLOT,
    GPO_OVERHEAD_SLOT,
    // Storage slots
    GPO_OWNER_SLOT,
    GPO_SCALAR_SLOT,
    GPO_WHITELIST_SLOT,
    L1_GAS_PRICE_ORACLE_ADDRESS,
    L1BlockInfo,
};
pub use precompiles::morph_precompiles;
pub use token_fee::{
    L2_TOKEN_REGISTRY_ADDRESS, TokenFeeInfo, TokenRegistryEntry, compute_mapping_slot,
    compute_mapping_slot_for_address, encode_balance_of_calldata,
};
pub use tx::{MorphAuthorization, MorphTxEnv, MorphTxExt, encode_simulated_tx_for_l1_fee};
