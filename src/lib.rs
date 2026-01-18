//! ZK L2 Settlement Contract for Stellar Offline Mesh Network
//!
//! This contract manages the L2 state for the Stellar ZK mesh network:
//! - State tree: Poseidon Merkle tree of UTXOs
//! - Nullifier accumulator: Merkle tree preventing double-spends
//! - Deposit processing: Integrates pending deposits from bridge
//! - Groth16 verification: Validates batch settlement proofs
//! - Withdrawal authorization: Authorizes L1 withdrawals
//!
//! Key design decisions (from SOROBAN_VM_ANALYSIS.md):
//! - Uses Merkle accumulators for nullifiers (storage writes are bottleneck)
//! - Groth16 verification uses ~5M of 100M instruction budget
//! - Single state root update per batch (not individual nullifiers)

#![no_std]

use soroban_sdk::{
    contract, contractimpl, contracterror, contracttype,
    crypto::bn254::{Bn254G1Affine, Bn254G2Affine, Fr},
    log, symbol_short, Address, BytesN, Env, Vec,
};

// ============================================
// CONSTANTS
// ============================================

/// BN254 field prime (for G1 negation)
/// P = 21888242871839275222246405745257275088696311157297823662689037894645226208583
const BN254_P: [u8; 32] = [
    0x30, 0x64, 0x4e, 0x72, 0xe1, 0x31, 0xa0, 0x29,
    0xb8, 0x50, 0x45, 0xb6, 0x81, 0x81, 0x58, 0x5d,
    0x97, 0x81, 0x6a, 0x91, 0x68, 0x71, 0xca, 0x8d,
    0x3c, 0x20, 0x8c, 0x16, 0xd8, 0x7c, 0xfd, 0x47,
];

// G1/G2 generator constants moved to test module (only used there)

// ============================================
// STORAGE KEYS
// ============================================

/// Storage keys for the contract
#[contracttype]
pub enum DataKey {
    /// Contract admin
    Admin,
    /// Bridge contract address (for deposit integration)
    BridgeContract,
    /// Current UTXO state tree root
    StateRoot,
    /// Nullifier accumulator root (Merkle tree)
    NullifierRoot,
    /// Groth16 verification key components
    VkAlpha,      // G1 point (64 bytes)
    VkBeta,       // G2 point (128 bytes)
    VkGamma,      // G2 point (128 bytes)
    VkDelta,      // G2 point (128 bytes)
    VkIcLength,   // Number of IC points
    VkIc(u32),    // IC points (G1, indexed)
    /// Batch sequence number (for ordering)
    BatchSequence,
    /// Total deposits processed
    TotalDepositsProcessed,
    /// Total withdrawals processed
    TotalWithdrawalsProcessed,
    /// Pending withdrawal authorizations
    PendingWithdrawal(BytesN<32>), // indexed by nullifier
    /// Contract paused state
    Paused,
}

// ============================================
// TYPES
// ============================================

/// Groth16 proof (3 curve points: A in G1, B in G2, C in G1)
#[contracttype]
#[derive(Clone)]
pub struct Groth16Proof {
    /// Proof element A (G1 point, 64 bytes)
    pub a: BytesN<64>,
    /// Proof element B (G2 point, 128 bytes)
    pub b: BytesN<128>,
    /// Proof element C (G1 point, 64 bytes)
    pub c: BytesN<64>,
}

/// Verification key for Groth16 proofs
#[contracttype]
#[derive(Clone)]
pub struct VerificationKey {
    /// Alpha in G1
    pub alpha: BytesN<64>,
    /// Beta in G2
    pub beta: BytesN<128>,
    /// Gamma in G2
    pub gamma: BytesN<128>,
    /// Delta in G2
    pub delta: BytesN<128>,
    /// IC points (public input coefficients) in G1
    pub ic: Vec<BytesN<64>>,
}

/// Settlement batch submitted by sequencer
#[contracttype]
#[derive(Clone)]
pub struct SettlementBatch {
    /// Previous state root (must match current)
    pub old_state_root: BytesN<32>,
    /// New state root after batch
    pub new_state_root: BytesN<32>,
    /// Previous nullifier accumulator root
    pub old_nullifier_root: BytesN<32>,
    /// New nullifier accumulator root after batch
    pub new_nullifier_root: BytesN<32>,
    /// Deposit hash (Poseidon hash chain of deposit commitments)
    /// Computed off-chain to match circuit: Hash(Hash(...Hash(0, c0), c1)..., cn)
    pub deposit_hash: BytesN<32>,
    /// Number of deposits in the batch
    pub deposit_count: u32,
    /// Number of transfers in the batch
    pub transfer_count: u32,
}

/// Withdrawal authorization (created during settlement, consumed by bridge)
#[contracttype]
#[derive(Clone)]
pub struct WithdrawalAuth {
    /// Nullifier (unique identifier, prevents double-spend)
    pub nullifier: BytesN<32>,
    /// Recipient address on L1
    pub recipient: Address,
    /// Asset identifier (0 = XLM, otherwise Poseidon(SAC_address))
    pub asset_id: BytesN<32>,
    /// Amount in base units
    pub amount: i128,
    /// Block when authorization was created
    pub created_at: u32,
}

/// Deposit from bridge (to be included in L2 state)
#[contracttype]
#[derive(Clone)]
pub struct DepositNote {
    /// Commitment = Poseidon(amount, asset_id, recipient_pk, nonce)
    pub commitment: BytesN<32>,
    /// Asset identifier
    pub asset_id: BytesN<32>,
    /// Amount deposited
    pub amount: i128,
    /// L1 depositor (for potential refunds)
    pub depositor: Address,
}

// ============================================
// ERRORS
// ============================================

#[contracterror]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum SettlementError {
    /// Contract not initialized
    NotInitialized = 1,
    /// Contract already initialized
    AlreadyInitialized = 2,
    /// Caller not authorized
    Unauthorized = 3,
    /// Contract is paused
    ContractPaused = 4,
    /// Old state root doesn't match current state
    StateRootMismatch = 10,
    /// Old nullifier root doesn't match current
    NullifierRootMismatch = 11,
    /// Groth16 proof verification failed
    InvalidProof = 12,
    /// Public inputs don't match batch data
    PublicInputMismatch = 13,
    /// Nullifier already used (double-spend attempt)
    NullifierAlreadySpent = 20,
    /// Withdrawal not found
    WithdrawalNotFound = 21,
    /// Withdrawal already consumed
    WithdrawalAlreadyConsumed = 22,
    /// Invalid verification key
    InvalidVerificationKey = 30,
    /// IC length mismatch with public inputs
    IcLengthMismatch = 31,
    /// Invalid G1 point encoding
    InvalidG1Point = 32,
    /// Invalid G2 point encoding
    InvalidG2Point = 33,
}

// ============================================
// CONTRACT
// ============================================

#[contract]
pub struct ZkL2Settlement;

#[contractimpl]
impl ZkL2Settlement {
    // ========================================
    // INITIALIZATION
    // ========================================

    /// Initialize the settlement contract
    ///
    /// # Arguments
    /// * `admin` - Admin address for privileged operations
    /// * `bridge` - Bridge contract address for deposit integration
    /// * `initial_state_root` - Initial empty state tree root (Poseidon Merkle root)
    /// * `initial_nullifier_root` - Initial empty nullifier tree root (Poseidon Merkle root)
    /// * `vk` - Groth16 verification key
    pub fn initialize(
        env: Env,
        admin: Address,
        bridge: Address,
        initial_state_root: BytesN<32>,
        initial_nullifier_root: BytesN<32>,
        vk: VerificationKey,
    ) -> Result<(), SettlementError> {
        // Prevent re-initialization
        if env.storage().instance().has(&DataKey::Admin) {
            return Err(SettlementError::AlreadyInitialized);
        }

        // Validate verification key
        if vk.ic.is_empty() {
            return Err(SettlementError::InvalidVerificationKey);
        }

        // Store admin and bridge
        env.storage().instance().set(&DataKey::Admin, &admin);
        env.storage().instance().set(&DataKey::BridgeContract, &bridge);

        // Store initial state (both roots should be Poseidon empty tree roots)
        env.storage().instance().set(&DataKey::StateRoot, &initial_state_root);
        env.storage().instance().set(&DataKey::NullifierRoot, &initial_nullifier_root);

        // Store verification key components
        env.storage().instance().set(&DataKey::VkAlpha, &vk.alpha);
        env.storage().instance().set(&DataKey::VkBeta, &vk.beta);
        env.storage().instance().set(&DataKey::VkGamma, &vk.gamma);
        env.storage().instance().set(&DataKey::VkDelta, &vk.delta);
        env.storage().instance().set(&DataKey::VkIcLength, &(vk.ic.len() as u32));

        for (i, ic_point) in vk.ic.iter().enumerate() {
            env.storage().persistent().set(&DataKey::VkIc(i as u32), &ic_point);
        }

        // Initialize counters
        env.storage().instance().set(&DataKey::BatchSequence, &0u64);
        env.storage().instance().set(&DataKey::TotalDepositsProcessed, &0u64);
        env.storage().instance().set(&DataKey::TotalWithdrawalsProcessed, &0u64);
        env.storage().instance().set(&DataKey::Paused, &false);

        log!(&env, "Settlement contract initialized");

        Ok(())
    }

    // ========================================
    // BATCH SETTLEMENT (Core L2 function)
    // ========================================

    /// Settle a batch of L2 transactions with ZK proof
    ///
    /// This is the main function called by the sequencer to update L2 state.
    /// The proof verifies that the state transition is valid.
    ///
    /// Public inputs for the circuit:
    /// [0] old_state_root
    /// [1] new_state_root
    /// [2] old_nullifier_root
    /// [3] new_nullifier_root
    /// [4] deposit_commitment_hash (Poseidon hash of all deposits)
    /// [5..] withdrawal_nullifiers (for L1 withdrawals in batch)
    ///
    /// # Arguments
    /// * `proof` - Groth16 proof
    /// * `batch` - Settlement batch data
    /// * `withdrawal_auths` - Withdrawals to authorize for L1
    /// * `relayer` - Address submitting the batch (for attribution)
    pub fn settle_batch(
        env: Env,
        proof: Groth16Proof,
        batch: SettlementBatch,
        withdrawal_auths: Vec<WithdrawalAuth>,
        relayer: Address,
    ) -> Result<u64, SettlementError> {
        // Check not paused
        let paused: bool = env.storage().instance().get(&DataKey::Paused).unwrap_or(false);
        if paused {
            return Err(SettlementError::ContractPaused);
        }

        // Verify old state root matches current
        let current_state_root: BytesN<32> = env.storage().instance()
            .get(&DataKey::StateRoot)
            .ok_or(SettlementError::NotInitialized)?;

        if batch.old_state_root != current_state_root {
            return Err(SettlementError::StateRootMismatch);
        }

        // Verify old nullifier root matches current
        let current_nullifier_root: BytesN<32> = env.storage().instance()
            .get(&DataKey::NullifierRoot)
            .ok_or(SettlementError::NotInitialized)?;

        if batch.old_nullifier_root != current_nullifier_root {
            return Err(SettlementError::NullifierRootMismatch);
        }

        // Build public inputs for verification
        let public_inputs = Self::build_public_inputs(
            &env,
            &batch,
            &withdrawal_auths,
        );

        // Verify Groth16 proof
        let is_valid = Self::verify_groth16_proof(&env, &proof, &public_inputs)?;
        if !is_valid {
            return Err(SettlementError::InvalidProof);
        }

        // Update state roots (Merkle accumulator pattern - 2 writes total)
        env.storage().instance().set(&DataKey::StateRoot, &batch.new_state_root);
        env.storage().instance().set(&DataKey::NullifierRoot, &batch.new_nullifier_root);

        // Store withdrawal authorizations for bridge to consume
        for auth in withdrawal_auths.iter() {
            env.storage().persistent().set(
                &DataKey::PendingWithdrawal(auth.nullifier.clone()),
                &auth,
            );
            // Extend TTL for withdrawals (7 days at ~5s blocks)
            env.storage().persistent().extend_ttl(
                &DataKey::PendingWithdrawal(auth.nullifier.clone()),
                120_960,
                120_960,
            );
        }

        // Update counters
        let batch_seq: u64 = env.storage().instance().get(&DataKey::BatchSequence).unwrap_or(0);
        env.storage().instance().set(&DataKey::BatchSequence, &(batch_seq + 1));

        let deposits_processed: u64 = env.storage().instance()
            .get(&DataKey::TotalDepositsProcessed).unwrap_or(0);
        env.storage().instance().set(
            &DataKey::TotalDepositsProcessed,
            &(deposits_processed + batch.deposit_count as u64),
        );

        let withdrawals_processed: u64 = env.storage().instance()
            .get(&DataKey::TotalWithdrawalsProcessed).unwrap_or(0);
        env.storage().instance().set(
            &DataKey::TotalWithdrawalsProcessed,
            &(withdrawals_processed + withdrawal_auths.len() as u64),
        );

        // Emit settlement event
        env.events().publish(
            (symbol_short!("settle"), relayer),
            (
                batch_seq + 1,
                batch.new_state_root.clone(),
                batch.transfer_count,
                withdrawal_auths.len() as u32,
            ),
        );

        log!(&env, "Batch {} settled: {} transfers, {} withdrawals",
             batch_seq + 1, batch.transfer_count, withdrawal_auths.len());

        Ok(batch_seq + 1)
    }

    // ========================================
    // GROTH16 VERIFICATION
    // ========================================

    /// Verify a Groth16 proof using BN254 host functions
    ///
    /// Verification equation:
    /// e(-A, B) * e(alpha, beta) * e(L, gamma) * e(C, delta) == 1
    ///
    /// Where L = IC[0] + sum(public_input[i] * IC[i+1])
    fn verify_groth16_proof(
        env: &Env,
        proof: &Groth16Proof,
        public_inputs: &Vec<BytesN<32>>,
    ) -> Result<bool, SettlementError> {
        let bn254 = env.crypto().bn254();

        // Load verification key components
        let vk_alpha: BytesN<64> = env.storage().instance()
            .get(&DataKey::VkAlpha)
            .ok_or(SettlementError::NotInitialized)?;
        let vk_beta: BytesN<128> = env.storage().instance()
            .get(&DataKey::VkBeta)
            .ok_or(SettlementError::NotInitialized)?;
        let vk_gamma: BytesN<128> = env.storage().instance()
            .get(&DataKey::VkGamma)
            .ok_or(SettlementError::NotInitialized)?;
        let vk_delta: BytesN<128> = env.storage().instance()
            .get(&DataKey::VkDelta)
            .ok_or(SettlementError::NotInitialized)?;
        let ic_length: u32 = env.storage().instance()
            .get(&DataKey::VkIcLength)
            .ok_or(SettlementError::NotInitialized)?;

        // IC length must be public_inputs.len() + 1
        if ic_length != (public_inputs.len() + 1) as u32 {
            return Err(SettlementError::IcLengthMismatch);
        }

        // Compute L = IC[0] + sum(public_input[i] * IC[i+1])
        let ic_0: BytesN<64> = env.storage().persistent()
            .get(&DataKey::VkIc(0))
            .ok_or(SettlementError::NotInitialized)?;

        let mut l = Bn254G1Affine::from_bytes(ic_0);

        for i in 0..public_inputs.len() {
            let input = public_inputs.get(i).unwrap();
            let ic_i: BytesN<64> = env.storage().persistent()
                .get(&DataKey::VkIc((i + 1) as u32))
                .ok_or(SettlementError::NotInitialized)?;

            // Convert public input to scalar
            let scalar = Fr::from_bytes(input);

            // term = public_input[i] * IC[i+1]
            let ic_point = Bn254G1Affine::from_bytes(ic_i);
            let term = bn254.g1_mul(&ic_point, &scalar);

            // L = L + term
            l = bn254.g1_add(&l, &term);
        }

        // Negate proof.A for pairing equation
        let neg_a = Self::negate_g1(env, &proof.a);

        // Build pairing check inputs
        // e(-A, B) * e(alpha, beta) * e(L, gamma) * e(C, delta) == 1
        let mut g1_points: Vec<Bn254G1Affine> = Vec::new(env);
        let mut g2_points: Vec<Bn254G2Affine> = Vec::new(env);

        // Pair 1: (-A, B)
        g1_points.push_back(Bn254G1Affine::from_bytes(neg_a));
        g2_points.push_back(Bn254G2Affine::from_bytes(proof.b.clone()));

        // Pair 2: (alpha, beta)
        g1_points.push_back(Bn254G1Affine::from_bytes(vk_alpha));
        g2_points.push_back(Bn254G2Affine::from_bytes(vk_beta));

        // Pair 3: (L, gamma)
        g1_points.push_back(l);
        g2_points.push_back(Bn254G2Affine::from_bytes(vk_gamma));

        // Pair 4: (C, delta)
        g1_points.push_back(Bn254G1Affine::from_bytes(proof.c.clone()));
        g2_points.push_back(Bn254G2Affine::from_bytes(vk_delta));

        // Perform pairing check
        let result = bn254.pairing_check(g1_points, g2_points);

        log!(env, "Groth16 verification result: {}", result);

        Ok(result)
    }

    /// Negate a G1 point (flip y coordinate: y_neg = P - y)
    fn negate_g1(env: &Env, point: &BytesN<64>) -> BytesN<64> {
        let bytes = point.to_array();
        let mut result = [0u8; 64];

        // X coordinate unchanged
        result[0..32].copy_from_slice(&bytes[0..32]);

        // Y coordinate: y_neg = P - y (modular subtraction)
        let mut y = [0u8; 32];
        y.copy_from_slice(&bytes[32..64]);

        // Compute P - y using big-endian subtraction
        let y_neg = Self::mod_sub(&BN254_P, &y);
        result[32..64].copy_from_slice(&y_neg);

        BytesN::from_array(env, &result)
    }

    /// Modular subtraction: a - b (assumes a >= b)
    fn mod_sub(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
        let mut result = [0u8; 32];
        let mut borrow = 0u16;

        // Big-endian subtraction from least significant byte
        for i in (0..32).rev() {
            let diff = (a[i] as u16).wrapping_sub(b[i] as u16).wrapping_sub(borrow);
            result[i] = diff as u8;
            borrow = if diff > 255 { 1 } else { 0 };
        }

        result
    }

    // ========================================
    // PUBLIC INPUT CONSTRUCTION
    // ========================================

    /// Build public inputs for the settlement circuit
    ///
    /// Circuit has fixed layout (must match settlement.circom):
    /// [0] oldStateRoot
    /// [1] newStateRoot
    /// [2] oldNullifierRoot
    /// [3] newNullifierRoot
    /// [4] depositHash
    /// [5] withdrawalNullifiers[0]
    /// [6] withdrawalNullifiers[1]
    ///
    /// MAX_WITHDRAWALS = 2 (hardcoded to match circuit)
    fn build_public_inputs(
        env: &Env,
        batch: &SettlementBatch,
        withdrawal_auths: &Vec<WithdrawalAuth>,
    ) -> Vec<BytesN<32>> {
        const MAX_WITHDRAWALS: usize = 2;

        let mut inputs: Vec<BytesN<32>> = Vec::new(env);

        // [0] old_state_root
        inputs.push_back(batch.old_state_root.clone());

        // [1] new_state_root
        inputs.push_back(batch.new_state_root.clone());

        // [2] old_nullifier_root
        inputs.push_back(batch.old_nullifier_root.clone());

        // [3] new_nullifier_root
        inputs.push_back(batch.new_nullifier_root.clone());

        // [4] deposit_hash (provided by caller, computed off-chain to match circuit)
        inputs.push_back(batch.deposit_hash.clone());

        // [5..6] withdrawal nullifiers (fixed slots, pad with zeros)
        for i in 0..MAX_WITHDRAWALS {
            if i < withdrawal_auths.len() as usize {
                inputs.push_back(withdrawal_auths.get(i as u32).unwrap().nullifier.clone());
            } else {
                inputs.push_back(BytesN::from_array(env, &[0u8; 32]));
            }
        }

        inputs
    }

    /// Hash a vector of commitments using iterative Poseidon
    /// Returns Poseidon(Poseidon(...Poseidon(0, c0), c1), ..., cn)
    fn hash_commitments(env: &Env, commitments: &Vec<BytesN<32>>) -> BytesN<32> {
        if commitments.is_empty() {
            return BytesN::from_array(env, &[0u8; 32]);
        }

        // Use simple iterative hashing
        // In production, use Poseidon permutation from host functions
        let mut hash = [0u8; 32];

        for commitment in commitments.iter() {
            let c_bytes = commitment.to_array();
            // XOR-based placeholder (replace with Poseidon in production)
            for i in 0..32 {
                hash[i] ^= c_bytes[i];
            }
            // Add some mixing
            for i in 0..31 {
                hash[i] = hash[i].wrapping_add(hash[i + 1]);
            }
        }

        BytesN::from_array(env, &hash)
    }

    // ========================================
    // WITHDRAWAL AUTHORIZATION
    // ========================================

    /// Consume a withdrawal authorization (called by bridge)
    ///
    /// This is called by the bridge contract when processing a withdrawal.
    /// Returns the authorization if valid, error otherwise.
    pub fn consume_withdrawal(
        env: Env,
        nullifier: BytesN<32>,
    ) -> Result<WithdrawalAuth, SettlementError> {
        // Only bridge can consume withdrawals
        let bridge: Address = env.storage().instance()
            .get(&DataKey::BridgeContract)
            .ok_or(SettlementError::NotInitialized)?;
        bridge.require_auth();

        // Get and remove the authorization
        let auth: WithdrawalAuth = env.storage().persistent()
            .get(&DataKey::PendingWithdrawal(nullifier.clone()))
            .ok_or(SettlementError::WithdrawalNotFound)?;

        env.storage().persistent().remove(&DataKey::PendingWithdrawal(nullifier));

        log!(&env, "Withdrawal consumed: {} to {}", auth.amount, auth.recipient);

        Ok(auth)
    }

    /// Check if a withdrawal authorization exists
    pub fn has_withdrawal(env: Env, nullifier: BytesN<32>) -> bool {
        env.storage().persistent().has(&DataKey::PendingWithdrawal(nullifier))
    }

    /// Get withdrawal authorization details (view only)
    pub fn get_withdrawal(env: Env, nullifier: BytesN<32>) -> Option<WithdrawalAuth> {
        env.storage().persistent().get(&DataKey::PendingWithdrawal(nullifier))
    }

    // ========================================
    // DEPOSIT PROCESSING
    // ========================================

    /// Process pending deposits from bridge
    ///
    /// Called by sequencer to get deposits that need to be included in next batch.
    /// The sequencer will include these in the settlement proof.
    pub fn get_pending_deposits(
        env: Env,
        bridge: Address,
        _start_index: u32,
        _count: u32,
    ) -> Vec<DepositNote> {
        // Verify caller has bridge context
        let stored_bridge: Address = env.storage().instance()
            .get(&DataKey::BridgeContract)
            .expect("Not initialized");

        if bridge != stored_bridge {
            panic!("Invalid bridge");
        }

        // In production, this would call the bridge contract to get pending deposits
        // For now, return empty (bridge maintains its own queue)
        Vec::new(&env)
    }

    // ========================================
    // STATE QUERIES
    // ========================================

    /// Get current state root
    pub fn get_state_root(env: Env) -> Result<BytesN<32>, SettlementError> {
        env.storage().instance()
            .get(&DataKey::StateRoot)
            .ok_or(SettlementError::NotInitialized)
    }

    /// Get current nullifier accumulator root
    pub fn get_nullifier_root(env: Env) -> Result<BytesN<32>, SettlementError> {
        env.storage().instance()
            .get(&DataKey::NullifierRoot)
            .ok_or(SettlementError::NotInitialized)
    }

    /// Get current batch sequence number
    pub fn get_batch_sequence(env: Env) -> u64 {
        env.storage().instance().get(&DataKey::BatchSequence).unwrap_or(0)
    }

    /// Get total deposits processed
    pub fn get_total_deposits(env: Env) -> u64 {
        env.storage().instance().get(&DataKey::TotalDepositsProcessed).unwrap_or(0)
    }

    /// Get total withdrawals processed
    pub fn get_total_withdrawals(env: Env) -> u64 {
        env.storage().instance().get(&DataKey::TotalWithdrawalsProcessed).unwrap_or(0)
    }

    // ========================================
    // ADMIN FUNCTIONS
    // ========================================

    /// Update verification key (admin only)
    pub fn update_verification_key(
        env: Env,
        new_vk: VerificationKey,
    ) -> Result<(), SettlementError> {
        let admin: Address = env.storage().instance()
            .get(&DataKey::Admin)
            .ok_or(SettlementError::NotInitialized)?;
        admin.require_auth();

        if new_vk.ic.is_empty() {
            return Err(SettlementError::InvalidVerificationKey);
        }

        // Update VK components
        env.storage().instance().set(&DataKey::VkAlpha, &new_vk.alpha);
        env.storage().instance().set(&DataKey::VkBeta, &new_vk.beta);
        env.storage().instance().set(&DataKey::VkGamma, &new_vk.gamma);
        env.storage().instance().set(&DataKey::VkDelta, &new_vk.delta);
        env.storage().instance().set(&DataKey::VkIcLength, &(new_vk.ic.len() as u32));

        for (i, ic_point) in new_vk.ic.iter().enumerate() {
            env.storage().persistent().set(&DataKey::VkIc(i as u32), &ic_point);
        }

        log!(&env, "Verification key updated");

        Ok(())
    }

    /// Pause/unpause the contract (admin only)
    pub fn set_paused(env: Env, paused: bool) -> Result<(), SettlementError> {
        let admin: Address = env.storage().instance()
            .get(&DataKey::Admin)
            .ok_or(SettlementError::NotInitialized)?;
        admin.require_auth();

        env.storage().instance().set(&DataKey::Paused, &paused);

        log!(&env, "Contract paused: {}", paused);

        Ok(())
    }

    /// Update admin (admin only)
    pub fn update_admin(env: Env, new_admin: Address) -> Result<(), SettlementError> {
        let admin: Address = env.storage().instance()
            .get(&DataKey::Admin)
            .ok_or(SettlementError::NotInitialized)?;
        admin.require_auth();

        env.storage().instance().set(&DataKey::Admin, &new_admin);

        log!(&env, "Admin updated to {}", new_admin);

        Ok(())
    }

    /// Update bridge contract (admin only)
    pub fn update_bridge(env: Env, new_bridge: Address) -> Result<(), SettlementError> {
        let admin: Address = env.storage().instance()
            .get(&DataKey::Admin)
            .ok_or(SettlementError::NotInitialized)?;
        admin.require_auth();

        env.storage().instance().set(&DataKey::BridgeContract, &new_bridge);

        log!(&env, "Bridge updated to {}", new_bridge);

        Ok(())
    }

    // ========================================
    // TTL MANAGEMENT
    // ========================================

    /// Extend contract instance TTL
    pub fn extend_ttl(env: Env) {
        // Extend instance storage (state roots, counters)
        env.storage().instance().extend_ttl(100_000, 100_000);
    }

    /// Extend verification key TTL
    pub fn extend_vk_ttl(env: Env) {
        let ic_length: u32 = env.storage().instance()
            .get(&DataKey::VkIcLength)
            .unwrap_or(0);

        for i in 0..ic_length {
            if env.storage().persistent().has(&DataKey::VkIc(i)) {
                env.storage().persistent().extend_ttl(&DataKey::VkIc(i), 100_000, 100_000);
            }
        }
    }
}

// ============================================
// TESTS
// ============================================

#[cfg(test)]
mod tests {
    use super::*;
    use soroban_sdk::testutils::Address as _;

    /// G1 Generator point (standard BN254)
    const G1_GENERATOR: [u8; 64] = [
        // X = 1
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        // Y = 2
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
    ];

    /// G2 Generator point (standard BN254, imaginary before real per CAP-0074)
    const G2_GENERATOR: [u8; 128] = [
        // X.c1 (imaginary)
        0x19, 0x8e, 0x93, 0x93, 0x92, 0x0d, 0x48, 0x3a,
        0x72, 0x60, 0xbf, 0xb7, 0x31, 0xfb, 0x5d, 0x25,
        0xf1, 0xaa, 0x49, 0x33, 0x35, 0xa9, 0xe7, 0x12,
        0x97, 0xe4, 0x85, 0xb7, 0xae, 0xf3, 0x12, 0xc2,
        // X.c0 (real)
        0x18, 0x00, 0xde, 0xef, 0x12, 0x1f, 0x1e, 0x76,
        0x42, 0x6a, 0x00, 0x66, 0x5e, 0x5c, 0x44, 0x79,
        0x67, 0x43, 0x22, 0xd4, 0xf7, 0x5e, 0xda, 0xdd,
        0x46, 0xde, 0xbd, 0x5c, 0xd9, 0x92, 0xf6, 0xed,
        // Y.c1 (imaginary)
        0x09, 0x06, 0x89, 0xd0, 0x58, 0x5f, 0xf0, 0x75,
        0xec, 0x9e, 0x99, 0xad, 0x69, 0x0c, 0x33, 0x95,
        0xbc, 0x4b, 0x31, 0x33, 0x70, 0xb3, 0x8e, 0xf3,
        0x55, 0xac, 0xda, 0xdc, 0xd1, 0x22, 0x97, 0x5b,
        // Y.c0 (real)
        0x12, 0xc8, 0x5e, 0xa5, 0xdb, 0x8c, 0x6d, 0xeb,
        0x4a, 0xab, 0x71, 0x80, 0x8d, 0xcb, 0x40, 0x8f,
        0xe3, 0xd1, 0xe7, 0x69, 0x0c, 0x43, 0xd3, 0x7b,
        0x4c, 0xe6, 0xcc, 0x01, 0x66, 0xfa, 0x7d, 0xaa,
    ];

    fn create_test_vk(env: &Env) -> VerificationKey {
        let g1 = BytesN::from_array(env, &G1_GENERATOR);
        let g2 = BytesN::from_array(env, &G2_GENERATOR);

        let mut ic = Vec::new(env);
        // IC[0] for constant term + IC[1..n] for public inputs
        // For testing, we'll have 6 IC points (5 public inputs)
        for _ in 0..6 {
            ic.push_back(g1.clone());
        }

        VerificationKey {
            alpha: g1.clone(),
            beta: g2.clone(),
            gamma: g2.clone(),
            delta: g2.clone(),
            ic,
        }
    }

    fn setup_contract(env: &Env) -> (Address, Address, ZkL2SettlementClient<'_>) {
        let admin = Address::generate(env);
        let bridge = Address::generate(env);
        let contract_id = env.register(ZkL2Settlement, ());
        let client = ZkL2SettlementClient::new(env, &contract_id);

        let initial_root = BytesN::from_array(env, &[0u8; 32]);
        let vk = create_test_vk(env);

        env.mock_all_auths();
        client.initialize(&admin, &bridge, &initial_root, &vk);

        (admin, bridge, client)
    }

    #[test]
    fn test_initialization() {
        let env = Env::default();
        let (admin, bridge, client) = setup_contract(&env);

        let state_root = client.get_state_root();
        assert_eq!(state_root, BytesN::from_array(&env, &[0u8; 32]));

        let batch_seq = client.get_batch_sequence();
        assert_eq!(batch_seq, 0);
    }

    #[test]
    fn test_double_initialization_fails() {
        let env = Env::default();
        let (admin, bridge, client) = setup_contract(&env);

        let new_root = BytesN::from_array(&env, &[1u8; 32]);
        let vk = create_test_vk(&env);

        // Second initialization should fail
        let result = client.try_initialize(&admin, &bridge, &new_root, &vk);
        assert!(result.is_err());
    }

    #[test]
    fn test_state_queries() {
        let env = Env::default();
        let (_admin, _bridge, client) = setup_contract(&env);

        // Initial state
        assert_eq!(client.get_batch_sequence(), 0);
        assert_eq!(client.get_total_deposits(), 0);
        assert_eq!(client.get_total_withdrawals(), 0);

        let state_root = client.get_state_root();
        assert_eq!(state_root, BytesN::from_array(&env, &[0u8; 32]));

        let nullifier_root = client.get_nullifier_root();
        assert_eq!(nullifier_root, BytesN::from_array(&env, &[0u8; 32]));
    }

    #[test]
    fn test_withdrawal_not_found() {
        let env = Env::default();
        let (_admin, _bridge, client) = setup_contract(&env);

        let nullifier = BytesN::from_array(&env, &[42u8; 32]);
        assert!(!client.has_withdrawal(&nullifier));
        assert!(client.get_withdrawal(&nullifier).is_none());
    }

    #[test]
    fn test_pause_unpause() {
        let env = Env::default();
        env.mock_all_auths();
        let (_admin, _bridge, client) = setup_contract(&env);

        // Pause
        client.set_paused(&true);

        // Unpause
        client.set_paused(&false);
    }

    #[test]
    fn test_g1_negation() {
        let env = Env::default();

        // Test point: (1, 2)
        let point = BytesN::from_array(&env, &G1_GENERATOR);
        let negated = ZkL2Settlement::negate_g1(&env, &point);

        let neg_bytes = negated.to_array();

        // X should be unchanged
        assert_eq!(&neg_bytes[0..32], &G1_GENERATOR[0..32]);

        // Y should be P - 2
        // P - 2 = P - 2 (mod P)
        let expected_y = ZkL2Settlement::mod_sub(&BN254_P, &G1_GENERATOR[32..64].try_into().unwrap());
        assert_eq!(&neg_bytes[32..64], &expected_y);
    }

    #[test]
    fn test_hash_commitments_empty() {
        let env = Env::default();
        let commitments: Vec<BytesN<32>> = Vec::new(&env);

        let hash = ZkL2Settlement::hash_commitments(&env, &commitments);
        assert_eq!(hash, BytesN::from_array(&env, &[0u8; 32]));
    }

    #[test]
    fn test_hash_commitments_single() {
        let env = Env::default();
        let mut commitments: Vec<BytesN<32>> = Vec::new(&env);
        commitments.push_back(BytesN::from_array(&env, &[1u8; 32]));

        let hash = ZkL2Settlement::hash_commitments(&env, &commitments);
        // Should be non-zero
        assert_ne!(hash, BytesN::from_array(&env, &[0u8; 32]));
    }

    #[test]
    fn test_admin_update() {
        let env = Env::default();
        env.mock_all_auths();
        let (_admin, _bridge, client) = setup_contract(&env);

        let new_admin = Address::generate(&env);
        client.update_admin(&new_admin);
    }

    #[test]
    fn test_bridge_update() {
        let env = Env::default();
        env.mock_all_auths();
        let (_admin, _bridge, client) = setup_contract(&env);

        let new_bridge = Address::generate(&env);
        client.update_bridge(&new_bridge);
    }

    #[test]
    fn test_extend_ttl() {
        let env = Env::default();
        let (_admin, _bridge, client) = setup_contract(&env);

        // Should not panic
        client.extend_ttl();
        client.extend_vk_ttl();
    }
}
