// Shared declarative Phi seq4 attention geometry contract.
// Keep numeric constants in sync with transformer/phi_execution_policy.rs.
// validation/check_phi_attention_contract.py verifies both copies and the
// host/shader predicates that consume them.
const uint PHI_ATTENTION_QUERY_SEQ_LEN = 4u;
const uint PHI_ATTENTION_KEY_VALUE_SEQ_LEN = 4u;
const uint PHI_ATTENTION_NUM_HEADS = 2u;
const uint PHI_ATTENTION_NUM_KEY_VALUE_HEADS = 1u;
const uint PHI_ATTENTION_QUERY_HIDDEN_SIZE = 16u;
const uint PHI_ATTENTION_VALUE_HIDDEN_SIZE = 8u;
const uint PHI_ATTENTION_SCALE_BITS = 0x3eb504f3u;
const uint PHI_ATTENTION_CAUSAL = 1u;
const uint PHI_ATTENTION_WINDOW_SIZE = 0u;
const uint PHI_ATTENTION_UNFUSED_QK = 0u;
