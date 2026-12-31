//! The D128 prompt route must not reinterpret a packed cache as BF16.

use super::*;

#[test]
fn d128_boundary_requires_a_prompt_and_dense_cache() {
    assert!(!d128_prefill_eligible(1, 128, KvFormat::Bf16, || true));
    assert!(d128_prefill_eligible(2, 128, KvFormat::Bf16, || true));
    assert!(!d128_prefill_eligible(2, 128, KvFormat::Bf16, || false));
    for d in [127, 129, 256] {
        assert!(!d128_prefill_eligible(2, d, KvFormat::Bf16, || true));
    }
    for format in [KvFormat::Q4, KvFormat::Q8, KvFormat::Nvfp4, KvFormat::Nvfp4H] {
        assert!(!d128_prefill_eligible(2, 128, format, || true));
    }
}
