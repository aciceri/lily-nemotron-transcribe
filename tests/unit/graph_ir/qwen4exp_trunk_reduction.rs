//! Which trunk weights take the `Cm8F32` GEMVs.

use super::*;

/// Only the parts the `Cm8F32` GEMVs read change their reduction, and a clone
/// taken before (the draft head) keeps its own.
#[test]
fn cm8_reduction_tags_only_the_k_quant_parts() {
    let ctx = MetalContext::new().expect("GPU context");
    let part = |ty: GgmlType| {
        let raw = vec![0u8; ty.row_bytes(256).unwrap()];
        QWeight::from_bytes(&ctx, &raw, ty, 256, 1).unwrap()
    };
    let trunk = GgufLinear {
        parts: [GgmlType::Q5K, GgmlType::Q8_0, GgmlType::Q6K, GgmlType::Q4K]
            .map(part)
            .to_vec(),
    };
    let draft = trunk.clone();
    let mut trunk = LinearWeights::Gguf(trunk);
    assert!(set_reduction(&mut trunk, GemvReduction::Cm8F32));
    let of = |g: &GgufLinear| g.parts.iter().map(|p| p.reduction).collect::<Vec<_>>();
    use GemvReduction::{Cm8F32, Standard};
    assert_eq!(of(trunk.gguf().unwrap()), [Cm8F32, Standard, Cm8F32, Standard]);
    assert_eq!(of(&draft), [Standard; 4]);
    // A trunk without such parts keeps its row invariance.
    let mut q8 = LinearWeights::Gguf(GgufLinear { parts: vec![part(GgmlType::Q8_0)] });
    assert!(!set_reduction(&mut q8, Cm8F32));
}
