//! Targeted dispatch tests for [`GraphState`] position, capacity,
//! truncation, and rollback helpers.

use super::*;
use crate::graph_ir::glimmer_exec::GlimmerGraphState;
use crate::graph_ir::glm53_exec::Glm53GraphState;
use crate::graph_ir::state::{LayerStatePlan, UnifiedState};
use crate::kernels::attention::KvFormat;

#[test]
fn graph_state_glimmer_cursor_and_rollback_preserve_verified_end() -> Result<()> {
    let ctx = MetalContext::new()?;
    let plans =
        [LayerStatePlan::LinearKv { kv_heads: 1, head_dim: 4, format: KvFormat::Bf16 }];
    let core = UnifiedState::new(&ctx, &plans, 8, 16, false)?;
    let mut state = GraphState {
        inner: GraphStateInner::Glimmer(Box::new(GlimmerGraphState::from_core(core))),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 8);

    state.advance(6);
    assert_eq!(state.pos(), 6);

    state.truncate(10);
    assert_eq!(state.pos(), 6);
    state.truncate(5);
    assert_eq!(state.pos(), 5);
    let end_after_truncate = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert!(end_after_truncate > 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);

    state.rollback(2)?;
    assert_eq!(state.pos(), 2);
    let end_after_rollback = match &state.inner {
        GraphStateInner::Glimmer(s) => s.core.verified_end(),
        _ => unreachable!(),
    };
    assert_eq!(end_after_rollback - 2, end_after_truncate - 5);
    Ok(())
}

#[test]
fn graph_state_glm53_cursor_and_rollback() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut state = GraphState {
        inner: GraphStateInner::Glm53(Box::new(Glm53GraphState::empty_for_test(
            &ctx, 12,
        )?)),
    };

    assert_eq!(state.pos(), 0);
    assert_eq!(state.capacity(), 12);

    state.advance(7);
    assert_eq!(state.pos(), 7);

    state.truncate(9);
    assert_eq!(state.pos(), 7);
    state.truncate(5);
    assert_eq!(state.pos(), 5);

    let err = state.rollback(6).expect_err("rollback past pos must fail");
    assert_eq!(err.to_string(), "cannot rollback from 5 to 6");
    assert_eq!(state.pos(), 5);

    state.rollback(5)?;
    assert_eq!(state.pos(), 5);
    state.rollback(3)?;
    assert_eq!(state.pos(), 3);
    Ok(())
}

#[test]
fn unified_state_ensure_capacity_caps_step_and_preserves_prefix() -> Result<()> {
    let ctx = MetalContext::new()?;
    let plans = [
        LayerStatePlan::RowMajorKv { k_dim: 16, v_dim: 16, dtype: DType::F16 },
        LayerStatePlan::RowMajorKv { k_dim: 288, v_dim: 288, dtype: DType::I8 },
    ];
    let mut state = UnifiedState::new(&ctx, &plans, 16, 65_536, false)?;
    let prefix = 12usize;
    let mut expected = Vec::new();
    for (idx, plan) in plans.iter().enumerate() {
        let (k, v) = state.row_major_kv(idx)?;
        let row_bytes = match *plan {
            LayerStatePlan::RowMajorKv { k_dim, dtype, .. } => k_dim * dtype.size(),
            _ => unreachable!(),
        };
        let k_bytes: Vec<u8> = (0..prefix * row_bytes)
            .map(|i| ((i * 37 + idx * 11 + 3) & 0xff) as u8)
            .collect();
        let v_bytes: Vec<u8> = (0..prefix * row_bytes)
            .map(|i| ((i * 53 + idx * 17 + 9) & 0xff) as u8)
            .collect();
        k.view(0, &[prefix, k.shape()[1]])?.write_bytes(&k_bytes)?;
        v.view(0, &[prefix, v.shape()[1]])?.write_bytes(&v_bytes)?;
        expected.push((k_bytes, v_bytes));
    }
    state.advance(prefix);

    // Jump to 16,384, then cross 16K (+16,384 -> 32,768), then cross 32K (+16,384 -> 49,152,
    // verifying MAX_KV_GROW_STEP prevents doubling to 65,536).
    state.ensure_capacity(&ctx, 16_384)?;
    assert_eq!(state.capacity(), 16_384);
    state.ensure_capacity(&ctx, 16_385)?;
    assert_eq!(state.capacity(), 32_768);
    state.ensure_capacity(&ctx, 32_769)?;
    assert_eq!(state.capacity(), 49_152);

    for (idx, (want_k, want_v)) in expected.iter().enumerate() {
        let (k, v) = state.row_major_kv(idx)?;
        assert_eq!(k.shape()[0], 49_152);
        assert_eq!(v.shape()[0], 49_152);
        assert_eq!(&k.raw_bytes()[..want_k.len()], want_k.as_slice());
        assert_eq!(&v.raw_bytes()[..want_v.len()], want_v.as_slice());
    }

    // Verify LinearKv (head-major) also caps growth past 16K and preserves every head's prefix.
    let lin_plans =
        [LayerStatePlan::LinearKv { kv_heads: 2, head_dim: 8, format: KvFormat::Bf16 }];
    let mut lin = UnifiedState::new(&ctx, &lin_plans, 16, 65_536, false)?;
    let row_bytes = 8 * DType::BF16.size();
    let mut want_lin_k = vec![vec![0u8; prefix * row_bytes]; 2];
    let mut want_lin_v = vec![vec![0u8; prefix * row_bytes]; 2];
    {
        let crate::graph_ir::state::LayerStateSlot::LinearKv { k, v, .. } =
            lin.resolve_slot(0)
        else {
            unreachable!();
        };
        let kt = k.tensors().next().unwrap();
        let vt = v.tensors().next().unwrap();
        let cap = kt.shape()[1];
        for h in 0..2 {
            for i in 0..prefix * row_bytes {
                want_lin_k[h][i] = ((i * 29 + h * 41 + 5) & 0xff) as u8;
                want_lin_v[h][i] = ((i * 61 + h * 19 + 7) & 0xff) as u8;
            }
            kt.view(h * cap * 8, &[prefix, 8])?.write_bytes(&want_lin_k[h])?;
            vt.view(h * cap * 8, &[prefix, 8])?.write_bytes(&want_lin_v[h])?;
        }
    }
    lin.advance(prefix);
    lin.ensure_capacity(&ctx, 16_384)?;
    assert_eq!(lin.capacity(), 16_384);
    lin.ensure_capacity(&ctx, 16_385)?;
    assert_eq!(lin.capacity(), 32_768);
    lin.ensure_capacity(&ctx, 32_769)?;
    assert_eq!(lin.capacity(), 49_152);
    let crate::graph_ir::state::LayerStateSlot::LinearKv { k, v, .. } =
        lin.resolve_slot(0)
    else {
        unreachable!();
    };
    let kt = k.tensors().next().unwrap();
    let vt = v.tensors().next().unwrap();
    assert_eq!(kt.shape(), &[2, 49_152, 8]);
    let stride = 49_152 * row_bytes;
    for h in 0..2 {
        assert_eq!(
            &kt.raw_bytes()[h * stride..h * stride + prefix * row_bytes],
            want_lin_k[h].as_slice()
        );
        assert_eq!(
            &vt.raw_bytes()[h * stride..h * stride + prefix * row_bytes],
            want_lin_v[h].as_slice()
        );
    }
    Ok(())
}
