use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{assert_close, mamba2 as cpu_mamba2, round_bf16};

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("pass");
    f(&pass);
    pass.commit_wait().expect("commit");
}

fn uniform(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

/// conv, scan and gated norm against the CPU reference over two calls
/// (a 7-token prompt, then one token), so the conv window and the state
/// carry across calls; Nemotron-H's ratios at smaller sizes.
#[test]
fn mamba2_mixer_matches_cpu_across_calls() {
    let dims = ScanDims { heads: 8, head_dim: 16, groups: 2, state: 64 };
    check_mamba2_mixer(dims, 4, &[7, 1], 3505);
}

/// Prefill-sized calls: Nemotron-H's head dim and state (the staged scan's
/// blocks of 16 tokens, a chunk ending mid-block), a call shorter than the
/// conv window (its window keeps old entries), then decode; and a head dim
/// that is not a multiple of 32 (the unstaged scan).
#[test]
fn mamba2_mixer_matches_cpu_on_long_and_short_chunks() {
    let dims = ScanDims { heads: 4, head_dim: 64, groups: 2, state: 128 };
    check_mamba2_mixer(dims, 4, &[150, 2, 37, 1], 2688);
    // The staged scan's longest blocks (64 tokens of a 32-entry state).
    let small = ScanDims { heads: 2, head_dim: 32, groups: 1, state: 32 };
    check_mamba2_mixer(small, 4, &[100, 3], 128);
    let odd = ScanDims { heads: 4, head_dim: 12, groups: 2, state: 32 };
    check_mamba2_mixer(odd, 4, &[70, 1], 1856);
}

fn check_mamba2_mixer(dims: ScanDims, k: usize, calls: &[usize], seed: u64) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(seed);
    let inner = dims.inner();
    let conv_dim = dims.conv_dim();
    let stride = inner + conv_dim + dims.heads;
    let conv_w = uniform(&mut rng, conv_dim * k, -0.5, 0.5);
    let conv_b = uniform(&mut rng, conv_dim, -0.2, 0.2);
    let a: Vec<f32> = (0..dims.heads).map(|h| -((h + 1) as f32) * 0.5).collect();
    let d = uniform(&mut rng, dims.heads, 0.5, 1.5);
    let dt_bias = uniform(&mut rng, dims.heads, -3.0, 0.0);
    let norm_w = uniform(&mut rng, inner, 0.5, 1.5);
    let t = |v: &[f32]| Tensor::from_f32(&ctx, v, &[v.len()]).unwrap();
    let (tw, tb, ta, td, tdt, tn) =
        (t(&conv_w), t(&conv_b), t(&a), t(&d), t(&dt_bias), t(&norm_w));
    let mut win = vec![0f32; conv_dim * (k - 1)];
    let mut state = vec![0f32; inner * dims.state];
    let twin = t(&win);
    let tstate = t(&state);
    let eps = 1e-5;
    for &m in calls {
        let proj = round_bf16(&uniform(&mut rng, m * stride, -1.0, 1.0));
        let tproj = Tensor::from_f32_as_bf16(&ctx, &proj, &[m * stride]).unwrap();
        let xbc = Tensor::zeros(&ctx, &[m * conv_dim], DType::F32).unwrap();
        let y = Tensor::zeros(&ctx, &[m * inner], DType::F32).unwrap();
        let out = Tensor::zeros(&ctx, &[m * inner], DType::BF16).unwrap();
        run(&ctx, |p| {
            conv(&ctx, p, &tproj, stride, inner, &tw, &tb, &twin, &xbc, m, conv_dim, k)
                .unwrap();
            p.memory_barrier().unwrap();
            scan(
                &ctx,
                p,
                dims,
                &xbc,
                &tproj,
                stride,
                inner + conv_dim,
                &ta,
                &td,
                &tdt,
                &tstate,
                &y,
                m,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            gated_norm(
                &ctx,
                p,
                &y,
                &tproj,
                stride,
                &tn,
                &out,
                m,
                inner,
                inner / dims.groups,
                eps,
            )
            .unwrap();
        });
        let (exbc, ey, eout) = cpu_mamba2(
            &proj,
            stride,
            &conv_w,
            &conv_b,
            &mut win,
            &a,
            &d,
            &dt_bias,
            &norm_w,
            &mut state,
            m,
            (dims.heads, dims.head_dim, dims.groups, dims.state, k),
            eps,
        );
        assert_close(&xbc.to_f32().unwrap(), &exbc, 1e-5, 1e-4);
        assert_close(&y.to_f32().unwrap(), &ey, 1e-4, 1e-3);
        assert_close(&out.to_f32().unwrap(), &eout, 1e-3, 8e-3);
        assert_close(&twin.to_f32().unwrap(), &win, 0.0, 0.0);
        assert_close(&tstate.to_f32().unwrap(), &state, 1e-4, 1e-3);
    }
}

/// The router picks the CPU's experts in the CPU's order (including exact
/// ties, which go to the lower id) with the CPU's weights.
#[test]
fn sigmoid_router_matches_host() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(128);
    let (m, e, k) = (4usize, 128usize, 6usize);
    let mut logits = uniform(&mut rng, m * e, -4.0, 4.0);
    // Row 3: every logit equal, so the selection is decided by ties alone.
    logits[3 * e..].fill(0.25);
    let mut bias = uniform(&mut rng, e, -0.05, 0.05);
    bias[100..].fill(0.0);
    let tl = Tensor::from_f32(&ctx, &logits, &[m * e]).unwrap();
    let tb = Tensor::from_f32(&ctx, &bias, &[e]).unwrap();
    let idx = Tensor::zeros(&ctx, &[m * k], DType::U32).unwrap();
    let w = Tensor::zeros(&ctx, &[m * k], DType::F32).unwrap();
    for norm in [true, false] {
        run(&ctx, |p| {
            sigmoid_router_topk(&ctx, p, &tl, &tb, &idx, &w, m, e, k, norm, 2.5)
                .unwrap()
        });
        let gi = idx.to_u32().unwrap();
        let gw = w.to_f32().unwrap();
        for r in 0..m {
            let (ei, ew) =
                sigmoid_route_host(&logits[r * e..(r + 1) * e], &bias, k, norm, 2.5);
            assert_eq!(&gi[r * k..(r + 1) * k], ei.as_slice(), "row {r} norm {norm}");
            assert_close(&gw[r * k..(r + 1) * k], &ew, 1e-6, 1e-5);
        }
    }
}

/// Wall time of the scan at Nemotron-H's geometry over a 2048-token chunk
/// (`--ignored --nocapture`; `LILY_MAMBA2_STAGED=0` for the unstaged one).
#[test]
#[ignore = "timing"]
fn mamba2_scan_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(64);
    let dims = ScanDims { heads: 64, head_dim: 64, groups: 8, state: 128 };
    let m = 2048usize;
    let inner = dims.inner();
    let conv_dim = dims.conv_dim();
    let stride = inner + conv_dim + dims.heads;
    let t = |v: &[f32]| Tensor::from_f32(&ctx, v, &[v.len()]).unwrap();
    let a: Vec<f32> = (0..dims.heads).map(|h| -((h + 1) as f32) * 0.05).collect();
    let (ta, td, tdt) = (
        t(&a),
        t(&uniform(&mut rng, dims.heads, 0.5, 1.5)),
        t(&uniform(&mut rng, dims.heads, -3.0, 0.0)),
    );
    let tstate = Tensor::zeros(&ctx, &[inner * dims.state], DType::F32).unwrap();
    let proj = uniform(&mut rng, m * stride, -1.0, 1.0);
    let tproj = Tensor::from_f32_as_bf16(&ctx, &proj, &[m * stride]).unwrap();
    let xbc = t(&uniform(&mut rng, m * conv_dim, -1.0, 1.0));
    let y = Tensor::zeros(&ctx, &[m * inner], DType::F32).unwrap();
    let go = || {
        run(&ctx, |p| {
            for _ in 0..10 {
                scan(
                    &ctx,
                    p,
                    dims,
                    &xbc,
                    &tproj,
                    stride,
                    inner + conv_dim,
                    &ta,
                    &td,
                    &tdt,
                    &tstate,
                    &y,
                    m,
                )
                .unwrap();
                p.memory_barrier().unwrap();
            }
        })
    };
    go();
    let start = std::time::Instant::now();
    go();
    eprintln!(
        "mamba2 scan, 2048 tokens: {:.3} ms",
        start.elapsed().as_secs_f64() * 100.0
    );
}
