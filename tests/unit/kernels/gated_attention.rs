//! Reduction boundaries matter both for scratch indexing and for replaying
//! a verified row with the same accumulation order during single-row decode.

use super::*;

#[test]
fn aligned_grids_count_only_live_partials() {
    for keys in
        [1, 16, 17, 127, 128, 129, 511, 512, 513, 2048, 2049, 4096, 4097, 1 << 20]
    {
        for groups in [1, 8, 31, 32, 128] {
            let (chunks, span) = split_grid(keys, groups);
            assert!(span.is_multiple_of(16));
            assert!((1..=ATTN_SPLIT_MAX_CHUNKS).contains(&chunks));
            assert!((chunks - 1) * span < keys && keys <= chunks * span);
        }
    }
    assert_eq!(split_grid(128, 31), (8, 16));
    assert_eq!(split_grid(128, 32), (1, 128));
    assert_eq!(aligned_split_grid::<64>(129, 4), (3, 64));
}

#[test]
fn a_verify_run_cannot_cross_a_decode_reduction_boundary() {
    // Four packed rows would select one workgroup per query at 128 keys,
    // but the individual queries need eight chunks each.
    assert_eq!(glimmer::run_width(124, 4, 0, false), 1);
    assert_eq!(glimmer::run_width(511, 2, 0, false), 1);
    assert_eq!(glimmer::run_width(511, 2, 512, false), 2);
    assert_eq!(attn_mu_split_global_key(16383, true), (512, true));
    assert_eq!(attn_mu_split_global_key(16384, true), (512, false));
}

/// Milliseconds of the 8x8 attention over 64 rows of a prompt behind `LILY_KEYS`
/// tokens, and how far it is from the kernel for a few rows.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing"]
fn glimmer_prompt_attention_timing() {
    const N: usize = 16;
    use rand::rngs::StdRng;
    use rand::{Rng as _, SeedableRng as _};
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(1);
    let keys = std::env::var("LILY_KEYS").unwrap_or("2048,8192,32768".into());
    let m = std::env::var("LILY_ROWS").map_or(64, |m| m.parse().expect("rows"));
    // The kernel for a few rows in place of the one for prompts.
    let prompt = std::env::var_os("LILY_FEW").is_none();
    let mut rows = |n: usize, scale: f32| {
        let x: Vec<f32> =
            (0..n).map(|_| scale * (rng.gen_range(-0.5f32..0.5))).collect();
        Tensor::from_f32(&ctx, &x, &[n]).expect("rows")
    };
    let (q, gate) = (rows(m * 4096, 8.0), rows(m * 4096, 4.0));
    for n in keys.split(',').map(|n| n.parse::<usize>().expect("keys")) {
        let slots = n + m;
        let mut noise = StdRng::seed_from_u64(2);
        let mut cache = |scale: f32| {
            let x: Vec<u16> = (0..slots * 256)
                .map(|_| {
                    half::f16::from_f32(scale * (noise.gen_range(-0.5f32..0.5)))
                        .to_bits()
                })
                .collect();
            let x = bytemuck::cast_slice(&x);
            Tensor::from_bytes(&ctx, x, &[slots, 256], DType::F16).expect("cache")
        };
        let (k, v) = (cache(3.0), cache(2.0));
        let out = || Tensor::zeros(&ctx, &[m * 4096], DType::F32).expect("out");
        let (a, b) = (out(), out());
        let spare = glimmer::part_scratch(m, 32);
        let spare = Tensor::zeros(&ctx, &[spare], DType::F32).expect("spare");
        let mut line = format!("{n:6} keys");
        for window in [0, 2048] {
            let run = |to: &Tensor, prompt: bool| {
                let p = ctx.begin_concurrent().expect("pass");
                for _ in 0..N {
                    glimmer::attention(
                        &ctx, &p, &q, &k, &v, &gate, to, &spare, &spare, m, n, window,
                        prompt,
                    )
                    .expect("attention");
                    p.memory_barrier().expect("barrier");
                }
                let began = std::time::Instant::now();
                p.commit_wait().expect("run");
                began.elapsed().as_secs_f64() / N as f64
            };
            run(&a, !prompt);
            let best = (0..5).map(|_| run(&b, prompt)).fold(f64::MAX, f64::min);
            let (a, b) = (a.to_f32().expect("a"), b.to_f32().expect("b"));
            let far = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let top = a.iter().map(|a| a.abs()).fold(0.0, f32::max);
            let macs = (m * 32 * 256 * if window == 0 { n } else { window }) as f64;
            line += &format!(
                " | window {window:4}: {:7.3} ms, {:4.0} GMAC/s, off by {far:.1e} of {top:.2}",
                best * 1e3,
                macs / best / 1e9
            );
        }
        eprintln!("{line}");
    }
}
