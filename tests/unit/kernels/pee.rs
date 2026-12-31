//! The Nemotron Transcribe encoder kernels against f32 CPU references, on
//! inputs rounded only where the corresponding kernel reads F16.

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;

fn ctx() -> MetalContext {
    MetalContext::new().expect("vulkan context")
}

fn rand_vec(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(-scale..scale)).collect()
}

fn round16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

fn up16(ctx: &MetalContext, v: &[f32]) -> Tensor {
    let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&h), &[v.len()], DType::F16)
        .expect("f16 upload")
}

fn up32(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_f32(ctx, v, &[v.len()]).expect("f32 upload")
}

fn cpu_act(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Gelu => 0.5 * v * (1.0 + libm_erf(v / std::f32::consts::SQRT_2)),
        Act::Relu => v.max(0.0),
        Act::Sigmoid => 1.0 / (1.0 + (-v).exp()),
    }
}

/// erf in f64 (Taylor near 0, continued fraction tail), for the GELU reference.
fn libm_erf(x: f32) -> f32 {
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    // Numerical Recipes erfc, |error| < 1.2e-7.
    let y = t
        * (-x * x - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23
                                            + t * 0.170_872_77)))))))))
            .exp();
    (if x >= 0.0 { 1.0 - y } else { y - 1.0 }) as f32
}

#[allow(clippy::too_many_arguments)]
fn check_gemm(
    ctx: &MetalContext,
    s: GemmShape,
    act: Act,
    bias: bool,
    accumulate: bool,
    out16: bool,
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let a_len = (s.batches - 1) * s.a_batch + (s.m - 1) * s.lda + s.k;
    let b_len = (s.batches - 1) * s.b_batch + (s.n - 1) * s.ldb + s.k;
    let c_len = (s.batches - 1) * s.c_batch + (s.m - 1) * s.ldc + s.n;
    let a = round16(&rand_vec(&mut rng, a_len, 1.0));
    let b = round16(&rand_vec(&mut rng, b_len, 0.2));
    let bias_v = rand_vec(&mut rng, s.n, 0.5);
    let c0 = rand_vec(&mut rng, c_len, 1.0);
    let alpha = 0.75f32;
    let mut expect = c0.clone();
    for z in 0..s.batches {
        for m in 0..s.m {
            for n in 0..s.n {
                let mut acc = 0f64;
                for k in 0..s.k {
                    acc += f64::from(a[z * s.a_batch + m * s.lda + k])
                        * f64::from(b[z * s.b_batch + n * s.ldb + k]);
                }
                let mut v = alpha * acc as f32;
                if bias {
                    v += bias_v[n];
                }
                v = cpu_act(v, act);
                let at = z * s.c_batch + m * s.ldc + n;
                if accumulate {
                    v += c0[at];
                }
                expect[at] = if out16 { f16::from_f32(v).to_f32() } else { v };
            }
        }
    }
    let ta = up16(ctx, &a);
    let tb = up16(ctx, &b);
    let tbias = up32(ctx, &bias_v);
    let tc = if out16 { up16(ctx, &c0) } else { up32(ctx, &c0) };
    let pass = ctx.begin().expect("pass");
    let e = Epilogue { alpha, bias: bias.then_some(&tbias), act, accumulate };
    gemm_f16(ctx, &pass, &ta, &tb, &tc, s, e).expect("gemm");
    pass.commit_wait().expect("commit");
    let got = tc.to_f32().expect("read");
    if out16 {
        // Untouched padding keeps its f16-rounded start value.
        let exp16: Vec<f32> =
            expect.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        cpu_ref::assert_close(&got, &exp16, 4e-3, 4e-3);
    } else {
        cpu_ref::assert_close(&got, &expect, 2e-3, 1e-3);
    }
}

#[test]
fn pee_gemm_matches_cpu() {
    let ctx = ctx();
    // Edges in M and N, the 16-deep K tail (80 = 64 + 16), K = 16 alone.
    for (i, &(m, n, k)) in [
        (1, 8, 64),
        (70, 130, 80),
        (64, 64, 192),
        (33, 200, 16),
        (129, 72, 576),
        (5, 2688, 128),
    ]
    .iter()
    .enumerate()
    {
        check_gemm(
            &ctx,
            GemmShape::linear(m, n, k),
            Act::None,
            false,
            false,
            false,
            10 + i as u64,
        );
    }
    let s = GemmShape::linear(77, 96, 128);
    check_gemm(&ctx, s, Act::Gelu, true, false, true, 30);
    check_gemm(&ctx, s, Act::Relu, true, false, true, 31);
    check_gemm(&ctx, s, Act::Sigmoid, true, false, false, 32);
    check_gemm(&ctx, s, Act::None, true, true, false, 33);
    // Batched with strides, as the attention products (heads of 80).
    let s = GemmShape {
        m: 45,
        n: 50,
        k: 80,
        lda: 80,
        ldb: 80,
        ldc: 64,
        batches: 3,
        a_batch: 45 * 80,
        b_batch: 50 * 80,
        c_batch: 45 * 64,
    };
    check_gemm(&ctx, s, Act::None, false, false, false, 40);
    // Output into a column slice of a wider row (merged heads).
    let s = GemmShape {
        m: 40,
        n: 64,
        k: 128,
        lda: 128,
        ldb: 128,
        ldc: 192,
        batches: 3,
        a_batch: 40 * 128,
        b_batch: 64 * 128,
        c_batch: 64,
    };
    check_gemm(&ctx, s, Act::None, false, false, true, 41);
}

#[test]
fn pee_mixed_attention_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(42);
    // Exact lengths of a first, middle and final window. Neither padded
    // columns nor a partial matrix tile should leak into the next head.
    for m in [550usize, 600, 188] {
        let (h, k, ld) = (2, 128, m.next_multiple_of(64));
        let a = rand_vec(&mut rng, h * m * k, 1.0);
        let b = round16(&rand_vec(&mut rng, h * m * k, 1.0));
        let ta = up32(&ctx, &a);
        let tb = up16(&ctx, &b);
        let tc = Tensor::zeros(&ctx, &[h * m * ld], DType::F32).expect("scores");
        let s = GemmShape {
            m,
            n: m,
            k,
            lda: k,
            ldb: k,
            ldc: ld,
            batches: h,
            a_batch: m * k,
            b_batch: m * k,
            c_batch: m * ld,
        };
        let pass = ctx.begin().expect("pass");
        gemm_f16(&ctx, &pass, &ta, &tb, &tc, s, Epilogue::default()).expect("mixed");
        pass.commit_wait().expect("commit");
        let got = tc.to_f32().expect("scores");
        for z in 0..h {
            for i in [0, 63, 64, m - 1] {
                let row = &a[(z * m + i) * k..][..k];
                let expected: Vec<f32> = b[z * m * k..][..m * k]
                    .chunks_exact(k)
                    .map(|key| {
                        row.iter()
                            .zip(key)
                            .map(|(&x, &y)| f64::from(x) * f64::from(y))
                            .sum::<f64>() as f32
                    })
                    .collect();
                let actual = &got[(z * m + i) * ld..][..ld];
                cpu_ref::assert_close(&actual[..m], &expected, 1e-5, 2e-6);
                assert!(actual[m..].iter().all(|&x| x == 0.0));
            }
        }
    }
}

#[test]
fn pee_gemm_reference_kernel_matches_cpu() {
    // The fallback for GPUs without matrix units, dispatched directly.
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(5);
    let a = round16(&rand_vec(&mut rng, 21 * 80, 1.0));
    let b = round16(&rand_vec(&mut rng, 37 * 80, 1.0));
    let ta = up16(&ctx, &a);
    let tb = up16(&ctx, &b);
    let tc = Tensor::zeros(&ctx, &[21 * 37], DType::F32).expect("c");
    let p = ctx.pipeline("pee_gemm_f16_ref", SOURCE, MslVersion::V3_1).expect("kernel");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &p,
        &[ta.binding(), tb.binding(), tc.binding(), tc.binding()],
        &[
            Param::U32(21),
            Param::U32(37),
            Param::U32(80),
            Param::U32(80),
            Param::U32(80),
            Param::U32(37),
            Param::U32(0),
            Param::U32(0),
            Param::U32(0),
            Param::U32(0),
            Param::F32(1.0),
        ],
        Grid::Threads { grid: (37, 21, 1), threadgroup: (64, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    let expect = cpu_ref::gemm_nt(&a, &b, 21, 80, 37);
    cpu_ref::assert_close(&tc.to_f32().expect("read"), &expect, 1e-3, 1e-4);
}

fn cpu_layernorm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) * r * w + b).collect()
}

#[test]
fn pee_layernorm_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7);
    for &(rows, n, ld) in &[(5usize, 1280usize, 1300usize), (9, 8, 8), (3, 512, 512)] {
        let x = rand_vec(&mut rng, rows * ld, 2.0);
        let w = rand_vec(&mut rng, n, 1.5);
        let b = rand_vec(&mut rng, n, 0.5);
        let res = rand_vec(&mut rng, rows * n, 1.0);
        let (tx, tw, tb, tres) =
            (up32(&ctx, &x), up32(&ctx, &w), up32(&ctx, &b), up32(&ctx, &res));
        let o32 = Tensor::zeros(&ctx, &[rows * n], DType::F32).expect("o32");
        let o16 = Tensor::zeros(&ctx, &[rows * n], DType::F16).expect("o16");
        let r32 = Tensor::zeros(&ctx, &[rows * n], DType::F32).expect("r32");
        let pass = ctx.begin().expect("pass");
        let out = LnOut { f32: Some(&o32), f16: Some(&o16), residual: None, ld: n };
        layernorm(&ctx, &pass, &tx, &tw, &tb, rows, n, ld, 1e-5, out).expect("ln");
        let out =
            LnOut { f32: Some(&r32), f16: None, residual: Some((&tres, 0.1)), ld: n };
        layernorm(&ctx, &pass, &tx, &tw, &tb, rows, n, ld, 1e-5, out).expect("ln res");
        pass.commit_wait().expect("commit");
        let mut expect = Vec::new();
        for r in 0..rows {
            expect.extend(cpu_layernorm(&x[r * ld..r * ld + n], &w, &b, 1e-5));
        }
        cpu_ref::assert_close(&o32.to_f32().expect("o32"), &expect, 1e-5, 1e-5);
        cpu_ref::assert_close(
            &o16.to_f32().expect("o16"),
            &round16(&expect),
            2e-3,
            1e-3,
        );
        let with_res: Vec<f32> =
            expect.iter().zip(&res).map(|(y, r)| r + 0.1 * y).collect();
        cpu_ref::assert_close(&r32.to_f32().expect("r32"), &with_res, 1e-5, 1e-5);
    }
}

#[test]
fn pee_stack_mel_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(9);
    let (len, bins, sub) = (45usize, 128usize, 8usize);
    let mel = rand_vec(&mut rng, len * bins, 10.0);
    let mean = rand_vec(&mut rng, bins, 3.0);
    let inv: Vec<f32> = (0..bins).map(|_| rng.gen_range(0.1f32..2.0)).collect();
    let rows = len.div_ceil(sub);
    let (tm, tmean, tinv) = (up32(&ctx, &mel), up32(&ctx, &mean), up32(&ctx, &inv));
    let out = Tensor::zeros(&ctx, &[rows * bins * sub], DType::F16).expect("out");
    let wide = Tensor::zeros(&ctx, &[rows * bins * sub], DType::F32).expect("wide");
    let raw = Tensor::zeros(&ctx, &[rows * bins * sub], DType::F16).expect("raw");
    let pass = ctx.begin().expect("pass");
    stack_mel(&ctx, &pass, &tm, Some((&tmean, &tinv)), &out, len, bins, sub)
        .expect("stack");
    stack_mel(&ctx, &pass, &tm, Some((&tmean, &tinv)), &wide, len, bins, sub)
        .expect("stack f32");
    stack_mel(&ctx, &pass, &tm, None, &raw, len, bins, sub).expect("stack raw");
    pass.commit_wait().expect("commit");
    let mut expect = vec![0f32; rows * bins * sub];
    let mut expect_raw = vec![0f32; rows * bins * sub];
    for f in 0..len {
        for b in 0..bins {
            expect[f * bins + b] = (mel[f * bins + b] - mean[b]) * inv[b];
            expect_raw[f * bins + b] = mel[f * bins + b];
        }
    }
    cpu_ref::assert_close(&wide.to_f32().expect("wide"), &expect, 1e-6, 1e-6);
    cpu_ref::assert_close(&out.to_f32().expect("out"), &round16(&expect), 1e-2, 1e-3);
    cpu_ref::assert_close(
        &raw.to_f32().expect("raw"),
        &round16(&expect_raw),
        1e-2,
        1e-3,
    );
}

/// (cos, sin) of `pos * theta^i` with ggml's iterated f32 angles.
fn rope_table(positions: usize, rot: usize) -> Vec<f32> {
    let scale = 10000f32.powf(-2.0 / rot as f32);
    let mut out = Vec::new();
    for p in 0..positions {
        let mut theta = p as f32;
        for _ in 0..rot / 2 {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= scale;
        }
    }
    out
}

#[test]
fn pee_qkv_rope_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(11);
    for &(t, h, dk, rot, norm) in
        &[(37usize, 3usize, 80usize, 40usize, true), (20, 2, 64, 64, false)]
    {
        let ldv = t.div_ceil(64) * 64;
        let d = h * dk;
        let qkv = rand_vec(&mut rng, t * 3 * d, 2.0);
        let nw: Vec<Vec<f32>> = (0..4)
            .map(|i| rand_vec(&mut rng, dk, if i % 2 == 0 { 1.5 } else { 0.3 }))
            .collect();
        let cs = rope_table(t, rot);
        let tq = Tensor::zeros(&ctx, &[h * t * dk], DType::F16).expect("q");
        let tq32 = Tensor::zeros(&ctx, &[h * t * dk], DType::F32).expect("q32");
        let tk = Tensor::zeros(&ctx, &[h * t * dk], DType::F16).expect("k");
        // Garbage in the padding: the kernel must zero it.
        let tv = up16(&ctx, &vec![7.0; h * dk * ldv]);
        let tqkv = up32(&ctx, &qkv);
        let tn: Vec<Tensor> = nw.iter().map(|v| up32(&ctx, v)).collect();
        let tcs = up32(&ctx, &cs);
        let pass = ctx.begin().expect("pass");
        let qn = norm.then_some((&tn[0], &tn[1], &tn[2], &tn[3]));
        qkv_rope(
            &ctx, &pass, &tqkv, qn, &tcs, &tq32, &tk, &tv, t, h, dk, rot, ldv, 1e-5,
        )
        .expect("q32");
        qkv_rope(&ctx, &pass, &tqkv, qn, &tcs, &tq, &tk, &tv, t, h, dk, rot, ldv, 1e-5)
            .expect("qkv");
        pass.commit_wait().expect("commit");
        let (mut eq, mut ek, mut ev) =
            (vec![0f32; h * t * dk], vec![0f32; h * t * dk], vec![0f32; h * dk * ldv]);
        for ti in 0..t {
            for hi in 0..h {
                for which in 0..3 {
                    let src = &qkv[ti * 3 * d + which * d + hi * dk..][..dk];
                    if which == 2 {
                        for di in 0..dk {
                            ev[(hi * dk + di) * ldv + ti] = src[di];
                        }
                        continue;
                    }
                    let mut x = if norm {
                        cpu_layernorm(src, &nw[2 * which], &nw[2 * which + 1], 1e-5)
                    } else {
                        src.to_vec()
                    };
                    let half = rot / 2;
                    let y = x.clone();
                    for i in 0..half {
                        let (c, s) = (cs[ti * rot + 2 * i], cs[ti * rot + 2 * i + 1]);
                        x[i] = y[i] * c - y[i + half] * s;
                        x[i + half] = y[i] * s + y[i + half] * c;
                    }
                    let dst = if which == 0 { &mut eq } else { &mut ek };
                    dst[(hi * t + ti) * dk..][..dk].copy_from_slice(&x);
                }
            }
        }
        cpu_ref::assert_close(&tq32.to_f32().expect("q32"), &eq, 1e-5, 1e-5);
        cpu_ref::assert_close(&tq.to_f32().expect("q"), &round16(&eq), 3e-3, 2e-3);
        cpu_ref::assert_close(&tk.to_f32().expect("k"), &round16(&ek), 3e-3, 2e-3);
        cpu_ref::assert_close(&tv.to_f32().expect("v"), &round16(&ev), 3e-3, 2e-3);
    }
}

#[test]
fn pee_softmax_and_lse_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(13);
    let (rows, n, ld) = (6usize, 300usize, 320usize);
    let s = rand_vec(&mut rng, rows * ld, 8.0);
    let ts = up32(&ctx, &s);
    let tp = up16(&ctx, &vec![5.0; rows * ld]);
    let tp32 = up32(&ctx, &vec![5.0; rows * ld]);
    let tmax = Tensor::zeros(&ctx, &[rows], DType::F32).expect("max");
    let tlse = Tensor::zeros(&ctx, &[rows], DType::F32).expect("lse");
    let pass = ctx.begin().expect("pass");
    softmax(&ctx, &pass, &ts, &tp32, rows, n, ld).expect("softmax f32");
    softmax(&ctx, &pass, &ts, &tp, rows, n, ld).expect("softmax");
    row_lse(&ctx, &pass, &ts, &tmax, &tlse, rows, n, ld).expect("lse");
    pass.commit_wait().expect("commit");
    let mut ep = vec![0f32; rows * ld];
    let (mut emax, mut else_) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let row = &s[r * ld..r * ld + n];
        let m = row.iter().cloned().fold(f32::MIN, f32::max);
        let sum: f64 = row.iter().map(|&v| f64::from(v - m).exp()).sum();
        for (i, &v) in row.iter().enumerate() {
            ep[r * ld + i] = (f64::from(v - m).exp() / sum) as f32;
        }
        emax.push(m);
        else_.push(sum.ln() as f32 + m);
    }
    cpu_ref::assert_close(&tp32.to_f32().expect("p32"), &ep, 1e-7, 1e-6);
    cpu_ref::assert_close(&tp.to_f32().expect("p"), &round16(&ep), 1e-4, 2e-3);
    cpu_ref::assert_close(&tmax.to_f32().expect("max"), &emax, 0.0, 0.0);
    cpu_ref::assert_close(&tlse.to_f32().expect("lse"), &else_, 1e-5, 1e-5);
}

#[test]
fn pee_im2col_fuse_gather_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(17);
    let (t, c) = (11usize, 24usize);
    let x = round16(&rand_vec(&mut rng, t * c, 1.0));
    let tx = up16(&ctx, &x);
    let cols = Tensor::zeros(&ctx, &[t * 3 * c], DType::F16).expect("cols");
    let (d, s) = (64usize, 8usize);
    let ln = rand_vec(&mut rng, t * d, 1.0);
    let kern = rand_vec(&mut rng, s * d, 1.0);
    let z = rand_vec(&mut rng, t * s, 1.0);
    let (tln, tk, tz) = (up32(&ctx, &ln), up32(&ctx, &kern), up32(&ctx, &z));
    let f16o = Tensor::zeros(&ctx, &[t * d], DType::F16).expect("f16");
    let f32o = Tensor::zeros(&ctx, &[t * d], DType::F32).expect("f32");
    let src: Vec<f32> = (0..10 * 6).map(|i| i as f32).collect();
    let tsrc = up32(&ctx, &src);
    let idx = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[3u32, 0, 9, 3]),
        &[4],
        DType::U32,
    )
    .expect("idx");
    let gathered = Tensor::zeros(&ctx, &[4 * 6], DType::F32).expect("gathered");
    let pass = ctx.begin().expect("pass");
    im2col3(&ctx, &pass, &tx, &cols, t, c).expect("im2col");
    fuse(&ctx, &pass, &tln, &tk, &tz, &f16o, Some(&f32o), t, d, s).expect("fuse");
    gather_rows(&ctx, &pass, &tsrc, 10, &idx, &gathered, 4, 6).expect("gather");
    pass.commit_wait().expect("commit");
    let mut ec = vec![0f32; t * 3 * c];
    for ti in 0..t {
        for ci in 0..c {
            for k in 0..3 {
                let src = ti as i64 + k as i64 - 1;
                if (0..t as i64).contains(&src) {
                    ec[ti * 3 * c + ci * 3 + k] = x[src as usize * c + ci];
                }
            }
        }
    }
    cpu_ref::assert_close(&cols.to_f32().expect("cols"), &ec, 0.0, 0.0);
    let mut ef = vec![0f32; t * d];
    for ti in 0..t {
        for di in 0..d {
            let mut inf = 0f32;
            for si in 0..s {
                inf += kern[si * d + di] * z[ti * s + si];
            }
            ef[ti * d + di] = ln[ti * d + di] + inf;
        }
    }
    cpu_ref::assert_close(&f32o.to_f32().expect("fused"), &ef, 1e-5, 1e-5);
    cpu_ref::assert_close(&f16o.to_f32().expect("fused16"), &round16(&ef), 3e-3, 1e-3);
    let eg: Vec<f32> = [3usize, 0, 9, 3]
        .iter()
        .flat_map(|&r| src[r * 6..r * 6 + 6].to_vec())
        .collect();
    cpu_ref::assert_close(&gathered.to_f32().expect("gathered"), &eg, 0.0, 0.0);
}

#[test]
fn pee_gather_rows_rejects_out_of_range_indices() {
    let ctx = ctx();
    let src = up32(&ctx, &vec![1.0; 10 * 6]);
    let out = Tensor::zeros(&ctx, &[3 * 6], DType::F32).expect("out");
    for ids in [[0u32, 10, 2], [u32::MAX, 0, 0]] {
        let idx =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[3], DType::U32)
                .expect("idx");
        let pass = ctx.begin().expect("pass");
        let err = gather_rows(&ctx, &pass, &src, 10, &idx, &out, 3, 6)
            .expect_err("out of range");
        assert!(err.to_string().contains("past 10 source rows"), "{err}");
        pass.commit_wait().expect("commit");
    }
    // A source smaller than the declared row count is refused too.
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32, 1, 2]), &[3], DType::U32)
            .expect("idx");
    let pass = ctx.begin().expect("pass");
    assert!(gather_rows(&ctx, &pass, &src, 11, &idx, &out, 3, 6).is_err());
    pass.commit_wait().expect("commit");
    assert!(
        out.to_f32().expect("out").iter().all(|&v| v == 0.0),
        "nothing was dispatched"
    );
}

#[test]
fn pee_gather_rows_shader_zeroes_out_of_range_rows() {
    // The shader's own guard, dispatched directly past the host check.
    let ctx = ctx();
    let src = up32(&ctx, &(0..4 * 2).map(|i| i as f32 + 1.0).collect::<Vec<_>>());
    let idx = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[1u32, 4, 1 << 30]),
        &[3],
        DType::U32,
    )
    .expect("idx");
    let out = up32(&ctx, &[9.0; 3 * 2]);
    let k = ctx.pipeline("pee_gather_rows", SOURCE, MslVersion::V3_1).expect("kernel");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &k,
        &[src.binding(), idx.binding(), out.binding()],
        &[Param::U32(2), Param::U32(4)],
        Grid::Threads { grid: (2, 3, 1), threadgroup: (64, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    assert_eq!(out.to_f32().expect("out"), [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
}
