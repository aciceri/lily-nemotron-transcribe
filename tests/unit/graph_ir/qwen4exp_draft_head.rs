//! Which rows of the LM head a Qwen4 GGUF load packs for its MTP drafts, and
//! where the bytes go when it packs fewer than planned.

use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// 98 580 rows of 1024 code bytes and 32 BF16 scales and biases.
const SHORTLIST_BYTES: u64 = 113_564_160;

#[test]
fn shortlist_holds_every_id_a_narrow_draft_may_propose() {
    let narrow = (0..248_320u32).filter(|&t| in_narrow_head(t)).count();
    assert_eq!(narrow, 98_580);
    for (token, inside) in [
        (0, true),
        (98_303, true),
        (98_304, false),
        (248_043, false),
        (248_044, true),
        (248_319, true),
    ] {
        assert_eq!(in_narrow_head(token), inside, "token {token}");
    }
    assert_eq!(DraftHeadPlan::Shortlist.bytes(248_320, 2048), SHORTLIST_BYTES);
    assert_eq!(DraftHeadPlan::Full.bytes(248_320, 2048), 286_064_640);
    assert_eq!(DraftHeadPlan::FromFile.bytes(248_320, 2048), 0);
}

#[test]
fn streaming_loads_pack_the_shortlist_where_the_whole_head_is_too_big() {
    use DraftHeadPlan::{FromFile, Full, Shortlist};
    let room =
        |free, all_experts, min_slab| Some(ExpertRoom { free, all_experts, min_slab });
    for (what, narrow, room, want) in [
        ("no memory limit", true, None, Full),
        ("no memory limit, other vocabulary", false, None, Full),
        ("70% resident", true, room(7 * GIB, 10 * GIB, GIB), Full),
        ("just under 70%", true, room(7 * GIB - 1, 10 * GIB, GIB), Shortlist),
        ("other vocabulary", false, room(7 * GIB - 1, 10 * GIB, GIB), FromFile),
        (
            "a sixteenth of the room",
            true,
            room(1_817_026_560, 10 * GIB, GIB),
            Shortlist,
        ),
        ("more than a sixteenth", true, room(1_817_026_559, 10 * GIB, GIB), FromFile),
        (
            "the smallest slab still fits",
            true,
            room(3 * GIB, 10 * GIB, 3 * GIB - SHORTLIST_BYTES),
            Shortlist,
        ),
        (
            "the load would fail",
            true,
            room(3 * GIB, 10 * GIB, 3 * GIB - SHORTLIST_BYTES + 1),
            FromFile,
        ),
        ("no room at all", true, room(0, 10 * GIB, GIB), FromFile),
    ] {
        assert_eq!(DraftHeadPlan::choose(248_320, 2048, narrow, room), want, "{what}");
    }
}

const WEIGHTS: u64 = 2560 * MIB;
const SCRATCH: u64 = 768 * MIB;
const SESSION: u64 = 1500 * MIB;

/// The header of 40 layers of 256 Qwen4-35B-A3B experts in two buckets, 10.3
/// GiB in all, over a sparse file: the planner reads shapes only.
fn with_expert_store(name: &str, check: impl FnOnce(&GgufExpertStore)) {
    const EXPERTS: u64 = 256;
    let mut tensors = Vec::new();
    for layer in 0..40 {
        let down = if layer < 32 { GgmlType::Q2K } else { GgmlType::Q4K };
        for (part, dims, ty) in [
            ("gate", vec![2048, 512, EXPERTS], GgmlType::Q2K),
            ("up", vec![2048, 512, EXPERTS], GgmlType::Q2K),
            ("down", vec![512, 2048, EXPERTS], down),
        ] {
            tensors.push((format!("blk.{layer}.ffn_{part}_exps.weight"), dims, ty));
        }
    }
    crate::fixtures::with_gguf_table(name, &tensors, |g, _| {
        check(&GgufExpertStore::open_split_gate_up(&g, 40, 256, 512, 2048)?);
        Ok(())
    })
    .unwrap();
}

/// The budget of a load that chose the whole head with `over` bytes of room
/// above 70% of the experts, before the head itself, `ane` and `streams` came
/// out of it, and its limit.
fn budget_over_70_percent(
    store: &GgufExpertStore,
    over: u64,
    ane: u64,
    streams: u64,
) -> (AneBudget, u64) {
    let base = WEIGHTS + DraftHeadPlan::Full.bytes(248_320, 2048);
    let room = store.total_expert_bytes() * 7 / 10 + over;
    let budget = AneBudget {
        ane_prefill: None,
        resident_bytes: base + ane,
        scratch_reserve: SCRATCH + streams,
        ane_pipe_scratch_reserve: 0,
        base_resident_bytes: base,
        ane_auto: true,
        draft_head: DraftHeadPlan::Full,
    };
    (budget, WEIGHTS + SCRATCH + SESSION + room)
}

fn plan_slab(store: &GgufExpertStore, budget: &AneBudget, limit: u64) -> Vec<usize> {
    plan_gguf_expert_buckets(
        store,
        budget.resident_bytes,
        Some(limit),
        None,
        budget.scratch_reserve,
        SESSION,
    )
    .unwrap()
    .expect("a slab, not a resident load")
}

/// The room before the head, the ANE programs and the layer group picks the
/// whole head; what they leave is under 70%. The shortlist then takes over
/// and every byte between the two heads goes to experts: the slab grows by
/// that much, and what stays unused is less than one more slot of each
/// bucket, as before.
#[test]
fn a_downgraded_full_head_hands_its_bytes_to_the_expert_slab() {
    use DraftHeadPlan::{Full, Shortlist};
    with_expert_store("draft-head-downgrade", |store| {
        let freed = Full.bytes(248_320, 2048) - SHORTLIST_BYTES;
        assert_eq!(freed, 172_500_480);
        let slot_of_each: u64 =
            store.buckets().iter().map(|b| b.slice_bytes() as u64).sum();
        let all_slots = store.layers() * store.experts();
        for (what, ane, streams) in
            [("ANE programs", 225 * MIB, 0), ("layer group", 0, 128 * MIB)]
        {
            let (mut budget, limit) =
                budget_over_70_percent(store, 200 * MIB, ane, streams);
            let room = ExpertRoom {
                free: limit - WEIGHTS - SCRATCH - SESSION,
                all_experts: store.total_expert_bytes(),
                min_slab: store.min_slab_bytes(),
            };
            assert_eq!(
                DraftHeadPlan::choose(248_320, 2048, true, Some(room)),
                Full,
                "{what}"
            );
            let unused = |budget: &AneBudget, slab: &[usize]| {
                limit
                    .checked_sub(
                        budget.resident_bytes
                            + budget.scratch_reserve
                            + SESSION
                            + store.slab_bytes(slab),
                    )
                    .expect("the plan keeps the limit")
            };

            let before = plan_slab(store, &budget, limit);
            let slots_before: usize = before.iter().sum();
            assert!(slots_before * 10 < all_slots * 7, "{what}: {slots_before}");
            assert!(unused(&budget, &before) < slot_of_each, "{what}");

            assert!(
                budget.downgrade_full_head(store, &before, 248_320, 2048, true),
                "{what}"
            );
            assert_eq!(budget.draft_head, Shortlist, "{what}");
            assert_eq!(budget.base_resident_bytes, WEIGHTS + SHORTLIST_BYTES);
            assert_eq!(budget.resident_bytes, WEIGHTS + SHORTLIST_BYTES + ane);
            assert_eq!(budget.scratch_reserve, SCRATCH + streams, "{what}");

            let after = plan_slab(store, &budget, limit);
            let slots_after: usize = after.iter().sum();
            assert!(unused(&budget, &after) < slot_of_each, "{what}: leaked");
            let grown = store.slab_bytes(&after) - store.slab_bytes(&before);
            assert!(grown.abs_diff(freed) < slot_of_each, "{what}: {grown}");
            assert_eq!(slots_after - slots_before, 159, "{what}");

            assert!(
                !budget.downgrade_full_head(store, &after, 248_320, 2048, true),
                "{what}: the shortlist is given up as well"
            );
        }
    });
}

/// A slab planned above 70% keeps the whole head. When the GPU's ceiling then
/// shrinks it below, the second plan starts from the bytes of the shortlist, so
/// it asks for more experts than the first did.
#[test]
fn a_slab_shrunk_by_the_gpu_ceiling_downgrades_the_full_head() {
    use DraftHeadPlan::{Full, Shortlist};
    with_expert_store("draft-head-ceiling", |store| {
        let freed = Full.bytes(248_320, 2048) - SHORTLIST_BYTES;
        let slot_of_each: u64 =
            store.buckets().iter().map(|b| b.slice_bytes() as u64).sum();
        let (mut budget, limit) = budget_over_70_percent(store, 600 * MIB, 0, 0);
        let planned = plan_slab(store, &budget, limit);
        assert!(!budget.downgrade_full_head(store, &planned, 248_320, 2048, true));
        assert_eq!(budget.draft_head, Full);
        assert_eq!(budget.resident_bytes, WEIGHTS + Full.bytes(248_320, 2048));

        let shrunk = store
            .split_slots_for_budget(store.slab_bytes(&planned) - 1024 * MIB)
            .unwrap();
        assert!(budget.downgrade_full_head(store, &shrunk, 248_320, 2048, true));
        assert_eq!(budget.draft_head, Shortlist);
        assert_eq!(budget.base_resident_bytes, WEIGHTS + SHORTLIST_BYTES);
        assert_eq!(budget.resident_bytes, WEIGHTS + SHORTLIST_BYTES);

        let again = plan_slab(store, &budget, limit);
        let grown = store.slab_bytes(&again) - store.slab_bytes(&planned);
        assert!(grown.abs_diff(freed) < slot_of_each, "{grown}");
    });
}

#[test]
fn a_full_head_is_downgraded_only_under_70_percent_and_to_what_fits() {
    use DraftHeadPlan::{FromFile, Full, Shortlist};
    with_expert_store("draft-head-downgrade-to", |store| {
        // 10 240 slots in all; the smallest slab is 256 of each bucket.
        for (what, slab, narrow, want) in [
            ("70%", [5734, 1434], true, Full),
            ("just under 70%", [5734, 1433], true, Shortlist),
            ("other vocabulary", [5734, 1433], false, FromFile),
            ("more than a sixteenth of the room", [900, 256], true, FromFile),
        ] {
            let (mut budget, _) = budget_over_70_percent(store, 200 * MIB, MIB, 0);
            assert_eq!(
                budget.downgrade_full_head(store, &slab, 248_320, 2048, narrow),
                want != Full,
                "{what}"
            );
            assert_eq!(budget.draft_head, want, "{what}");
            let base = WEIGHTS + want.bytes(248_320, 2048);
            assert_eq!(budget.base_resident_bytes, base, "{what}");
            assert_eq!(budget.resident_bytes, base + MIB, "{what}");
        }
    });
}

#[test]
fn only_lm_heads_the_packer_reads_are_packed() {
    for (ty, cols, want) in [
        (GgmlType::Q6K, 2048, true),
        (GgmlType::Q6K, 320, false),
        (GgmlType::Q8_0, 320, true),
        (GgmlType::Q8_0, 96, false),
        (GgmlType::Bf16, 2048, true),
        (GgmlType::F16, 2048, true),
        (GgmlType::Q4K, 2048, false),
        (GgmlType::Iq4Xs, 2048, false),
    ] {
        assert_eq!(packs_to_affine_q4(ty, cols), want, "{ty:?} of {cols}");
    }
}

/// An LM head of random `ty` blocks, as raw bytes.
fn random_head(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    let mut raw: Vec<u8> = (0..values / ty.block_values() * ty.block_bytes())
        .map(|_| rng.r#gen())
        .collect();
    for block in raw.chunks_exact_mut(ty.block_bytes()) {
        let (at, bits) = match ty {
            GgmlType::Q6K => (208, f16::from_f32(rng.gen_range(0.001..0.01)).to_bits()),
            GgmlType::Q8_0 => (0, f16::from_f32(rng.gen_range(0.001..0.02)).to_bits()),
            GgmlType::Bf16 => (0, bf16::from_f32(rng.gen_range(-0.1..0.1)).to_bits()),
            other => panic!("no random blocks of {other:?}"),
        };
        block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
    raw
}

/// The packed shortlist is the whole head's 4-bit copy without the rows
/// between its two ranges, byte for byte, and its logits land on their
/// token ids: they follow the CPU's product with the unpacked head to
/// within the 4-bit rounding, where a row's neighbour would be off by more
/// than the logits themselves.
#[test]
fn packed_shortlist_matches_the_whole_head_at_its_token_ids() {
    const LOW: usize = 99;
    const SPECIAL: usize = 180;
    const VOCAB: usize = 217;
    const COLS: usize = 512;
    let ctx = MetalContext::new().expect("GPU context");
    let mut rng = StdRng::seed_from_u64(0xd8af_7001);
    for ty in [GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Bf16] {
        let raw = random_head(&mut rng, ty, VOCAB * COLS);
        let part = QWeight::from_bytes(&ctx, &raw, ty, COLS, VOCAB).unwrap();
        let whole =
            crate::kernels::qwen_gguf::quantize_affine_q4_g64(&ctx, &part).unwrap();
        let head = LinearWeights::Gguf(GgufLinear { parts: vec![part] });
        let [low, special] = pack_shortlist(&ctx, &head, LOW, SPECIAL).unwrap();
        let (low, special) = (low.affine().unwrap(), special.affine().unwrap());
        for (packed, start, rows) in
            [(low, 0, LOW), (special, SPECIAL, VOCAB - SPECIAL)]
        {
            let want = whole.view_rows(start, rows).unwrap();
            assert_eq!(packed.out_features(), rows, "{ty:?} from {start}");
            for (name, got, want) in [
                ("codes", &packed.codes, &want.codes),
                ("scales", &packed.scales, &want.scales),
                ("biases", &packed.biases, &want.biases),
            ] {
                assert!(
                    got.contents() == want.contents(),
                    "{ty:?} {name} from row {start}"
                );
            }
        }

        let x: Vec<f32> = (0..COLS)
            .map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32())
            .collect();
        let x_gpu = Tensor::from_f32_as_bf16(&ctx, &x, &[COLS]).unwrap();
        let out =
            Tensor::from_f32(&ctx, &[f32::NEG_INFINITY; VOCAB], &[VOCAB]).unwrap();
        let low_out = out.view(0, &[LOW]).unwrap();
        let special_out = out.view(SPECIAL, &[VOCAB - SPECIAL]).unwrap();
        let pass = ctx.begin().unwrap();
        crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets(
            &ctx,
            &pass,
            &x_gpu,
            &[(low, &low_out), (special, &special_out)],
        )
        .unwrap();
        pass.commit_wait().unwrap();
        let got = out.to_f32().unwrap();

        let mut weights = vec![0f32; VOCAB * COLS];
        crate::gguf::dequantize(ty, &raw, &mut weights).unwrap();
        let want: Vec<f32> = weights
            .chunks_exact(COLS)
            .map(|row| row.iter().zip(&x).map(|(w, x)| w * x).sum())
            .collect();
        let packed = || (0..LOW).chain(SPECIAL..VOCAB);
        let rms = |v: &dyn Fn(usize) -> f32| {
            (packed().map(|t| v(t) * v(t)).sum::<f32>() / packed().count() as f32)
                .sqrt()
        };
        let size = rms(&|t| want[t]);
        let error = rms(&|t| got[t] - want[t]);
        assert!(error <= 0.15 * size, "{ty:?}: rms error {error} of {size}");
        for t in packed() {
            assert!(
                (got[t] - want[t]).abs() <= 0.65 * size,
                "{ty:?} token {t}: {} for {} (rms {size})",
                got[t],
                want[t]
            );
        }
        assert!(
            got[LOW..SPECIAL].iter().all(|&v| v == f32::NEG_INFINITY),
            "{ty:?}: a logit outside the shortlist was written"
        );
    }
}

#[test]
fn a_shortlist_past_the_end_of_the_head_is_refused() {
    let ctx = MetalContext::new().expect("GPU context");
    let part =
        QWeight::from_bytes(&ctx, &[0u8; 8 * 128], GgmlType::Bf16, 64, 8).unwrap();
    let head = LinearWeights::Gguf(GgufLinear { parts: vec![part] });
    for (low, special_from) in [(9, 4), (4, 9)] {
        assert!(
            pack_shortlist(&ctx, &head, low, special_from).is_err(),
            "{low} low rows, special from {special_from}"
        );
    }
}
