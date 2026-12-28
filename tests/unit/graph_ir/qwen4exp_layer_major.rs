//! A layer-major prefill against the chunk-major one it replaces, on a real
//! checkpoint whose experts stream from the SSD.

use super::*;

#[test]
fn layer_group_reserve_accounts_for_streams_chunk_and_dflash2_aux() {
    assert_eq!(parse_prefill_chunk(None), None);
    assert_eq!(parse_prefill_chunk(Some("bogus")), None);
    assert_eq!(parse_prefill_chunk(Some("500")), None);
    assert_eq!(parse_prefill_chunk(Some("1024")), Some(1024));

    let base = layer_group_reserve_bytes(8192, 512, 8192, 2048, None);
    assert_eq!(base, 128 << 20);

    let with_aux = layer_group_reserve_bytes(8192, 512, 8192, 2048, Some((2048, 5)));
    assert_eq!(with_aux, (128 << 20) + (40 << 20));

    let clamped_aux = layer_group_reserve_bytes(1024, 512, 8192, 2048, Some((2048, 5)));
    assert_eq!(clamped_aux, (16 << 20) + (20 << 20));

    let big_chunk = layer_group_reserve_bytes(8192, 1024, 8192, 2048, None);
    assert_eq!(big_chunk, (128 << 20) + (512 * LAYER_GROUP_ROW_BYTES as u64));
}

/// Prompts of one group, of one group and a chunk, and of several groups with
/// a short last chunk give the logits of the chunk-major prefill bit for bit,
/// and leave a session that continues the same way.
#[test]
#[ignore = "requires LILY_QWEN4_GGUF pointing to a Qwen4-35B-A3B GGUF"]
fn layer_major_prefill_matches_chunk_major_bit_exact() {
    let path = std::path::PathBuf::from(
        std::env::var("LILY_QWEN4_GGUF").expect("LILY_QWEN4_GGUF"),
    );
    crate::instance::acquire().expect("one model at a time");
    let ctx = MetalContext::new().expect("GPU context");
    let gguf = Gguf::open(&path).expect("checkpoint");
    let spec = crate::graph_ir::engine::GraphModel::gguf_preset_spec(&gguf)
        .expect("preset")
        .expect("a Qwen4 GGUF");
    let options = crate::engine::LoadOptions {
        memory_limit: Some(10 << 30),
        vision: crate::engine::VisionMode::Off,
        ..Default::default()
    };
    let exec =
        Qwen4ExpGraphExec::load_gguf_for_options(&ctx, &gguf, &spec, 4096, &options)
            .expect("model");
    assert!(exec.expert_cache.is_some(), "the experts must stream");
    let chunk = exec.prefill_chunk;
    let mut scratch = exec.new_batch_scratch(&ctx, 4096).expect("scratch");
    let mut group = scratch.scratch.layer_group.take().expect("layer-major scratch");
    group.rows = 2 * chunk;

    let mut group = Some(group);
    // Short last chunks inside a group take other kernels than full ones.
    for len in [
        chunk + 5,
        chunk + 12,
        chunk + 300,
        2 * chunk,
        3 * chunk,
        4 * chunk + chunk / 2 + 3,
    ] {
        let tokens: Vec<u32> =
            (0..len as u32).map(|i| 1000 + i.wrapping_mul(7919) % 50_000).collect();
        let run = |scratch: &mut Qwen4ExpGraphBatchScratch| {
            let mut state = exec.new_state(&ctx, len + 8).expect("state");
            let first = exec
                .prefill(&ctx, &mut state, scratch, &tokens, true)
                .expect("prefill")
                .expect("logits");
            assert_eq!(state.pos, len);
            let next = exec
                .prefill(&ctx, &mut state, scratch, &[11, 12, 13], true)
                .expect("continue")
                .expect("logits");
            [first, next].map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        let chunk_major = run(&mut scratch);
        scratch.scratch.layer_group = group.take();
        let layer_major = run(&mut scratch);
        group = scratch.scratch.layer_group.take();
        assert!(chunk_major == layer_major, "{len} tokens in chunks of {chunk}");
    }
}
