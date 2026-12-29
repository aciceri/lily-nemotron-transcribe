use crate::engine::LanguageModel;

#[test]
fn aliases_dispatch_to_their_generation_engine() {
    fn id(arch: &str) -> Option<&'static str> {
        crate::dispatch_generation_model!(arch, |M| Some(M::MODEL_ID), |_other| None)
    }
    let graph_id = Some(crate::graph_ir::GraphModel::MODEL_ID);
    for arch in [
        "qwen35",
        "qwen35moe",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "inkling2",
        "inkling2_loop",
        "deepseek4",
        "deepseek_v4",
        "glm5-next",
        "glm5_next",
        "qwen4_exp",
        "qwen4_moe",
        "gemma4",
        "gemma4_text",
        "muse-glimmer",
        crate::mistral5::ARCH,
        crate::graph_ir::ARCH,
    ] {
        assert_eq!(id(arch), graph_id, "{arch}");
    }
    assert_eq!(id(crate::embeddinggemma2::config::ARCH), None);
    assert_eq!(id(crate::mistral_embed::MODEL_TYPE), None);
    assert_eq!(id("unknown"), None);
}

#[test]
fn embedding_dispatch_is_separate_from_generation() {
    use crate::registry::EmbeddingBackend as Backend;
    assert_eq!(
        Backend::identify(crate::mistral_embed::MODEL_TYPE),
        Some(Backend::Mistral)
    );
    assert_eq!(
        Backend::identify(crate::embeddinggemma2::config::ARCH),
        Some(Backend::Gemma2)
    );
    assert_eq!(Backend::identify(crate::gemma4::config::ARCH), None);
    assert_eq!(Backend::identify("unknown"), None);
}

#[test]
fn glimmer_gguf_uses_publisher_sampling_defaults_when_keys_are_absent() {
    use crate::registry::SamplingOverrides;

    fn write_gguf(path: &std::path::Path, with_keys: bool) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        let n_kv: u64 = if with_keys { 4 } else { 1 };
        buf.extend_from_slice(&n_kv.to_le_bytes());
        let put_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        put_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        put_str(&mut buf, crate::glimmer::ARCH);
        if with_keys {
            put_str(&mut buf, "general.sampling.temp");
            buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
            buf.extend_from_slice(&0.6f32.to_le_bytes());
            put_str(&mut buf, "general.sampling.top_p");
            buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
            buf.extend_from_slice(&0.85f32.to_le_bytes());
            put_str(&mut buf, "general.sampling.top_k");
            buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64
            buf.extend_from_slice(&32u64.to_le_bytes());
        }
        std::fs::write(path, buf).expect("write synthetic gguf");
    }

    let dir =
        std::env::temp_dir().join(format!("lily-reg-glimmer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let bare = dir.join("bare.gguf");
    let custom = dir.join("custom.gguf");
    write_gguf(&bare, false);
    write_gguf(&custom, true);

    let def =
        crate::registry::sampling_unvalidated(&bare, &SamplingOverrides::default())
            .expect("defaults when keys absent");
    assert!((def.temperature - 1.0).abs() < 1e-6);
    assert!((def.top_p - 0.95).abs() < 1e-6);
    assert_eq!(def.top_k, 64);

    let set =
        crate::registry::sampling_unvalidated(&custom, &SamplingOverrides::default())
            .expect("custom keys honored");
    assert!((set.temperature - 0.6).abs() < 1e-6);
    assert!((set.top_p - 0.85).abs() < 1e-6);
    assert_eq!(set.top_k, 32);

    let _ = std::fs::remove_dir_all(&dir);
}
