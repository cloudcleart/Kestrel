//! Golden verification of Rust `minijinja` chat template + `tokenizers` against Qwen3 assets.

use std::path::PathBuf;

use kestrel_proto::ChatMessage;
use kestrel_serving::tokenizer::TokenizerEngine;

fn find_local_qwen3_snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snapshots = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-MLX-4bit/snapshots");
    let entry = std::fs::read_dir(snapshots).ok()?.next()?.ok()?;
    let path = entry.path();
    if path.join("tokenizer.json").exists() && path.join("tokenizer_config.json").exists() {
        Some(path)
    } else {
        None
    }
}

#[test]
fn qwen3_chat_template_and_streaming_detokenizer_roundtrip() {
    let Some(dir) = find_local_qwen3_snapshot() else {
        return;
    };
    let engine = TokenizerEngine::from_dir(&dir).unwrap();

    let messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are concise.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "你好，请用一句话解释分页 KV 缓存。".into(),
        },
    ];

    let no_think = engine.render_chat_prompt(&messages, true, false).unwrap();
    assert!(no_think.starts_with("<|im_start|>system\nYou are concise.<|im_end|>\n"));
    assert!(no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    let with_think = engine.render_chat_prompt(&messages, true, true).unwrap();
    assert!(with_think.ends_with("<|im_start|>assistant\n"));
    assert!(!with_think.ends_with("<think>\n\n</think>\n\n"));

    let ids = engine.encode("中文 UTF-8 🚀 and ASCII code_123!").unwrap();
    assert!(!ids.is_empty());

    let mut detok = engine.streaming_detokenizer();
    let mut assembled = String::new();
    for id in ids {
        let piece = detok.add_token(id);
        assert!(!piece.contains('\u{FFFD}'));
        assembled.push_str(&piece);
    }
    assembled.push_str(&detok.finalize());
    assert_eq!(assembled, "中文 UTF-8 🚀 and ASCII code_123!");
}
