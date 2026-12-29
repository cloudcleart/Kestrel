//! Independent tests for [`OutputProcessor`] and [`drive_output_stream`]:
//! - JSON vs SSE parity on identical token streams
//! - Python text-mode fallback vs Rust ByteLevel BPE streaming detokenizer (`Token.text == ""`)
//! - Multi-byte UTF-8 / Chinese / emoji split across token frames (zero `\u{FFFD}` leaks)
//! - Cross-token and overlapping stop strings (zero stop suffix leakage, timely cancel)
//! - Error and unexpected EOF handling

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kestrel_proto::{encode_frame, FrameDecoder, GatewayToWorker, WorkerToGateway};
use kestrel_serving::{
    drive_output_stream,
    tokenizer::TokenizerEngine,
    worker_client::{RequestEvent, WorkerClient},
    DeliveryStatus, DriveResult, OutputError, OutputOutcome, OutputProcessor, OutputSink,
    OutputStep, StopMatcher,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

static TEMP_TOK_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempByteLevelTokenizer {
    dir: PathBuf,
    engine: Arc<TokenizerEngine>,
}

impl TempByteLevelTokenizer {
    fn new() -> Self {
        let id = TEMP_TOK_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!(
            "/tmp/kestrel-serving-byte-tok-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");

        let vocab = build_byte_level_vocab();
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let config_json = serde_json::json!({
            "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}assistant:",
            "bos_token": "",
            "eos_token": ""
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&tokenizer_json).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config_json).unwrap(),
        )
        .unwrap();

        let engine = TokenizerEngine::from_dir(&dir).expect("load synthetic ByteLevel tokenizer");
        Self { dir, engine }
    }
}

impl Drop for TempByteLevelTokenizer {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// GPT-2 / Qwen ByteLevel BPE 256-byte -> Unicode symbol mapping.
fn build_byte_level_vocab() -> serde_json::Map<String, serde_json::Value> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(161u8..=172u8)
        .chain(174u8..=255u8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut vocab = serde_json::Map::new();
    for (id, &c) in cs.iter().enumerate() {
        let ch = char::from_u32(c).unwrap();
        vocab.insert(ch.to_string(), serde_json::Value::from(id));
    }
    vocab
}

#[derive(Default)]
struct JsonLikeSink {
    text: String,
    errors: Vec<OutputError>,
}

impl OutputSink for JsonLikeSink {
    async fn on_delta(&mut self, delta: &str) -> DeliveryStatus {
        self.text.push_str(delta);
        DeliveryStatus::Delivered
    }

    async fn on_finish(&mut self, delta: &str, _outcome: &OutputOutcome) -> DeliveryStatus {
        self.text.push_str(delta);
        DeliveryStatus::Delivered
    }

    async fn on_error(&mut self, error: &OutputError) {
        self.errors.push(error.clone());
    }
}

#[derive(Default)]
struct SseLikeSink {
    chunks: Vec<String>,
    finish_reason: Option<String>,
    errors: Vec<OutputError>,
}

impl SseLikeSink {
    fn concat(&self) -> String {
        self.chunks.concat()
    }
}

impl OutputSink for SseLikeSink {
    async fn on_delta(&mut self, delta: &str) -> DeliveryStatus {
        if !delta.is_empty() {
            self.chunks.push(delta.to_string());
        }
        DeliveryStatus::Delivered
    }

    async fn on_finish(&mut self, delta: &str, outcome: &OutputOutcome) -> DeliveryStatus {
        if !delta.is_empty() {
            self.chunks.push(delta.to_string());
        }
        self.finish_reason = Some(outcome.finish_reason.clone());
        DeliveryStatus::Delivered
    }

    async fn on_error(&mut self, error: &OutputError) {
        self.errors.push(error.clone());
    }
}

#[derive(Clone)]
struct ScriptedToken {
    token_id: u32,
    text: String,
}

#[derive(Clone)]
struct ScriptedStream {
    prompt_tokens: usize,
    tokens: Vec<ScriptedToken>,
    finish: Option<(String, String)>,
}

#[derive(Default, Debug)]
struct WorkerLog {
    acks: Vec<u64>,
    cancels: Vec<String>,
}

async fn run_scripted_stream(
    script: ScriptedStream,
    stops: Vec<String>,
    tokenizer: Option<Arc<TokenizerEngine>>,
    sse_mode: bool,
) -> (DriveResult, String, Vec<String>, WorkerLog) {
    let (client_sock, mut server_sock) = UnixStream::pair().unwrap();
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let log_bg = Arc::clone(&log);

    let worker_task = tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        let mut conn_gen = 0u64;
        loop {
            let n = match server_sock.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Hello {
                        protocol_version,
                        conn_gen: cg,
                    } => {
                        conn_gen = cg;
                        let ready = encode_frame(&WorkerToGateway::Ready {
                            protocol_version,
                            model_name: "unit-mock".into(),
                            max_seq_len: 512,
                            max_batch_size: 4,
                            unified_pages: true,
                            prefix_cache_pages: 0,
                        })
                        .unwrap();
                        let _ = server_sock.write_all(&ready).await;
                    }
                    GatewayToWorker::Ack { ack_seq, .. } => {
                        log_bg.lock().unwrap().acks.push(ack_seq);
                    }
                    GatewayToWorker::Cancel { reason, .. } => {
                        log_bg.lock().unwrap().cancels.push(reason);
                    }
                    GatewayToWorker::Submit { request_id, .. } => {
                        for (idx, tok) in script.tokens.iter().enumerate() {
                            let frame = encode_frame(&WorkerToGateway::Token {
                                conn_gen,
                                request_id: request_id.clone(),
                                seq: (idx + 1) as u64,
                                token_id: tok.token_id,
                                text: tok.text.clone(),
                                prompt_tokens: script.prompt_tokens,
                                completion_tokens: idx + 1,
                            })
                            .unwrap();
                            let _ = server_sock.write_all(&frame).await;
                        }
                        if let Some((reason, final_text)) = &script.finish {
                            let fin = encode_frame(&WorkerToGateway::Finished {
                                conn_gen,
                                request_id,
                                seq: (script.tokens.len() + 1) as u64,
                                finish_reason: reason.clone(),
                                final_text: final_text.clone(),
                                prompt_tokens: script.prompt_tokens,
                                completion_tokens: script.tokens.len(),
                            })
                            .unwrap();
                            let _ = server_sock.write_all(&fin).await;
                        } else {
                            // Simulate abrupt worker disconnect.
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
    });

    let client = WorkerClient::from_stream(client_sock, 1).await.unwrap();
    let submit = GatewayToWorker::Submit {
        conn_gen: 1,
        request_id: "req-1".into(),
        messages: None,
        prompt: Some("test".into()),
        prompt_tokens: None,
        enable_thinking: false,
        max_tokens: 32,
        temperature: 0.0,
        top_p: None,
        top_k: None,
        stop: Vec::new(),
        stream_window: Some(4),
    };
    let mut stream = client.submit("req-1".into(), submit, 4).unwrap();
    let detok = tokenizer.map(|t| t.streaming_detokenizer());
    let mut processor = OutputProcessor::new(StopMatcher::new(stops), detok);

    let (res, text, chunks) = if sse_mode {
        let mut sink = SseLikeSink::default();
        let res = drive_output_stream(&mut stream, &mut processor, &mut sink).await;
        let concat = sink.concat();
        (res, concat, sink.chunks)
    } else {
        let mut sink = JsonLikeSink::default();
        let res = drive_output_stream(&mut stream, &mut processor, &mut sink).await;
        (res, sink.text, Vec::new())
    };

    tokio::time::sleep(Duration::from_millis(25)).await;
    drop(stream);
    client.close();
    let _ = worker_task.await;
    let recorded = {
        let guard = log.lock().unwrap();
        WorkerLog {
            acks: guard.acks.clone(),
            cancels: guard.cancels.clone(),
        }
    };
    (res, text, chunks, recorded)
}

struct ParityCase {
    name: &'static str,
    script: ScriptedStream,
    stops: Vec<&'static str>,
    expected_text: &'static str,
    expected_reason: &'static str,
    expected_completion: usize,
    expect_cancel: bool,
}

#[tokio::test]
async fn json_and_sse_parity_across_normal_length_cross_token_and_overlapping_stops() {
    let cases = vec![
        ParityCase {
            name: "normal_stop",
            script: ScriptedStream {
                prompt_tokens: 7,
                tokens: ["Hello", ", ", "世界", "!"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| ScriptedToken {
                        token_id: (i + 1) as u32,
                        text: t.into(),
                    })
                    .collect(),
                finish: Some(("stop".into(), String::new())),
            },
            stops: vec![],
            expected_text: "Hello, 世界!",
            expected_reason: "stop",
            expected_completion: 4,
            expect_cancel: false,
        },
        ParityCase {
            name: "length_finish",
            script: ScriptedStream {
                prompt_tokens: 5,
                tokens: ["tok1", "tok2", "tok3"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| ScriptedToken {
                        token_id: (i + 1) as u32,
                        text: t.into(),
                    })
                    .collect(),
                finish: Some(("length".into(), String::new())),
            },
            stops: vec!["NEVER"],
            expected_text: "tok1tok2tok3",
            expected_reason: "length",
            expected_completion: 3,
            expect_cancel: false,
        },
        ParityCase {
            name: "cross_token_stop",
            script: ScriptedStream {
                prompt_tokens: 4,
                tokens: ["ok-", "S", "T", "O", "P", "ignored"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| ScriptedToken {
                        token_id: (i + 1) as u32,
                        text: t.into(),
                    })
                    .collect(),
                finish: Some(("stop".into(), String::new())),
            },
            stops: vec!["STOP"],
            expected_text: "ok-",
            expected_reason: "stop",
            expected_completion: 4, // "ok-", "S", "T", "O" confirmed; triggering "P" excluded
            expect_cancel: true,
        },
        ParityCase {
            name: "overlapping_stops_earliest",
            script: ScriptedStream {
                prompt_tokens: 6,
                tokens: ["x", "a", "b", "c", "tail"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| ScriptedToken {
                        token_id: (i + 1) as u32,
                        text: t.into(),
                    })
                    .collect(),
                finish: Some(("stop".into(), String::new())),
            },
            stops: vec!["bc", "abc"],
            expected_text: "x",
            expected_reason: "stop",
            expected_completion: 3, // "x", "a", "b" confirmed; triggering "c" excluded
            expect_cancel: true,
        },
        ParityCase {
            name: "trailing_final_text_completes_stop",
            script: ScriptedStream {
                prompt_tokens: 3,
                tokens: ["hi", "END"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| ScriptedToken {
                        token_id: (i + 1) as u32,
                        text: t.into(),
                    })
                    .collect(),
                finish: Some(("length".into(), "!".into())),
            },
            stops: vec!["END!"],
            expected_text: "hi",
            expected_reason: "stop",
            expected_completion: 1, // "END" was confirmed on Token, then decremented on finalize stop match
            expect_cancel: false,
        },
    ];

    for ParityCase {
        name,
        script,
        stops,
        expected_text,
        expected_reason,
        expected_completion,
        expect_cancel,
    } in cases
    {
        let stop_vec: Vec<String> = stops.into_iter().map(String::from).collect();
        let (json_res, json_text, _, json_log) =
            run_scripted_stream(script.clone(), stop_vec.clone(), None, false).await;
        let (sse_res, sse_text, sse_chunks, sse_log) =
            run_scripted_stream(script.clone(), stop_vec.clone(), None, true).await;

        assert_eq!(json_res, sse_res, "DriveResult mismatch on case {name}");
        assert_eq!(json_text, expected_text, "JSON text mismatch on case {name}");
        assert_eq!(sse_text, expected_text, "SSE text mismatch on case {name}");
        assert_eq!(json_log.acks, sse_log.acks, "ACK sequence mismatch on {name}");

        for chunk in &sse_chunks {
            for stop in &stop_vec {
                assert!(
                    !chunk.contains(stop.as_str()),
                    "SSE chunk leaked stop string on {name}: {chunk:?}"
                );
            }
        }

        let DriveResult::Completed(outcome) = json_res else {
            panic!("expected Completed on case {name}, got {json_res:?}");
        };
        assert_eq!(outcome.finish_reason, expected_reason, "case {name}");
        assert_eq!(outcome.usage.prompt_tokens, script.prompt_tokens, "case {name}");
        assert_eq!(
            outcome.usage.completion_tokens, expected_completion,
            "case {name}"
        );
        assert_eq!(
            outcome.usage.total_tokens,
            script.prompt_tokens + expected_completion,
            "case {name}"
        );

        if expect_cancel {
            assert!(
                json_log.cancels.iter().any(|r| r == "stop_sequence"),
                "JSON missing stop_sequence cancel on {name}"
            );
            assert!(
                sse_log.cancels.iter().any(|r| r == "stop_sequence"),
                "SSE missing stop_sequence cancel on {name}"
            );
        }
    }
}

#[tokio::test]
async fn rust_detokenizer_multibyte_utf8_and_chinese_stop_split_across_tokens() {
    let tok = TempByteLevelTokenizer::new();

    // 1. Multi-byte UTF-8 Chinese + emoji split byte-by-byte across token frames,
    // with empty `Token.text == ""` (verifying Rust token-ID mode).
    let full_text = "你好世界，分页KV缓存！🚀完成";
    let ids = tok.engine.encode(full_text).unwrap();
    // Every 3-byte Chinese char and 4-byte emoji is multiple individual byte tokens.
    assert!(ids.len() > full_text.chars().count());

    let script = ScriptedStream {
        prompt_tokens: 9,
        tokens: ids
            .iter()
            .map(|&id| ScriptedToken {
                token_id: id,
                text: String::new(),
            })
            .collect(),
        finish: Some(("stop".into(), String::new())),
    };

    let (json_res, json_text, _, json_log) =
        run_scripted_stream(script.clone(), vec![], Some(Arc::clone(&tok.engine)), false).await;
    let (sse_res, sse_text, sse_chunks, sse_log) =
        run_scripted_stream(script, vec![], Some(Arc::clone(&tok.engine)), true).await;

    assert_eq!(json_res, sse_res);
    assert_eq!(json_text, full_text);
    assert_eq!(sse_text, full_text);
    assert_eq!(json_log.acks, sse_log.acks);
    for chunk in &sse_chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "garbled replacement char leaked in SSE chunk: {chunk:?}"
        );
    }

    // 2. Overlapping Chinese stop strings split byte-by-byte across tokens.
    let stop_script = ScriptedStream {
        prompt_tokens: 9,
        tokens: ids
            .iter()
            .map(|&id| ScriptedToken {
                token_id: id,
                text: String::new(),
            })
            .collect(),
        finish: Some(("stop".into(), String::new())),
    };
    let stops = vec!["缓存！".to_string(), "缓存".to_string()];

    let (json_stop, json_stop_text, _, json_stop_log) = run_scripted_stream(
        stop_script.clone(),
        stops.clone(),
        Some(Arc::clone(&tok.engine)),
        false,
    )
    .await;
    let (sse_stop, sse_stop_text, sse_stop_chunks, sse_stop_log) = run_scripted_stream(
        stop_script,
        stops,
        Some(Arc::clone(&tok.engine)),
        true,
    )
    .await;

    assert_eq!(json_stop, sse_stop);
    assert_eq!(json_stop_text, "你好世界，分页KV");
    assert_eq!(sse_stop_text, "你好世界，分页KV");
    assert_eq!(json_stop_log.acks, sse_stop_log.acks);
    assert!(json_stop_log.cancels.iter().any(|r| r == "stop_sequence"));
    assert!(sse_stop_log.cancels.iter().any(|r| r == "stop_sequence"));
    for chunk in &sse_stop_chunks {
        assert!(!chunk.contains('\u{FFFD}'));
        assert!(!chunk.contains('缓'));
        assert!(!chunk.contains('存'));
    }

    let DriveResult::Completed(outcome) = json_stop else {
        panic!("expected Completed on stop case");
    };
    assert_eq!(outcome.finish_reason, "stop");
    assert_eq!(outcome.usage.completion_tokens, json_stop_log.acks.len());
}

#[test]
fn processor_synthesizes_error_on_worker_error_and_unexpected_eof() {
    let mut p1 = OutputProcessor::new(StopMatcher::new(vec![]), None);
    let step = p1.process_event(Some(RequestEvent::Error {
        code: "capacity_exhausted".into(),
        message: "kv full".into(),
    }));
    assert!(p1.is_terminated());
    assert_eq!(
        step,
        OutputStep::Error(OutputError {
            code: "capacity_exhausted".into(),
            message: "kv full".into(),
        })
    );

    let mut p2 = OutputProcessor::new(StopMatcher::new(vec![]), None);
    let step = p2.process_event(None);
    assert!(p2.is_terminated());
    assert_eq!(
        step,
        OutputStep::Error(OutputError {
            code: "worker_disconnected".into(),
            message: "worker stream terminated unexpectedly".into(),
        })
    );
}
