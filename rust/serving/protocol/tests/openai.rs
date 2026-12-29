use kestrel_proto::ChatCompletionRequest;

#[test]
fn validates_stop_and_sampling_bounds() {
    let ok: ChatCompletionRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"stop":"END","top_p":0.9,"top_k":4}"#,
    )
    .unwrap();
    let validated = ok.validate().unwrap();
    assert_eq!(validated.stop, vec!["END"]);
    assert_eq!(validated.max_tokens, 256);

    let empty_msgs: ChatCompletionRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
    assert!(empty_msgs.validate().is_err());

    let bad_stop: ChatCompletionRequest =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}],"stop":[""]}"#)
            .unwrap();
    assert!(bad_stop.validate().is_err());

    let bad_top_p: ChatCompletionRequest =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#)
            .unwrap();
    assert!(bad_top_p.validate().is_err());
}
