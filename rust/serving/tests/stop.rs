use kestrel_serving::{StopMatchResult, StopMatcher};

#[test]
fn cross_token_stop_never_leaks_and_streams_unrelated_text_immediately() {
    let mut m = StopMatcher::new(vec!["STOP".into()]);
    assert_eq!(
        m.push("hello "),
        StopMatchResult {
            delta: "hello ".into(),
            matched: false
        }
    );
    assert_eq!(m.push("S").delta, "");
    assert_eq!(m.push("T").delta, "");
    assert_eq!(m.push("O").delta, "");
    assert_eq!(
        m.push("P"),
        StopMatchResult {
            delta: "".into(),
            matched: true
        }
    );
}

#[test]
fn overlapping_stops_choose_earliest_match() {
    let mut m = StopMatcher::new(vec!["bc".into(), "abc".into()]);
    assert_eq!(m.push("a").delta, "");
    assert_eq!(m.push("b").delta, "");
    assert_eq!(
        m.push("c"),
        StopMatchResult {
            delta: "".into(),
            matched: true
        }
    );
}

#[test]
fn utf8_replacement_holdback_and_unmatched_flush() {
    let mut m = StopMatcher::new(vec!["a中".into()]);
    assert_eq!(m.push("x").delta, "x");
    assert_eq!(m.push("a\u{FFFD}").delta, "");
    // Replace fragment cleanly in a detokenizer-style stream that emits completed char:
    let mut m2 = StopMatcher::new(vec!["STOP".into()]);
    assert_eq!(m2.push("a").delta, "a");
    assert_eq!(m2.push("ST").delta, "");
    assert_eq!(
        m2.finalize(""),
        StopMatchResult {
            delta: "ST".into(),
            matched: false
        }
    );
}
