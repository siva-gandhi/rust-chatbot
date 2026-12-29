use rust_chatbot::sse::{MAX_SSE_LINE_BYTES, SseError, SseEvent, SseParser};

#[test]
fn parses_crlf_and_space_variants() {
    let mut parser = SseParser::default();
    let events = parser
        .feed(b"data: {\"a\":1}\r\ndata:{\"a\":2}\n: keep-alive\r\nevent: message\n\n")
        .unwrap();
    assert_eq!(
        events,
        vec![
            SseEvent::Data("{\"a\":1}".to_string()),
            SseEvent::Data("{\"a\":2}".to_string()),
            SseEvent::Comment(" keep-alive".to_string()),
        ]
    );
}

#[test]
fn handles_utf8_split_across_chunks() {
    let mut parser = SseParser::default();
    let line = "data: héllo 🌍\n".as_bytes();
    let split = 9; // splits the multi-byte é
    let mut events = parser.feed(&line[..split]).unwrap();
    events.extend(parser.feed(&line[split..]).unwrap());
    assert_eq!(events, vec![SseEvent::Data("héllo 🌍".to_string())]);
}

#[test]
fn handles_final_line_without_newline() {
    let mut parser = SseParser::default();
    assert_eq!(parser.feed(b"data: [DONE]").unwrap(), vec![]);
    assert_eq!(
        parser.finish().unwrap(),
        vec![SseEvent::Data("[DONE]".to_string())]
    );
}

#[test]
fn detects_oversized_incomplete_line() {
    let mut parser = SseParser::default();
    let err = parser
        .feed(&vec![b'x'; MAX_SSE_LINE_BYTES + 1])
        .unwrap_err();
    assert!(matches!(err, SseError::LineTooLong));
}

#[test]
fn detects_oversized_complete_line() {
    // Regression: the limit used to apply only to incomplete lines, so a
    // >1 MiB line arriving in one chunk (with its newline) was accepted.
    let mut parser = SseParser::default();
    let mut line = b"data: ".to_vec();
    line.extend(vec![b'x'; MAX_SSE_LINE_BYTES + 1]);
    line.push(b'\n');
    let err = parser.feed(&line).unwrap_err();
    assert!(matches!(err, SseError::LineTooLong));
}

#[test]
fn long_line_in_many_small_chunks_still_parses() {
    let mut parser = SseParser::default();
    let payload = "x".repeat(200_000);
    let line = format!("data: {payload}\n");
    let mut events = Vec::new();
    for chunk in line.as_bytes().chunks(1024) {
        events.extend(parser.feed(chunk).unwrap());
    }
    assert_eq!(events, vec![SseEvent::Data(payload)]);
}

#[test]
fn buffers_across_chunk_boundaries_without_newline() {
    let mut parser = SseParser::default();
    assert!(parser.feed(b"data: hel").unwrap().is_empty());
    assert_eq!(
        parser.feed(b"lo\n").unwrap(),
        vec![SseEvent::Data("hello".to_string())]
    );
}
