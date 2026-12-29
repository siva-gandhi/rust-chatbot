#![allow(async_fn_in_trait)]

use reqwest::Url;
use rust_chatbot::{
    api::{
        ApiError, ChatClient, ExtractedToken, StreamOutcome, TokenSink, backoff,
        build_gemini_request, extract_gemini_token, extract_openai_token, gemini_stream_url,
        handle_event, handle_event_with, parse_http_date,
    },
    config::{Config, ProviderKind},
    history::Message,
    sse::SseEvent,
};
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

struct CollectingSink(Vec<String>);

impl TokenSink for CollectingSink {
    async fn write_token(&mut self, token: &str) -> io::Result<()> {
        self.0.push(token.to_string());
        Ok(())
    }
}

fn outcome() -> StreamOutcome {
    StreamOutcome {
        reply: String::new(),
        done: false,
        finished: false,
        truncated: false,
        max_reply_bytes: 0,
        warning: None,
    }
}

#[tokio::test]
async fn handle_event_accumulates_tokens_and_stops_on_done() {
    let mut out = outcome();
    let mut sink = CollectingSink(Vec::new());
    handle_event(
        SseEvent::Data(r#"{"choices":[{"delta":{"content":"Hello"}}]}"#.to_string()),
        &mut out,
        &mut sink,
    )
    .await
    .unwrap();
    handle_event(
        SseEvent::Data(r#"{"choices":[{"delta":{"content":" world"}}]}"#.to_string()),
        &mut out,
        &mut sink,
    )
    .await
    .unwrap();
    handle_event(SseEvent::Data("[DONE]".to_string()), &mut out, &mut sink)
        .await
        .unwrap();
    assert_eq!(out.reply, "Hello world");
    assert!(out.done);
    assert_eq!(sink.0, vec!["Hello", " world"]);
    assert!(out.warning.is_none());
}

#[tokio::test]
async fn handle_event_warns_on_malformed_json_and_ignores_non_data() {
    let mut out = outcome();
    let mut sink = CollectingSink(Vec::new());
    handle_event(SseEvent::Data("not json".to_string()), &mut out, &mut sink)
        .await
        .unwrap();
    handle_event(
        SseEvent::Comment("keep-alive".to_string()),
        &mut out,
        &mut sink,
    )
    .await
    .unwrap();
    assert!(out.warning.is_some());
    assert!(out.reply.is_empty());
    assert!(sink.0.is_empty());
}

#[tokio::test]
async fn handle_event_caps_reply_and_stops() {
    let mut out = outcome();
    out.max_reply_bytes = 5;
    let mut sink = CollectingSink(Vec::new());
    handle_event(
        SseEvent::Data(r#"{"choices":[{"delta":{"content":"Hello"}}]}"#.to_string()),
        &mut out,
        &mut sink,
    )
    .await
    .unwrap();
    handle_event(
        SseEvent::Data(r#"{"choices":[{"delta":{"content":" world"}}]}"#.to_string()),
        &mut out,
        &mut sink,
    )
    .await
    .unwrap();
    assert_eq!(out.reply, "Hello");
    assert!(out.truncated);
    assert!(out.done);
    assert!(out.warning.unwrap().contains("truncated"));
    assert_eq!(sink.0, vec!["Hello"]);
}

#[test]
fn gemini_extractor_joins_text_parts() {
    let chunk = r#"{"candidates":[{"content":{"parts":[{"text":"Hello"},{"text":" world"}],"role":"model"}}]}"#;
    assert_eq!(
        extract_gemini_token(chunk).unwrap(),
        Some(ExtractedToken {
            text: "Hello world".to_string(),
            warning: None,
            finished: false,
        })
    );
    // Usage-only / empty chunks carry no text.
    assert_eq!(extract_gemini_token("{}").unwrap(), None);
    assert_eq!(extract_gemini_token(r#"{"candidates":[]}"#).unwrap(), None);
}

#[tokio::test]
async fn gemini_events_accumulate_without_done_sentinel() {
    let mut out = outcome();
    let mut sink = CollectingSink(Vec::new());
    for data in [
        r#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#,
        r#"{"candidates":[{"content":{"parts":[{"text":"!"}]}}]}"#,
        r#"{"candidates":[{"content":{},"finishReason":"STOP"}]}"#,
    ] {
        handle_event_with(
            SseEvent::Data(data.to_string()),
            &mut out,
            &mut sink,
            extract_gemini_token,
        )
        .await
        .unwrap();
    }
    assert_eq!(out.reply, "Hi!");
    assert_eq!(sink.0, vec!["Hi", "!"]);
    assert!(out.finished);
    assert!(out.warning.is_none());
}

#[test]
fn gemini_request_maps_system_and_assistant_roles() {
    let body = build_gemini_request(&[
        Message::new("system", "Be brief"),
        Message::new("user", "hello"),
        Message::new("assistant", "hi there"),
        Message::new("user", "again"),
    ]);
    assert_eq!(
        body["systemInstruction"]["parts"][0]["text"],
        serde_json::json!("Be brief")
    );
    let roles: Vec<&str> = body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["role"].as_str())
        .collect();
    assert_eq!(roles, vec!["user", "model", "user"]);
    assert_eq!(
        body["contents"][1]["parts"][0]["text"],
        serde_json::json!("hi there")
    );
}

#[test]
fn gemini_stream_url_appends_model_and_sse_query() {
    let base = Url::parse("https://generativelanguage.googleapis.com/v1beta/").unwrap();
    let url = gemini_stream_url(&base, "gemini-2.0-flash").unwrap();
    assert_eq!(
        url.as_str(),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse"
    );
}

#[test]
fn openai_extractor_handles_content_parts_and_missing_choices() {
    assert_eq!(
        extract_openai_token(
            r#"{"choices":[{"delta":{"content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}}]}"#
        )
        .unwrap()
        .unwrap()
        .text,
        "Hello"
    );
    assert_eq!(
        extract_openai_token(r#"{"usage":{"total_tokens":3}}"#).unwrap(),
        None
    );
}

#[test]
fn openai_extractor_surfaces_stream_errors_refusals_and_filters() {
    let err = extract_openai_token(r#"{"error":{"message":"overloaded"}}"#).unwrap_err();
    assert!(err.contains("overloaded"), "{err}");

    let refusal = extract_openai_token(r#"{"choices":[{"delta":{"refusal":"I can't"}}]}"#)
        .unwrap()
        .unwrap();
    assert_eq!(refusal.text, "I can't");
    assert!(refusal.warning.unwrap().contains("refused"));

    let filtered =
        extract_openai_token(r#"{"choices":[{"delta":{},"finish_reason":"content_filter"}]}"#)
            .unwrap()
            .unwrap();
    assert!(filtered.text.is_empty());
    assert!(filtered.warning.unwrap().contains("content filter"));
}

#[test]
fn gemini_extractor_surfaces_errors_blocks_and_finish_reasons() {
    assert!(
        extract_gemini_token(r#"{"error":{"message":"bad key","status":"UNAUTHENTICATED"}}"#)
            .unwrap_err()
            .contains("bad key")
    );
    assert!(
        extract_gemini_token(r#"{"promptFeedback":{"blockReason":"SAFETY"}}"#)
            .unwrap_err()
            .contains("SAFETY")
    );
    // Blocked with no text: surfaced as a warning-carrying token, not a panic/None.
    let blocked = extract_gemini_token(r#"{"candidates":[{"finishReason":"SAFETY"}]}"#)
        .unwrap()
        .unwrap();
    assert!(blocked.text.is_empty());
    assert!(blocked.warning.unwrap().contains("SAFETY"));
    assert!(blocked.finished);

    // Partial text with a non-STOP finish is kept but flagged incomplete.
    for reason in ["SAFETY", "MAX_TOKENS"] {
        let chunk = format!(
            r#"{{"candidates":[{{"content":{{"parts":[{{"text":"partial"}}]}},"finishReason":"{reason}"}}]}}"#
        );
        let got = extract_gemini_token(&chunk).unwrap().unwrap();
        assert_eq!(got.text, "partial");
        assert!(got.warning.unwrap().contains(reason));
        assert!(got.finished);
    }
}

#[test]
fn http_date_parses_to_epoch() {
    assert_eq!(
        parse_http_date("Wed, 21 Oct 2015 07:28:00 GMT"),
        Some(UNIX_EPOCH + Duration::from_secs(1_445_412_480))
    );
    assert_eq!(parse_http_date("not a date"), None);
}

#[test]
fn http_date_rejects_invalid_and_hostile_values_without_panicking() {
    // Huge hour used to overflow-panic on the multiply.
    assert_eq!(
        parse_http_date("Wed, 21 Oct 2015 3000000000000000:00:00 GMT"),
        None
    );
    assert_eq!(parse_http_date("Wed, 99 Jan 2015 07:28:00 GMT"), None);
    assert_eq!(parse_http_date("Wed, 31 Feb 2015 07:28:00 GMT"), None);
    assert_eq!(parse_http_date("Sun, 29 Feb 2015 07:28:00 GMT"), None); // not a leap year
    assert!(parse_http_date("Mon, 29 Feb 2016 07:28:00 GMT").is_some()); // leap year
    assert_eq!(parse_http_date("Wed, 21 Oct 2015 24:00:00 GMT"), None);
    assert_eq!(parse_http_date("Wed, 21 Oct 2015 07:60:00 GMT"), None);
    assert_eq!(parse_http_date("Wed, 21 Oct 2015 07:28:00 PST"), None);
}

#[test]
fn backoff_respects_retry_after_and_is_capped() {
    assert_eq!(
        backoff(0, Some(Duration::from_secs(45))),
        Duration::from_secs(45)
    );
    assert_eq!(
        backoff(0, Some(Duration::from_secs(120))),
        Duration::from_secs(120)
    );
    assert_eq!(
        backoff(0, Some(Duration::from_secs(9999))),
        Duration::from_secs(120)
    );
    assert!(backoff(0, None) >= Duration::from_millis(500));
    assert!(backoff(0, None) < Duration::from_millis(750));
    assert!(backoff(10, None) <= Duration::from_secs(8));
}

// ---- Mock-server integration tests (real HTTP through ChatClient) ----

fn http_response(status_line: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// Serve `responses` (raw HTTP) on one ephemeral port, in order, counting
/// requests. Only suitable for the small request/response sizes used here.
async fn spawn_server(responses: Vec<String>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let counter = count.clone();
    tokio::spawn(async move {
        for response in responses {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            counter.fetch_add(1, Ordering::SeqCst);
            // Drain the request (headers + small JSON body). The client has
            // already sent it all; a short idle timeout ends the drain.
            let mut buf = [0u8; 8192];
            loop {
                match tokio::time::timeout(Duration::from_millis(150), socket.read(&mut buf)).await
                {
                    Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                    Ok(Ok(_)) => {}
                }
            }
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    (format!("http://{addr}/v1/chat/completions"), count)
}

fn test_config(url: &str, provider: ProviderKind, max_input_bytes: usize) -> Config {
    Config {
        provider,
        api_key: "test-key".to_string(),
        api_url: Url::parse(url).unwrap(),
        model: "test-model".to_string(),
        system_prompt: "sys".to_string(),
        max_history: 20,
        max_history_bytes: 128 * 1024,
        max_input_bytes,
        connect_timeout: Duration::from_secs(5),
        stream_timeout: Duration::from_secs(10),
        max_retries: 2,
    }
}

fn test_messages() -> Vec<Message> {
    vec![Message::new("system", "sys"), Message::new("user", "hello")]
}

#[tokio::test]
async fn retries_500_then_streams_reply() {
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\
               data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\
               data: [DONE]\n";
    let (url, count) = spawn_server(vec![
        http_response("500 Internal Server Error", "boom"),
        http_response("200 OK", sse),
    ])
    .await;
    let client = ChatClient::new(test_config(&url, ProviderKind::Ollama, 1024)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let outcome = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap();
    assert_eq!(outcome.reply, "Hello");
    assert!(outcome.done);
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn does_not_retry_401() {
    let (url, count) = spawn_server(vec![http_response("401 Unauthorized", "bad key")]).await;
    let client = ChatClient::new(test_config(&url, ProviderKind::Ollama, 1024)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let err = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ApiError::HttpStatus { status: 401, .. }),
        "{err:?}"
    );
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn retry_after_beyond_cap_fails_immediately() {
    let resp = http_response("429 Too Many Requests", "slow down").replace(
        "Connection: close",
        "Retry-After: 9999\r\nConnection: close",
    );
    let (url, count) = spawn_server(vec![resp]).await;
    let client = ChatClient::new(test_config(&url, ProviderKind::Ollama, 1024)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let err = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ApiError::HttpStatus { status: 429, .. }),
        "{err:?}"
    );
    assert_eq!(count.load(Ordering::SeqCst), 1, "must not wait/retry");
}

#[tokio::test]
async fn error_body_is_capped_and_sanitized() {
    let body = format!("\u{1b}[31m{}", "x".repeat(10_000));
    let resp = http_response("500 Internal Server Error", &body)
        .replace("Connection: close", "Retry-After: 0\r\nConnection: close");
    // 2 retries => 3 attempts, all 500.
    let (url, count) = spawn_server(vec![resp.clone(), resp.clone(), resp]).await;
    let client = ChatClient::new(test_config(&url, ProviderKind::Ollama, 1024)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let err = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap_err();
    match err {
        ApiError::HttpStatus { status: 500, body } => {
            assert!(body.len() < 5000, "body should be capped: {}", body.len());
            assert!(!body.contains('\u{1b}'), "ANSI escapes must be stripped");
            assert!(body.contains("[truncated]"), "{body}");
        }
        other => panic!("expected HttpStatus 500, got {other:?}"),
    }
    assert_eq!(count.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn streaming_reply_is_capped_at_max_input_bytes() {
    // Second chunk is larger than the cap left after "Hello".
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
               data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\
               data: [DONE]\n";
    let (url, _count) = spawn_server(vec![http_response("200 OK", sse)]).await;
    let client = ChatClient::new(test_config(&url, ProviderKind::Ollama, 5)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let outcome = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap();
    assert_eq!(outcome.reply, "Hello");
    assert!(outcome.truncated);
    assert!(outcome.warning.unwrap().contains("truncated"));
}

#[tokio::test]
async fn gemini_premature_eof_warns() {
    let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi\"}]}}]}\n";
    let (url, _count) = spawn_server(vec![http_response("200 OK", sse)]).await;
    let base = url.replace("/v1/chat/completions", "/v1beta");
    let client = ChatClient::new(test_config(&base, ProviderKind::Gemini, 1024)).unwrap();
    let mut sink = CollectingSink(Vec::new());
    let outcome = client
        .stream_reply(&test_messages(), &mut sink)
        .await
        .unwrap();
    assert_eq!(outcome.reply, "Hi");
    assert!(
        outcome.warning.unwrap().contains("finish reason"),
        "expected premature-EOF warning"
    );
}
