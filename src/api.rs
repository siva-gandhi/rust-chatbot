use crate::{
    config::{Config, ProviderKind},
    history::Message,
    sse::{SseEvent, SseParser},
};
use reqwest::{Response, StatusCode, Url, header::RETRY_AFTER};
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    fmt, io,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::time::sleep;

/// Maximum bytes of an error-response body kept for display.
const MAX_ERROR_BODY_BYTES: usize = 4096;
/// Longest `Retry-After` delay we are willing to actually wait. A server
/// asking for longer gets an immediate error instead of burning retries.
pub const MAX_RETRY_AFTER: Duration = Duration::from_secs(120);

#[allow(async_fn_in_trait)]
pub trait TokenSink {
    async fn write_token(&mut self, token: &str) -> io::Result<()>;
}

#[derive(Debug)]
pub enum ApiError {
    Output(io::Error),
    Request(String),
    HttpStatus { status: u16, body: String },
    Stream(String),
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Output(e) => write!(f, "output error: {e}"),
            Self::Request(msg) => write!(f, "request error: {msg}"),
            Self::HttpStatus { status, body } => write!(f, "API error (HTTP {status}): {body}"),
            Self::Stream(msg) => write!(f, "stream error: {msg}"),
        }
    }
}

impl Error for ApiError {}

impl From<io::Error> for ApiError {
    fn from(err: io::Error) -> Self {
        Self::Output(err)
    }
}

#[derive(Debug)]
pub struct StreamOutcome {
    pub reply: String,
    pub done: bool,
    /// Provider signalled a finish reason (Gemini). Completion without one
    /// is treated as a premature end of stream.
    pub finished: bool,
    pub truncated: bool,
    /// Cap on accumulated `reply` bytes; 0 means unlimited. Enforced while
    /// streaming so a runaway server cannot grow memory without bound.
    pub max_reply_bytes: usize,
    pub warning: Option<String>,
}

impl StreamOutcome {
    fn set_warning(&mut self, warning: impl Into<String>) {
        let warning = warning.into();
        match &mut self.warning {
            None => self.warning = Some(warning),
            Some(existing) if !existing.contains(&warning) => {
                existing.push_str("; ");
                existing.push_str(&warning);
            }
            Some(_) => {}
        }
    }
}

/// One unit of streamed text from a provider, plus any non-fatal warning
/// attached to it (e.g. Gemini's `MAX_TOKENS`/`SAFETY` finish reasons).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedToken {
    pub text: String,
    pub warning: Option<String>,
    pub finished: bool,
}

impl ExtractedToken {
    fn new(text: String) -> Self {
        Self {
            text,
            warning: None,
            finished: false,
        }
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Delta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct Delta {
    content: Option<DeltaContent>,
    #[serde(default)]
    refusal: Option<String>,
}

/// Some OpenAI-compatible servers stream content as text parts instead of a plain string.
#[derive(Deserialize)]
#[serde(untagged)]
enum DeltaContent {
    Text(String),
    Parts(Vec<DeltaPart>),
}

#[derive(Deserialize)]
struct DeltaPart {
    text: Option<String>,
}

#[derive(Serialize)]
struct GeminiRequest {
    contents: Vec<GeminiContent>,
    #[serde(rename = "systemInstruction", skip_serializing_if = "Option::is_none")]
    system_instruction: Option<GeminiContent>,
}

#[derive(Serialize)]
struct GeminiContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    parts: Vec<GeminiPart>,
}

#[derive(Serialize)]
struct GeminiPart {
    text: String,
}

#[derive(Deserialize)]
struct GeminiChunk {
    candidates: Option<Vec<GeminiCandidate>>,
    #[serde(rename = "promptFeedback")]
    prompt_feedback: Option<GeminiPromptFeedback>,
    error: Option<GeminiError>,
}

#[derive(Deserialize)]
struct GeminiPromptFeedback {
    #[serde(rename = "blockReason")]
    block_reason: Option<String>,
}

#[derive(Deserialize)]
struct GeminiError {
    message: Option<String>,
    status: Option<String>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiResponseContent>,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct GeminiResponseContent {
    parts: Option<Vec<GeminiPartResponse>>,
}

#[derive(Deserialize)]
struct GeminiPartResponse {
    text: Option<String>,
}

/// Translate internal messages to a Gemini `streamGenerateContent` body:
/// system messages become `systemInstruction`, assistant turns become `model`.
pub fn build_gemini_request(messages: &[Message]) -> serde_json::Value {
    let mut system_texts = Vec::new();
    let mut contents = Vec::new();
    for message in messages {
        match message.role.as_str() {
            "system" => system_texts.push(message.content.clone()),
            "assistant" => contents.push(GeminiContent {
                role: Some("model".to_string()),
                parts: vec![GeminiPart {
                    text: message.content.clone(),
                }],
            }),
            _ => contents.push(GeminiContent {
                role: Some("user".to_string()),
                parts: vec![GeminiPart {
                    text: message.content.clone(),
                }],
            }),
        }
    }
    let system_instruction = if system_texts.is_empty() {
        None
    } else {
        Some(GeminiContent {
            role: None,
            parts: vec![GeminiPart {
                text: system_texts.join("\n\n"),
            }],
        })
    };
    // Serializing strings/vectors cannot fail in practice; fall back to an
    // empty object (which the API rejects with a clear 400) rather than panic.
    serde_json::to_value(GeminiRequest {
        contents,
        system_instruction,
    })
    .unwrap_or_else(|_| serde_json::json!({}))
}

/// Streaming endpoint for a Gemini model under the configured API base URL.
///
/// The base is normally `https://generativelanguage.googleapis.com/v1beta`;
/// a base already ending in `:streamGenerateContent` is used as-is. The model
/// is appended as a single path segment, so characters such as `/` or `?` in
/// it are percent-encoded instead of mangling the URL structure.
pub fn gemini_stream_url(base: &Url, model: &str) -> Result<Url, ApiError> {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    if !url
        .path()
        .trim_end_matches('/')
        .ends_with(":streamGenerateContent")
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| ApiError::Request("Gemini API_URL cannot be a base URL".to_string()))?;
        segments.pop_if_empty();
        segments.extend(["models", &format!("{model}:streamGenerateContent")]);
    }
    url.query_pairs_mut().append_pair("alt", "sse");
    Ok(url)
}

pub struct ChatClient {
    config: Config,
    client: reqwest::Client,
}

impl ChatClient {
    pub fn new(config: Config) -> Result<Self, ApiError> {
        let client = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.stream_timeout)
            // API endpoints should not redirect; following a redirect with a
            // POST would silently re-issue the request elsewhere.
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("rust-chatbot/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| ApiError::Request(e.to_string()))?;
        Ok(Self { config, client })
    }

    /// Send the conversation and stream tokens to `sink` as they arrive.
    ///
    /// Request-level failures are retried before any output is emitted; errors
    /// during streaming return the partial reply with a warning instead of
    /// retrying (which would duplicate already-printed tokens).
    pub async fn stream_reply<S: TokenSink>(
        &self,
        messages: &[Message],
        sink: &mut S,
    ) -> Result<StreamOutcome, ApiError> {
        match self.config.provider {
            ProviderKind::OpenAiCompatible | ProviderKind::Ollama => {
                let body = ChatRequest {
                    model: &self.config.model,
                    messages,
                    stream: true,
                };
                let response = self
                    .send_with_retries(|| {
                        self.client
                            .post(self.config.api_url.clone())
                            .header("Accept", "text/event-stream")
                            .bearer_auth(&self.config.api_key)
                            .json(&body)
                    })
                    .await?;
                self.read_stream(response, sink, extract_openai_token, true)
                    .await
            }
            ProviderKind::Gemini => {
                let body = build_gemini_request(messages);
                let url = gemini_stream_url(&self.config.api_url, &self.config.model)?;
                let response = self
                    .send_with_retries(|| {
                        self.client
                            .post(url.clone())
                            .header("Accept", "text/event-stream")
                            .header("x-goog-api-key", &self.config.api_key)
                            .json(&body)
                    })
                    .await?;
                self.read_stream(response, sink, extract_gemini_token, false)
                    .await
            }
        }
    }

    async fn send_with_retries<F>(&self, mut make_request: F) -> Result<Response, ApiError>
    where
        F: FnMut() -> reqwest::RequestBuilder,
    {
        let mut attempt = 0;

        loop {
            let result = make_request().send().await;

            match result {
                Ok(response) if response.status().is_success() => return Ok(response),
                Ok(response) => {
                    let status = response.status();
                    let retry_after = parse_retry_after(response.headers().get(RETRY_AFTER));
                    let body_text = read_capped_body(response).await;
                    let retryable =
                        status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                    if retryable && attempt < self.config.max_retries {
                        // If the server asks us to wait longer than we are
                        // willing to, fail now with its message instead of
                        // burning the remaining retries.
                        if matches!(retry_after, Some(delay) if delay > MAX_RETRY_AFTER) {
                            return Err(ApiError::HttpStatus {
                                status: status.as_u16(),
                                body: body_text,
                            });
                        }
                        let delay = backoff(attempt, retry_after);
                        eprintln!(
                            "Warning: HTTP {status}, retrying in {:.1}s ({}/{})",
                            delay.as_secs_f32(),
                            attempt + 1,
                            self.config.max_retries
                        );
                        sleep(delay).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(ApiError::HttpStatus {
                        status: status.as_u16(),
                        body: body_text,
                    });
                }
                Err(e) => {
                    // Only transient transport failures are worth another
                    // attempt. (Note a timeout is ambiguous for a
                    // non-idempotent POST — the server may have processed
                    // it — but a connect failure certainly has not.)
                    let retryable = e.is_connect() || e.is_timeout() || e.is_body();
                    if retryable && attempt < self.config.max_retries {
                        let delay = backoff(attempt, None);
                        eprintln!(
                            "Warning: request failed ({e}), retrying in {:.1}s ({}/{})",
                            delay.as_secs_f32(),
                            attempt + 1,
                            self.config.max_retries
                        );
                        sleep(delay).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(ApiError::Request(e.to_string()));
                }
            }
        }
    }

    async fn read_stream<S: TokenSink, F>(
        &self,
        mut response: Response,
        sink: &mut S,
        extract: F,
        expect_done_sentinel: bool,
    ) -> Result<StreamOutcome, ApiError>
    where
        F: Fn(&str) -> Result<Option<ExtractedToken>, String>,
    {
        let mut parser = SseParser::default();
        let mut outcome = StreamOutcome {
            reply: String::new(),
            done: false,
            finished: false,
            truncated: false,
            // The stored reply is truncated to this size anyway; cap the
            // in-memory accumulation (and emitted output) at the same point.
            max_reply_bytes: self.config.max_input_bytes,
            warning: None,
        };

        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => match parser.feed(&chunk) {
                    Ok(events) => {
                        for event in events {
                            handle_event_with(event, &mut outcome, sink, &extract).await?;
                            if outcome.done {
                                break;
                            }
                        }
                        if outcome.done {
                            break;
                        }
                    }
                    Err(e) => {
                        // Keep any partial reply collected so far.
                        outcome.set_warning(format!("stream interrupted: {e}"));
                        break;
                    }
                },
                Ok(None) => break,
                Err(e) => {
                    outcome.set_warning(format!("stream interrupted: {e}"));
                    break;
                }
            }
        }

        if !outcome.done {
            match parser.finish() {
                Ok(events) => {
                    for event in events {
                        handle_event_with(event, &mut outcome, sink, &extract).await?;
                        if outcome.done {
                            break;
                        }
                    }
                }
                Err(e) => outcome.set_warning(format!("stream interrupted: {e}")),
            }
        }

        if outcome.warning.is_none() && !outcome.done {
            if expect_done_sentinel && !outcome.finished {
                outcome.set_warning("stream ended without [DONE]");
            } else if !expect_done_sentinel && !outcome.finished {
                outcome.set_warning("stream ended without a finish reason");
            }
        }

        Ok(outcome)
    }
}

/// Read at most `MAX_ERROR_BODY_BYTES` of an error body, replacing control
/// characters (e.g. ANSI escapes from a hostile/compromised server) so the
/// body is safe to print to a terminal.
async fn read_capped_body(mut response: Response) -> String {
    let mut buf: Vec<u8> = Vec::new();
    let mut read_error = false;
    while buf.len() <= MAX_ERROR_BODY_BYTES {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let take = (MAX_ERROR_BODY_BYTES + 1 - buf.len()).min(chunk.len());
                buf.extend_from_slice(&chunk[..take]);
            }
            Ok(None) => break,
            Err(e) => {
                if buf.is_empty() {
                    return format!("<failed to read error body: {e}>");
                }
                read_error = true;
                break;
            }
        }
    }
    let truncated = buf.len() > MAX_ERROR_BODY_BYTES || read_error;
    if buf.len() > MAX_ERROR_BODY_BYTES {
        buf.truncate(MAX_ERROR_BODY_BYTES);
    }
    let text: String = String::from_utf8_lossy(&buf)
        .chars()
        .map(|c| {
            if c.is_control() && !matches!(c, '\n' | '\r' | '\t') {
                '\u{fffd}'
            } else {
                c
            }
        })
        .collect();
    if truncated {
        format!("{text}…[truncated]")
    } else {
        text
    }
}

/// Extract a text token from one OpenAI-compatible streaming chunk.
pub fn extract_openai_token(data: &str) -> Result<Option<ExtractedToken>, String> {
    let parsed: StreamChunk = serde_json::from_str(data).map_err(|e| e.to_string())?;
    if let Some(error) = &parsed.error {
        if !error.is_null() {
            return Err(format!(
                "OpenAI stream error: {}",
                describe_error_value(error)
            ));
        }
    }
    let Some(choice) = parsed.choices.first() else {
        return Ok(None);
    };
    let mut text = match choice.delta.content.as_ref() {
        Some(DeltaContent::Text(text)) => text.clone(),
        Some(DeltaContent::Parts(parts)) => parts
            .iter()
            .filter_map(|part| part.text.as_deref())
            .collect(),
        None => String::new(),
    };
    let mut warnings: Vec<String> = Vec::new();
    if let Some(refusal) = choice.delta.refusal.as_deref().filter(|r| !r.is_empty()) {
        text.push_str(refusal);
        warnings.push("the model refused part of this response".to_string());
    }
    match choice.finish_reason.as_deref() {
        Some("content_filter") => {
            warnings.push("the response was stopped by a content filter".to_string())
        }
        Some("length") => {
            warnings.push("the response may be truncated (length limit reached)".to_string())
        }
        _ => {}
    }
    if text.is_empty() && warnings.is_empty() {
        return Ok(None);
    }
    Ok(Some(ExtractedToken {
        text,
        warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
        finished: false,
    }))
}

fn describe_error_value(error: &serde_json::Value) -> String {
    if let Some(message) = error.get("message").and_then(|v| v.as_str()) {
        return message.to_string();
    }
    if let Some(message) = error.as_str() {
        return message.to_string();
    }
    error.to_string()
}

/// Extract a text token from one Gemini streaming chunk.
pub fn extract_gemini_token(data: &str) -> Result<Option<ExtractedToken>, String> {
    let parsed: GeminiChunk = serde_json::from_str(data).map_err(|e| e.to_string())?;
    if let Some(error) = &parsed.error {
        let detail = error.message.as_deref().unwrap_or("unknown error");
        return Err(match &error.status {
            Some(status) => format!("Gemini error ({status}): {detail}"),
            None => format!("Gemini error: {detail}"),
        });
    }
    if let Some(reason) = parsed
        .prompt_feedback
        .as_ref()
        .and_then(|fb| fb.block_reason.as_deref())
    {
        return Err(format!("Gemini blocked the prompt ({reason})"));
    }
    let Some(candidate) = parsed.candidates.as_ref().and_then(|c| c.first()) else {
        return Ok(None);
    };
    let text: String = candidate
        .content
        .as_ref()
        .and_then(|content| content.parts.as_deref())
        .unwrap_or(&[])
        .iter()
        .filter_map(|part| part.text.as_deref())
        .collect();
    let mut extracted = ExtractedToken::new(text);
    if let Some(reason) = candidate.finish_reason.as_deref() {
        extracted.finished = true;
        if reason != "STOP" {
            extracted.warning = Some(format!(
                "Gemini finished with {reason}; the reply may be incomplete"
            ));
        }
    }
    if extracted.text.is_empty() && extracted.warning.is_none() && !extracted.finished {
        return Ok(None);
    }
    Ok(Some(extracted))
}

/// Handle one parsed SSE event (OpenAI-compatible format).
pub async fn handle_event<S: TokenSink>(
    event: SseEvent,
    outcome: &mut StreamOutcome,
    sink: &mut S,
) -> Result<(), ApiError> {
    handle_event_with(event, outcome, sink, extract_openai_token).await
}

/// Handle one parsed SSE event using a provider-specific chunk extractor.
pub async fn handle_event_with<S: TokenSink, F>(
    event: SseEvent,
    outcome: &mut StreamOutcome,
    sink: &mut S,
    extract: F,
) -> Result<(), ApiError>
where
    F: Fn(&str) -> Result<Option<ExtractedToken>, String>,
{
    let SseEvent::Data(data) = event else {
        return Ok(());
    };
    if data.trim() == "[DONE]" {
        outcome.done = true;
        return Ok(());
    }

    match extract(&data) {
        Ok(Some(extracted)) => {
            if extracted.finished {
                outcome.finished = true;
            }
            if let Some(warning) = extracted.warning {
                outcome.set_warning(warning);
            }
            if !extracted.text.is_empty() {
                let (token, overflowed) = cap_token(outcome, &extracted.text);
                if !token.is_empty() {
                    sink.write_token(token).await?;
                    outcome.reply.push_str(token);
                }
                if overflowed {
                    outcome.truncated = true;
                    outcome.set_warning(format!(
                        "reply truncated at {} bytes",
                        outcome.max_reply_bytes
                    ));
                    // Stop reading: further tokens would only be discarded.
                    outcome.done = true;
                }
            }
        }
        Ok(None) => {}
        Err(e) => {
            // Deferred: the caller prints outcome.warning once the stream
            // ends, so warnings neither duplicate nor fragment streamed tokens.
            outcome.set_warning(format!("failed to parse stream chunk: {e}"));
        }
    }
    Ok(())
}

/// Split `token` so `outcome.reply` stays within `max_reply_bytes`.
/// Returns the (possibly shortened) token and whether anything was dropped.
fn cap_token<'a>(outcome: &StreamOutcome, token: &'a str) -> (&'a str, bool) {
    let limit = outcome.max_reply_bytes;
    if limit == 0 || outcome.reply.len() + token.len() <= limit {
        return (token, false);
    }
    let remaining = limit.saturating_sub(outcome.reply.len());
    let mut end = remaining.min(token.len());
    while end > 0 && !token.is_char_boundary(end) {
        end -= 1;
    }
    (&token[..end], true)
}

fn parse_retry_after(value: Option<&reqwest::header::HeaderValue>) -> Option<Duration> {
    let text = value?.to_str().ok()?.trim();
    if let Ok(secs) = text.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    // HTTP-date form, e.g. "Wed, 21 Oct 2015 07:28:00 GMT".
    parse_http_date(text)?
        .duration_since(SystemTime::now())
        .ok()
}

/// Parse an HTTP-date (`Wed, 21 Oct 2015 07:28:00 GMT`) into a `SystemTime`.
/// All fields are range-validated and arithmetic is checked, so a hostile
/// or malformed header can neither panic nor roll over into another date.
pub fn parse_http_date(value: &str) -> Option<SystemTime> {
    let parts: Vec<&str> = value.split_whitespace().collect();
    if parts.len() < 5 || (parts.len() >= 6 && parts[5] != "GMT") {
        return None;
    }
    let day: i64 = parts[1].parse().ok()?;
    let month: i64 = match parts[2] {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts[3].parse().ok()?;
    if !(1970..=9999).contains(&year) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    let time: Option<Vec<i64>> = parts[4].split(':').map(|p| p.parse().ok()).collect();
    let time = time?;
    if time.len() != 3
        || !(0..24).contains(&time[0])
        || !(0..60).contains(&time[1])
        || !(0..=60).contains(&time[2])
    {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let secs = days.checked_mul(86_400)?.checked_add(
        time[0]
            .checked_mul(3_600)?
            .checked_add(time[1].checked_mul(60)?.checked_add(time[2])?)?,
    )?;
    if secs < 0 {
        return None;
    }
    Some(UNIX_EPOCH + Duration::from_secs(secs as u64))
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    // Howard Hinnant's days-from-civil algorithm (days since 1970-01-01).
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

static JITTER_COUNTER: AtomicU64 = AtomicU64::new(0);

fn jitter_ms() -> u64 {
    // SplitMix64-style mixing of wall-clock nanos and a per-process counter:
    // not cryptographic, but decorrelates retries across concurrent clients,
    // unlike reading `subsec_millis` alone.
    let counter = JITTER_COUNTER.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = nanos ^ counter;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) % 250
}

/// Delay before retry number `attempt + 1`: exponential backoff with jitter,
/// or the server-provided `Retry-After` when present. Capped either way
/// (see `MAX_RETRY_AFTER`).
pub fn backoff(attempt: u32, retry_after: Option<Duration>) -> Duration {
    if let Some(delay) = retry_after {
        return delay.min(MAX_RETRY_AFTER);
    }
    let base = Duration::from_millis(500).saturating_mul(1u32 << attempt.min(4));
    (base + Duration::from_millis(jitter_ms())).min(Duration::from_secs(8))
}
