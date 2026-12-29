use std::{error::Error, fmt};

/// Maximum size of a single SSE line (complete or still arriving) before we
/// consider the stream malformed.
pub const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;

/// Compact the consumed prefix once it is at least this large. Between
/// compactions, `start` simply advances, so feeding many small chunks of one
/// long line stays linear instead of rescanning/shifting the whole buffer.
const COMPACT_THRESHOLD: usize = 64 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum SseEvent {
    Data(String),
    Comment(String),
}

#[derive(Debug)]
pub enum SseError {
    LineTooLong,
}

impl fmt::Display for SseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineTooLong => write!(f, "SSE line exceeds {MAX_SSE_LINE_BYTES} bytes"),
        }
    }
}

impl Error for SseError {}

/// Incremental Server-Sent Events parser.
///
/// OpenAI-compatible streams emit one `data: <json>` line per chunk without a
/// terminating blank line, so each `data:` line is emitted as an event as soon
/// as it is complete. Bytes are buffered until a newline arrives, which keeps
/// multi-byte UTF-8 sequences split across network chunks intact.
#[derive(Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    /// Start of the current incomplete line within `buffer`.
    start: usize,
    /// First byte not yet scanned for a newline. Everything in
    /// `buffer[start..scanned]` is known to contain no `\n`.
    scanned: usize,
}

impl SseParser {
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<SseEvent>, SseError> {
        self.buffer.extend_from_slice(chunk);
        self.drain_lines(false)
    }

    /// Called at EOF to process any final line that lacked a trailing newline.
    pub fn finish(&mut self) -> Result<Vec<SseEvent>, SseError> {
        self.drain_lines(true)
    }

    fn drain_lines(&mut self, flush_remainder: bool) -> Result<Vec<SseEvent>, SseError> {
        let mut events = Vec::new();

        while let Some(offset) = self.buffer[self.scanned..].iter().position(|&b| b == b'\n') {
            let end = self.scanned + offset;
            if end - self.start > MAX_SSE_LINE_BYTES {
                return Err(SseError::LineTooLong);
            }
            if let Some(event) = parse_line(strip_cr(&self.buffer[self.start..end])) {
                events.push(event);
            }
            self.start = end + 1;
            self.scanned = self.start;
        }
        self.scanned = self.buffer.len();

        if flush_remainder && self.start < self.buffer.len() {
            if self.buffer.len() - self.start > MAX_SSE_LINE_BYTES {
                return Err(SseError::LineTooLong);
            }
            if let Some(event) = parse_line(strip_cr(&self.buffer[self.start..])) {
                events.push(event);
            }
            self.start = self.buffer.len();
            self.scanned = self.start;
        } else if self.buffer.len() - self.start > MAX_SSE_LINE_BYTES {
            // An incomplete line that is already over the limit: the stream
            // cannot become valid again by adding more bytes.
            return Err(SseError::LineTooLong);
        }

        if self.start == self.buffer.len() {
            self.buffer.clear();
            self.start = 0;
            self.scanned = 0;
        } else if self.start >= COMPACT_THRESHOLD {
            self.buffer.drain(..self.start);
            self.scanned -= self.start;
            self.start = 0;
        }
        Ok(events)
    }
}

fn strip_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn parse_line(line: &[u8]) -> Option<SseEvent> {
    if line.is_empty() {
        return None; // blank line = event separator
    }
    let line = String::from_utf8_lossy(line);
    if let Some(comment) = line.strip_prefix(':') {
        return Some(SseEvent::Comment(comment.to_string()));
    }
    let (field, value) = line.split_once(':')?;
    if field != "data" {
        return None; // event:, id:, retry:, etc.
    }
    Some(SseEvent::Data(
        value.strip_prefix(' ').unwrap_or(value).to_string(),
    ))
}
