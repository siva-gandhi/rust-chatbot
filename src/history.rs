use serde::Serialize;

#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    fn byte_len(&self) -> usize {
        serialized_len(&self.role, &self.content)
    }
}

/// Approximate size of this message as serialized JSON
/// (`{"role":"…","content":"…"}`), including escaping of quotes, backslashes
/// and control characters. The request wrapper (`"model"`, `"stream"`, …)
/// is not counted, so the history total slightly undercounts a full request.
fn serialized_len(role: &str, content: &str) -> usize {
    const OVERHEAD: usize = 24; // {"role":"","content":""}
    let escaped: usize = content
        .chars()
        .map(|c| match c {
            '"' | '\\' | '\n' | '\r' | '\t' => 2,
            c if c.is_control() => 6, // \u00XX
            c => c.len_utf8(),
        })
        .sum();
    OVERHEAD + role.len() + escaped
}

/// Conversation history: the system prompt at index 0 followed by complete
/// user/assistant pairs. Trimming preserves both the system prompt and pair
/// boundaries, and bounds the total serialized size.
///
/// The limits are soft in one respect: the latest exchange (and an in-flight
/// user message) is never trimmed away, even if it alone exceeds a tiny byte
/// or count budget. Consequently `max_messages` below 3 behaves as 3.
#[derive(Debug)]
pub struct Conversation {
    messages: Vec<Message>,
    max_messages: usize,
    max_bytes: usize,
    max_message_bytes: usize,
    total_bytes: usize,
}

impl Conversation {
    pub fn new(
        system_prompt: &str,
        max_messages: usize,
        max_bytes: usize,
        max_message_bytes: usize,
    ) -> Self {
        let system = Message::new("system", system_prompt);
        let total_bytes = system.byte_len();
        Self {
            messages: vec![system],
            // Floor of system + one complete pair; see the type docs.
            max_messages: max_messages.max(3),
            max_bytes: max_bytes.max(1),
            max_message_bytes,
            total_bytes,
        }
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn message_count(&self) -> usize {
        self.messages.len()
    }

    pub fn byte_len(&self) -> usize {
        self.total_bytes
    }

    pub fn push_user(&mut self, content: String) {
        let content = truncate_utf8(content, self.max_message_bytes);
        self.total_bytes += serialized_len("user", &content);
        self.messages.push(Message::new("user", content));
        self.trim();
    }

    pub fn push_assistant(&mut self, content: String) {
        let content = truncate_utf8(content, self.max_message_bytes);
        self.total_bytes += serialized_len("assistant", &content);
        self.messages.push(Message::new("assistant", content));
        self.trim();
    }

    /// Remove a pending user message after a failed or empty response.
    pub fn rollback_user(&mut self) {
        if let Some(removed) = self.messages.pop_if(|m| m.role == "user") {
            self.total_bytes -= removed.byte_len();
        }
    }

    pub fn clear(&mut self) {
        let removed: usize = self.messages.drain(1..).map(|m| m.byte_len()).sum();
        self.total_bytes -= removed;
    }

    fn trim(&mut self) {
        // Only drop the oldest complete pair while at least one newer pair (or
        // the in-flight user message) remains after it. The latest exchange is
        // never trimmed away, even if it alone exceeds a tiny byte budget.
        while self.messages.len() > 3
            && (self.messages.len() > self.max_messages || self.total_bytes > self.max_bytes)
        {
            let removed: usize = self.messages.drain(1..3).map(|m| m.byte_len()).sum();
            self.total_bytes -= removed;
        }
    }
}

fn truncate_utf8(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    const MARKER: &str = "\n[truncated]";
    if max_bytes <= MARKER.len() {
        let mut end = max_bytes;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        return text;
    }
    // Reserve room for the marker so the result never exceeds max_bytes.
    let mut end = max_bytes - MARKER.len();
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text.push_str(MARKER);
    text
}
