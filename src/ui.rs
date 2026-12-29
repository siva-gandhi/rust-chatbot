use crate::api::TokenSink;
use rustyline::{DefaultEditor, error::ReadlineError};
use std::{error::Error, io, io::IsTerminal, time::Instant};
use tokio::{
    io::{self as tokio_io, AsyncBufReadExt, AsyncWriteExt, BufReader, Stdin, Stdout},
    task::spawn_blocking,
};

/// Line reader for piped stdin that enforces a byte limit while reading, so an
/// oversized line is discarded (reported as a sentinel longer than the limit)
/// rather than allocated in full first.
pub struct PipedLineReader<R> {
    reader: BufReader<R>,
}

impl<R> PipedLineReader<R>
where
    R: tokio_io::AsyncRead + Unpin,
{
    pub fn new(inner: R) -> Self {
        Self {
            reader: BufReader::new(inner),
        }
    }

    pub async fn next_line(&mut self, max_bytes: usize) -> io::Result<Option<String>> {
        let mut line: Vec<u8> = Vec::new();
        let mut overflow = false;
        loop {
            let (segment, consumed, found_newline) = {
                let buf = self.reader.fill_buf().await?;
                if buf.is_empty() {
                    // EOF
                    if overflow {
                        return Ok(Some("x".repeat(max_bytes.saturating_add(1))));
                    }
                    if line.is_empty() {
                        return Ok(None);
                    }
                    return Ok(Some(String::from_utf8_lossy(&line).into_owned()));
                }
                match buf.iter().position(|&b| b == b'\n') {
                    Some(pos) => (buf[..pos].to_vec(), pos + 1, true),
                    None => (buf.to_vec(), buf.len(), false),
                }
            };
            self.reader.consume(consumed);

            if !overflow {
                if line.len() + segment.len() > max_bytes {
                    overflow = true;
                    line.clear();
                } else {
                    line.extend_from_slice(&segment);
                }
            }
            if found_newline {
                if overflow {
                    return Ok(Some("x".repeat(max_bytes.saturating_add(1))));
                }
                return Ok(Some(String::from_utf8_lossy(&line).into_owned()));
            }
        }
    }
}

/// Reads from a line editor on a TTY, or plain lines when stdin is piped.
pub struct Input {
    editor: Option<DefaultEditor>,
    reader: Option<PipedLineReader<Stdin>>,
    max_line_bytes: usize,
}

impl Input {
    pub fn new(max_line_bytes: usize) -> Result<Self, Box<dyn Error>> {
        if io::stdin().is_terminal() {
            Ok(Self {
                editor: Some(DefaultEditor::new()?),
                reader: None,
                max_line_bytes,
            })
        } else {
            Ok(Self {
                editor: None,
                reader: Some(PipedLineReader::new(tokio_io::stdin())),
                max_line_bytes,
            })
        }
    }

    pub fn is_interactive(&self) -> bool {
        self.editor.is_some()
    }

    /// Returns `None` on EOF, `Some("")` on Ctrl-C / blank lines.
    pub async fn next_line(&mut self) -> Result<Option<String>, Box<dyn Error>> {
        if let Some(mut editor) = self.editor.take() {
            let (editor, result) = spawn_blocking(move || {
                let result = editor.readline("You: ");
                (editor, result)
            })
            .await?;
            self.editor = Some(editor);

            match result {
                Ok(line) => {
                    let line = line.trim().to_string();
                    if line.len() > self.max_line_bytes {
                        // Same sentinel as the piped reader: a string longer
                        // than the limit, which the caller rejects. (rustyline
                        // has already allocated the line; this at least drops
                        // the oversized copy instead of forwarding it.)
                        return Ok(Some("x".repeat(self.max_line_bytes.saturating_add(1))));
                    }
                    if !line.is_empty() {
                        if let Some(editor) = &mut self.editor {
                            let _ = editor.add_history_entry(line.as_str());
                        }
                    }
                    Ok(Some(line))
                }
                Err(ReadlineError::Interrupted) => Ok(Some(String::new())),
                Err(ReadlineError::Eof) => Ok(None),
                Err(e) => Err(e.into()),
            }
        } else if let Some(reader) = &mut self.reader {
            match reader.next_line(self.max_line_bytes).await? {
                Some(line) => Ok(Some(line.trim().to_string())),
                None => Ok(None),
            }
        } else {
            Ok(None)
        }
    }
}

/// All writes go through `write_all`, so a closed stdout (e.g. piping to `head`)
/// returns an error instead of panicking. Streamed tokens are buffered and
/// flushed every 4 KiB, on a newline, or after ~50 ms (so short replies still
/// appear live); everything else flushes eagerly.
pub struct Output {
    stdout: Stdout,
    /// Whether stdout is an interactive terminal (drives labels/banner).
    interactive: bool,
    buffer: Vec<u8>,
    last_flush: Instant,
}

const TOKEN_FLUSH_THRESHOLD: usize = 4096;
const TOKEN_FLUSH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

impl Output {
    pub fn new(interactive: bool) -> Self {
        Self {
            stdout: tokio_io::stdout(),
            interactive,
            buffer: Vec::new(),
            last_flush: Instant::now(),
        }
    }

    pub fn is_interactive(&self) -> bool {
        self.interactive
    }

    pub async fn write(&mut self, text: &str) -> io::Result<()> {
        self.buffer.extend_from_slice(text.as_bytes());
        self.flush().await
    }

    pub async fn flush(&mut self) -> io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        // Take the buffer up front: on error some bytes may already have
        // been written, so retrying with the same buffer would duplicate.
        let buf = std::mem::take(&mut self.buffer);
        self.last_flush = Instant::now();
        self.stdout.write_all(&buf).await?;
        self.stdout.flush().await
    }

    pub async fn writeln(&mut self, text: &str) -> io::Result<()> {
        let mut buf = String::with_capacity(text.len() + 1);
        buf.push_str(text);
        buf.push('\n');
        self.write(&buf).await
    }

    /// Prompts/labels are only shown for interactive terminals; piped output
    /// stays clean for scripting.
    pub async fn label(&mut self, text: &str) -> io::Result<()> {
        if self.interactive {
            self.write(text).await
        } else {
            Ok(())
        }
    }
}

impl TokenSink for Output {
    async fn write_token(&mut self, token: &str) -> io::Result<()> {
        self.buffer.extend_from_slice(token.as_bytes());
        if self.buffer.len() >= TOKEN_FLUSH_THRESHOLD
            || token.contains('\n')
            || self.last_flush.elapsed() >= TOKEN_FLUSH_INTERVAL
        {
            self.flush().await
        } else {
            Ok(())
        }
    }
}

pub const HELP: &str = "\
Commands:
  /help       Show this help
  /clear      Clear conversation history
  /history    Show message count and size
  /exit       Quit (also: exit, quit, Ctrl-D)
Ctrl-C interrupts the current reply while waiting/streaming.";

/// Whether `line` looks like a `/command` (a single slash followed by
/// letters/digits/`-`/`_`, nothing else). Used to report unknown commands
/// without hijacking questions that merely start with a path such as
/// `/usr/local/bin/python` or `/etc/hosts`.
pub fn looks_like_command(line: &str) -> bool {
    match line.strip_prefix('/') {
        Some(rest) => {
            !rest.is_empty()
                && rest
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        }
        None => false,
    }
}

pub fn is_exit(line: &str) -> bool {
    matches!(
        line.to_ascii_lowercase().as_str(),
        "exit" | "quit" | "/exit" | "/quit"
    )
}
