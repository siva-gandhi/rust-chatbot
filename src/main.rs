use rust_chatbot::{
    api::{ApiError, ChatClient},
    config::Config,
    history::Conversation,
    ui::{HELP, Input, Output, is_exit, looks_like_command},
};
use std::{error::Error, io, io::ErrorKind, io::IsTerminal};

#[tokio::main]
async fn main() {
    let config = match Config::load() {
        Ok(config) => config,
        Err(e) => {
            eprintln!("Configuration error: {e}");
            std::process::exit(1);
        }
    };
    let client = match ChatClient::new(config.clone()) {
        Ok(client) => client,
        Err(e) => {
            eprintln!("Client error: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = run(config, client).await {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

async fn say(out: &mut Output, text: &str) -> io::Result<()> {
    out.writeln(text).await
}

/// Returns false when stdout is closed so the loop can exit cleanly.
async fn handle_output(result: io::Result<()>) -> bool {
    match result {
        Ok(()) => true,
        Err(e) if e.kind() == ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("Output error: {e}");
            false
        }
    }
}

async fn run(config: Config, client: ChatClient) -> Result<(), Box<dyn Error>> {
    let mut input = Input::new(config.max_input_bytes)?;
    // Labels/banner only when *stdout* is a terminal as well as stdin:
    // redirecting stdout to a file while typing in a terminal must not
    // pollute the file.
    let mut output = Output::new(input.is_interactive() && io::stdout().is_terminal());
    let mut conversation = Conversation::new(
        &config.system_prompt,
        config.max_history,
        config.max_history_bytes,
        config.max_input_bytes,
    );

    if output.is_interactive()
        && !handle_output(
            say(
                &mut output,
                &format!(
                    "Rust Chatbot (Streaming) [{} · {}]. Type /help for commands, /exit to quit.",
                    config.provider.label(),
                    config.model
                ),
            )
            .await,
        )
        .await
    {
        return Ok(());
    }

    // One pinned Ctrl-C future raced against input and streaming below.
    // (On a TTY, rustyline itself turns Ctrl-C into `Interrupted` while
    // editing; the signal path matters while waiting/streaming.)
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);

    loop {
        // Don't race the blocking TTY reader: dropping its future cannot
        // cancel the spawn_blocking readline.
        let next = if input.is_interactive() {
            input.next_line().await
        } else {
            tokio::select! {
                biased;
                _ = &mut ctrl_c => break,
                result = input.next_line() => result,
            }
        };
        let line = match next {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) => {
                eprintln!("Input error: {e}");
                break;
            }
        };
        if line.is_empty() {
            continue;
        }
        if is_exit(&line) {
            break;
        }
        match handle_command(&line, &mut conversation, &mut output).await {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            Err(e) => {
                eprintln!("Output error: {e}");
                continue;
            }
        }
        if line.len() > config.max_input_bytes {
            // Oversized piped lines are reported via a sentinel, so the
            // true length is not known here; state only the limit.
            eprintln!("Input too long (limit {} bytes).", config.max_input_bytes);
            continue;
        }

        conversation.push_user(line);
        if !handle_output(output.label("Bot: ").await).await {
            return Ok(());
        }

        let stream_result = tokio::select! {
            biased;
            _ = &mut ctrl_c => None,
            result = client.stream_reply(conversation.messages(), &mut output) => Some(result),
        };
        match stream_result {
            None => {
                // Interrupted: flush whatever was shown, throw the turn away.
                if !handle_output(output.write("\n\n").await).await {
                    return Ok(());
                }
                eprintln!("Interrupted.");
                conversation.rollback_user();
                break;
            }
            Some(Ok(outcome)) => {
                // End the token line plus one blank line before the next prompt.
                if !handle_output(output.write("\n\n").await).await {
                    return Ok(());
                }
                if let Some(warning) = &outcome.warning {
                    eprintln!("Warning: {warning}");
                }
                if outcome.reply.is_empty() {
                    eprintln!("Warning: empty reply; discarding this turn.");
                    conversation.rollback_user();
                } else {
                    // A warned/truncated reply is stored as such, so the
                    // model does not later treat a partial answer as complete.
                    let stored = if outcome.warning.is_some() || outcome.truncated {
                        format!("{}\n[truncated]", outcome.reply)
                    } else {
                        outcome.reply
                    };
                    conversation.push_assistant(stored);
                }
            }
            Some(Err(ApiError::Output(e))) if e.kind() == ErrorKind::BrokenPipe => return Ok(()),
            Some(Err(e)) => {
                // Terminate the Bot line (plus blank line) before printing to
                // stderr, so the error does not append to any partial output.
                if !handle_output(output.write("\n\n").await).await {
                    return Ok(());
                }
                eprintln!("Error: {e}");
                conversation.rollback_user();
            }
        }
    }

    Ok(())
}

async fn handle_command(
    line: &str,
    conversation: &mut Conversation,
    output: &mut Output,
) -> io::Result<bool> {
    match line.to_ascii_lowercase().as_str() {
        "/help" => {
            say(output, HELP).await?;
            Ok(true)
        }
        "/clear" => {
            conversation.clear();
            say(output, "Conversation cleared.").await?;
            Ok(true)
        }
        "/history" => {
            say(
                output,
                &format!(
                    "{} messages, {} bytes",
                    conversation.message_count(),
                    conversation.byte_len()
                ),
            )
            .await?;
            Ok(true)
        }
        // Only single-token `/word` lines are treated as (unknown) commands;
        // anything else starting with `/` (paths, code, …) goes to the model.
        _ if looks_like_command(line) => {
            say(output, "Unknown command. Type /help.").await?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
