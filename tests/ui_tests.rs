use rust_chatbot::ui::{PipedLineReader, is_exit, looks_like_command};
use tokio::io::{AsyncWriteExt, duplex};

#[test]
fn command_like_lines_are_single_slash_words_only() {
    assert!(looks_like_command("/help"));
    assert!(looks_like_command("/exit-now"));
    assert!(!looks_like_command("/usr/local/bin/python"));
    assert!(!looks_like_command("/etc/hosts"));
    assert!(!looks_like_command("/help me"));
    assert!(!looks_like_command("/"));
    assert!(!looks_like_command("hello"));
}

#[test]
fn exit_commands_are_case_insensitive() {
    assert!(is_exit("exit"));
    assert!(is_exit("QUIT"));
    assert!(is_exit("/Exit"));
    assert!(!is_exit("exit now"));
}

#[tokio::test]
async fn piped_reader_caps_oversized_lines_and_continues() {
    let (mut write_half, read_half) = duplex(64);
    let mut reader = PipedLineReader::new(read_half);
    let writer = tokio::spawn(async move {
        let oversized = "x".repeat(100);
        write_half
            .write_all(format!("{oversized}\nnext\n").as_bytes())
            .await
            .unwrap();
    });

    let first = reader.next_line(8).await.unwrap().unwrap();
    assert_eq!(first.len(), 9); // sentinel: longer than the limit
    assert_eq!(reader.next_line(8).await.unwrap().unwrap(), "next");
    assert_eq!(reader.next_line(8).await.unwrap(), None);
    writer.await.unwrap();
}
