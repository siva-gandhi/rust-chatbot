use rust_chatbot::history::{Conversation, Message};

fn paired_history(pairs: usize) -> Conversation {
    let mut conversation = Conversation::new("sys", 20, 128 * 1024, 32 * 1024);
    // (byte budgets below are in serialized-JSON bytes, incl. overhead)
    for i in 0..pairs {
        conversation.push_user(format!("u{i}"));
        conversation.push_assistant(format!("a{i}"));
    }
    conversation
}

fn assert_paired(messages: &[Message]) {
    assert_eq!(messages[0].role, "system");
    for pair in messages[1..].chunks(2) {
        assert_eq!(pair[0].role, "user");
        if pair.len() == 2 {
            assert_eq!(pair[1].role, "assistant");
        }
    }
}

#[test]
fn trims_by_count_keeping_system_and_pairs() {
    let conversation = paired_history(15);
    let messages = conversation.messages();
    assert!(messages.len() <= 20);
    assert_paired(messages);
    assert_eq!(messages.last().unwrap().content, "a14");
    assert_eq!(conversation.message_count(), 19);
}

#[test]
fn trims_by_bytes_keeping_system_and_pairs() {
    // Budget is in serialized bytes (JSON overhead included), so 200 fits
    // system + latest pair (~160) but not two pairs (~285).
    let mut conversation = Conversation::new("sys", 100, 200, 32);
    for i in 0..8 {
        conversation.push_user(format!("user message {i} with some padding"));
        conversation.push_assistant(format!("assistant reply {i} with some padding"));
    }
    assert!(
        conversation.byte_len() <= 200,
        "{}",
        conversation.byte_len()
    );
    assert_paired(conversation.messages());
    assert_eq!(conversation.messages()[0].content, "sys");
}

#[test]
fn keeps_pairing_with_in_flight_user_message() {
    let mut conversation = paired_history(12);
    conversation.push_user("pending".to_string());
    assert_paired(conversation.messages());
    assert_eq!(conversation.messages().last().unwrap().content, "pending");
    conversation.rollback_user();
    assert_paired(conversation.messages());
    assert_eq!(conversation.messages().last().unwrap().content, "a11");
}

#[test]
fn rollback_ignores_non_user_tail() {
    let mut conversation = paired_history(2);
    conversation.rollback_user();
    assert_eq!(conversation.message_count(), 5);
}

#[test]
fn clear_keeps_system_prompt() {
    let mut conversation = paired_history(3);
    conversation.clear();
    assert_eq!(conversation.message_count(), 1);
    assert_eq!(conversation.messages()[0].role, "system");
}

#[test]
fn assistant_reply_is_truncated_on_utf8_boundary() {
    let mut conversation = Conversation::new("sys", 20, 1024, 20);
    conversation.push_assistant("é".repeat(20)); // 40 bytes
    let reply = &conversation.messages()[1].content;
    assert!(reply.len() <= 20);
    assert!(reply.starts_with("éééé"));
    assert!(reply.ends_with("[truncated]"));
}

#[test]
fn tiny_byte_budget_never_drops_in_flight_user_or_latest_pair() {
    let mut conversation = Conversation::new("sys", 20, 10, 32 * 1024);
    conversation.push_user("hello".to_string());
    assert_eq!(
        conversation
            .messages()
            .iter()
            .map(|m| m.role.as_str())
            .collect::<Vec<_>>(),
        vec!["system", "user"]
    );
    conversation.push_assistant("Hi".to_string());
    assert_eq!(
        conversation
            .messages()
            .iter()
            .map(|m| m.role.as_str())
            .collect::<Vec<_>>(),
        vec!["system", "user", "assistant"]
    );
}

#[test]
fn user_message_is_truncated_like_assistant() {
    let mut conversation = Conversation::new("sys", 20, 1024, 20);
    conversation.push_user("x".repeat(10_000));
    let stored = &conversation.messages()[1].content;
    assert!(stored.len() <= 20);
    assert!(stored.ends_with("[truncated]"));
}

#[test]
fn byte_len_accounts_for_serialized_overhead_and_escaping() {
    let mut conversation = Conversation::new("sys", 20, 1024, 32 * 1024);
    let raw = "system".len() + "sys".len();
    assert!(conversation.byte_len() > raw);
    conversation.push_user("a \"quoted\" \n line".to_string());
    // Escaping (\" and \n) + JSON overhead must be counted.
    assert!(conversation.byte_len() > raw + 4 + 16 + 24);
}

#[test]
fn max_history_below_three_behaves_as_three() {
    let mut conversation = Conversation::new("sys", 1, 1_000_000, 32 * 1024);
    conversation.push_user("hello".to_string());
    conversation.push_assistant("hi".to_string());
    assert_eq!(conversation.message_count(), 3);
}
