use rust_chatbot::config::*;
use std::collections::HashMap;

fn config_from(pairs: &[(&str, &str)]) -> Result<Config, ConfigError> {
    let vars: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    Config::from_map(&vars)
}

#[test]
fn defaults_are_sensible() {
    const {
        assert!(DEFAULT_MAX_HISTORY_BYTES >= DEFAULT_MAX_INPUT_BYTES * 2);
        assert!(DEFAULT_STREAM_TIMEOUT_SECS > DEFAULT_CONNECT_TIMEOUT_SECS);
    }
    assert_eq!(DEFAULT_MAX_HISTORY, 20);
}

#[test]
fn provider_names_map_to_kinds() {
    for name in ["openai", "OpenAI-Compatible", "lmstudio", "vllm"] {
        assert_eq!(
            ProviderKind::from_name(name).unwrap(),
            ProviderKind::OpenAiCompatible,
            "{name}"
        );
    }
    assert_eq!(
        ProviderKind::from_name("ollama").unwrap(),
        ProviderKind::Ollama
    );
    assert_eq!(
        ProviderKind::from_name("Gemini").unwrap(),
        ProviderKind::Gemini
    );
    assert_eq!(
        ProviderKind::from_name("google").unwrap(),
        ProviderKind::Gemini
    );
    assert!(ProviderKind::from_name("anthropic").is_err());
}

#[test]
fn gemini_does_not_fall_back_to_openai_key() {
    let err = config_from(&[("PROVIDER", "gemini"), ("OPENAI_API_KEY", "sk-x")])
        .expect_err("OpenAI key must not satisfy Gemini");
    assert!(err.to_string().contains("GEMINI_API_KEY"), "{err}");
}

#[test]
fn rejects_credentials_in_url_and_stream_less_than_connect() {
    let err = config_from(&[
        ("OPENAI_API_KEY", "sk-x"),
        (
            "API_URL",
            "https://user:secret@api.openai.com/v1/chat/completions",
        ),
    ])
    .expect_err("credentials in URL must be rejected");
    assert!(!err.to_string().contains("secret"), "{err}");

    let err = config_from(&[
        ("OPENAI_API_KEY", "sk-x"),
        ("CONNECT_TIMEOUT_SECS", "60"),
        ("STREAM_TIMEOUT_SECS", "30"),
    ])
    .expect_err("stream timeout below connect timeout must be rejected");
    assert!(err.to_string().contains("STREAM_TIMEOUT_SECS"), "{err}");
}

#[test]
fn rejects_oversized_limits_and_system_prompt() {
    let err = config_from(&[("OPENAI_API_KEY", "sk-x"), ("MAX_INPUT_BYTES", "999999999")])
        .expect_err("oversized MAX_INPUT_BYTES must be rejected");
    assert!(err.to_string().contains("MAX_INPUT_BYTES"), "{err}");

    let long_prompt = "x".repeat(101);
    let err = config_from(&[
        ("OPENAI_API_KEY", "sk-x"),
        ("MAX_HISTORY_BYTES", "100"),
        ("SYSTEM_PROMPT", &long_prompt),
    ])
    .expect_err("system prompt larger than the history budget must be rejected");
    assert!(err.to_string().contains("SYSTEM_PROMPT"), "{err}");
}

#[test]
fn trims_values_and_treats_whitespace_only_as_unset() {
    let config = config_from(&[
        ("OPENAI_API_KEY", "  sk-x  "),
        ("MODEL", "  gpt-4o  "),
        ("SYSTEM_PROMPT", "   "),
    ])
    .unwrap();
    assert_eq!(config.api_key, "sk-x");
    assert_eq!(config.model, "gpt-4o");
    assert_eq!(config.system_prompt, DEFAULT_SYSTEM_PROMPT);
}
