use reqwest::Url;
use std::{collections::HashMap, env, error::Error, fmt, io, time::Duration};

pub const DEFAULT_API_URL: &str = "https://api.openai.com/v1/chat/completions";
pub const DEFAULT_MODEL: &str = "gpt-4o-mini";
pub const DEFAULT_GEMINI_API_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-2.0-flash";
pub const DEFAULT_OLLAMA_API_URL: &str = "http://localhost:11434/v1/chat/completions";
pub const DEFAULT_OLLAMA_MODEL: &str = "llama3.2";

/// Upper bounds for the numeric settings. These exist so a typo (or a huge
/// sentinel allocation derived from `MAX_INPUT_BYTES`) cannot request
/// unbounded memory.
pub const MAX_HISTORY_LIMIT: usize = 10_000;
pub const MAX_HISTORY_BYTES_LIMIT: usize = 64 * 1024 * 1024;
pub const MAX_INPUT_BYTES_LIMIT: usize = 1024 * 1024;
pub const MAX_TIMEOUT_SECS: u64 = 86_400;

/// Which backend the chat client talks to.
///
/// `Ollama` uses the OpenAI-compatible endpoint served by a local Ollama
/// instance; any other OpenAI-compatible server (LM Studio, vLLM, llama.cpp,
/// OpenRouter, ...) uses `OpenAiCompatible` with a custom `API_URL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    OpenAiCompatible,
    Ollama,
    Gemini,
}

impl ProviderKind {
    pub fn from_name(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compatible" | "compatible" | "lmstudio" | "lm-studio" | "vllm" => {
                Ok(Self::OpenAiCompatible)
            }
            "ollama" => Ok(Self::Ollama),
            "gemini" | "google" => Ok(Self::Gemini),
            other => Err(ConfigError::Invalid(format!(
                "PROVIDER '{other}' is not supported (expected openai, openai-compatible, ollama, or gemini)"
            ))),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai-compatible",
            Self::Ollama => "ollama",
            Self::Gemini => "gemini",
        }
    }

    fn defaults(&self) -> (&'static str, &'static str) {
        match self {
            Self::OpenAiCompatible => (DEFAULT_API_URL, DEFAULT_MODEL),
            Self::Ollama => (DEFAULT_OLLAMA_API_URL, DEFAULT_OLLAMA_MODEL),
            Self::Gemini => (DEFAULT_GEMINI_API_URL, DEFAULT_GEMINI_MODEL),
        }
    }

    fn api_key(&self, vars: &HashMap<String, String>) -> Result<String, ConfigError> {
        match self {
            Self::OpenAiCompatible => {
                required_any(vars, &["OPENAI_API_KEY", "API_KEY"]).map_err(|_| {
                    ConfigError::Missing(
                        "OPENAI_API_KEY must be set (copy .env.example to .env)".to_string(),
                    )
                })
            }
            Self::Ollama => Ok(first_present(
                vars,
                &["OLLAMA_API_KEY", "API_KEY", "OPENAI_API_KEY"],
            )
            .unwrap_or_else(|| "ollama".to_string())),
            // Deliberately no OPENAI_API_KEY fallback: sending the wrong
            // provider's key only produces a confusing 401.
            Self::Gemini => {
                required_any(vars, &["GEMINI_API_KEY", "GOOGLE_API_KEY"]).map_err(|_| {
                    ConfigError::Missing(
                        "GEMINI_API_KEY must be set (copy .env.example to .env)".to_string(),
                    )
                })
            }
        }
    }
}
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful, concise assistant.";
pub const DEFAULT_MAX_HISTORY: usize = 20;
pub const DEFAULT_MAX_HISTORY_BYTES: usize = 128 * 1024;
pub const DEFAULT_MAX_INPUT_BYTES: usize = 32 * 1024;
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
pub const DEFAULT_STREAM_TIMEOUT_SECS: u64 = 300;
pub const DEFAULT_MAX_RETRIES: u32 = 2;

#[derive(Debug)]
pub enum ConfigError {
    EnvFile(String),
    Missing(String),
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnvFile(msg) => write!(f, "could not read .env: {msg}"),
            Self::Missing(msg) => write!(f, "{msg}"),
            Self::Invalid(msg) => write!(f, "invalid configuration: {msg}"),
        }
    }
}

impl Error for ConfigError {}

/// Manual `Debug` so the API key (and any query string on `API_URL`, which
/// some providers use for credentials) is never printed.
impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut redacted_url = self.api_url.clone();
        redacted_url.set_query(None);
        f.debug_struct("Config")
            .field("provider", &self.provider)
            .field("api_key", &"<redacted>")
            .field("api_url", &redacted_url.as_str())
            .field("model", &self.model)
            .field("system_prompt", &self.system_prompt)
            .field("max_history", &self.max_history)
            .field("max_history_bytes", &self.max_history_bytes)
            .field("max_input_bytes", &self.max_input_bytes)
            .field("connect_timeout", &self.connect_timeout)
            .field("stream_timeout", &self.stream_timeout)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

const KNOWN_ENV_VARS: &[&str] = &[
    "PROVIDER",
    "OPENAI_API_KEY",
    "API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OLLAMA_API_KEY",
    "API_URL",
    "MODEL",
    "SYSTEM_PROMPT",
    "MAX_HISTORY",
    "MAX_HISTORY_BYTES",
    "MAX_INPUT_BYTES",
    "CONNECT_TIMEOUT_SECS",
    "STREAM_TIMEOUT_SECS",
    "MAX_RETRIES",
];

#[derive(Clone)]
pub struct Config {
    pub provider: ProviderKind,
    pub api_key: String,
    pub api_url: Url,
    pub model: String,
    pub system_prompt: String,
    pub max_history: usize,
    pub max_history_bytes: usize,
    pub max_input_bytes: usize,
    pub connect_timeout: Duration,
    pub stream_timeout: Duration,
    pub max_retries: u32,
}

impl Config {
    pub fn load() -> Result<Self, ConfigError> {
        // Read `.env` into a map instead of mutating the process environment
        // (no unsafe `env::remove_var` needed). Real environment variables
        // win over `.env` values; within `.env` the first occurrence wins,
        // matching dotenvy's `load()` semantics.
        let mut vars: HashMap<String, String> = HashMap::new();
        match dotenvy::dotenv_iter() {
            Ok(iter) => {
                for item in iter {
                    let (key, value) = item.map_err(|e| ConfigError::EnvFile(e.to_string()))?;
                    vars.entry(key).or_insert(value);
                }
            }
            Err(dotenvy::Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(ConfigError::EnvFile(e.to_string())),
        }
        for name in KNOWN_ENV_VARS {
            if let Some(value) = env::var(name).ok().and_then(cleaned) {
                vars.insert((*name).to_string(), value);
            }
        }
        Self::from_map(&vars)
    }

    pub fn from_map(vars: &HashMap<String, String>) -> Result<Self, ConfigError> {
        let provider_name = optional(vars, "PROVIDER").unwrap_or_else(|| "openai".to_string());
        let provider = ProviderKind::from_name(&provider_name)?;
        let (default_url, default_model) = provider.defaults();
        let api_key = provider.api_key(vars)?;
        let url_str = optional(vars, "API_URL").unwrap_or_else(|| default_url.to_string());
        let api_url = Url::parse(&url_str)
            .map_err(|e| ConfigError::Invalid(format!("API_URL is not a valid URL: {e}")))?;
        if !matches!(api_url.scheme(), "http" | "https") || api_url.host_str().is_none() {
            return Err(ConfigError::Invalid(
                "API_URL must be an http(s) URL with a host".to_string(),
            ));
        }
        if !api_url.username().is_empty() || api_url.password().is_some() {
            // Credentials in the URL would appear in debug/error output.
            return Err(ConfigError::Invalid(
                "API_URL must not contain credentials; set OPENAI_API_KEY/GEMINI_API_KEY instead"
                    .to_string(),
            ));
        }
        if api_url.scheme() == "http" && !is_loopback_host(api_url.host_str().unwrap_or_default()) {
            eprintln!(
                "Warning: API_URL uses cleartext http:// for host '{}'; the API key will be sent unencrypted.",
                api_url.host_str().unwrap_or_default()
            );
        }

        let model = optional(vars, "MODEL").unwrap_or_else(|| default_model.to_string());
        if model.trim().is_empty() {
            return Err(ConfigError::Invalid("MODEL must not be empty".to_string()));
        }

        let connect_timeout = Duration::from_secs(parsed(
            vars,
            "CONNECT_TIMEOUT_SECS",
            DEFAULT_CONNECT_TIMEOUT_SECS,
        )?);
        let stream_timeout = Duration::from_secs(parsed(
            vars,
            "STREAM_TIMEOUT_SECS",
            DEFAULT_STREAM_TIMEOUT_SECS,
        )?);
        if connect_timeout.is_zero() {
            return Err(ConfigError::Invalid(
                "CONNECT_TIMEOUT_SECS must be greater than 0".to_string(),
            ));
        }
        if stream_timeout.is_zero() {
            return Err(ConfigError::Invalid(
                "STREAM_TIMEOUT_SECS must be greater than 0".to_string(),
            ));
        }
        if stream_timeout < connect_timeout {
            return Err(ConfigError::Invalid(
                "STREAM_TIMEOUT_SECS must be at least CONNECT_TIMEOUT_SECS (it is the total per-request timeout)"
                    .to_string(),
            ));
        }
        if connect_timeout.as_secs() > MAX_TIMEOUT_SECS
            || stream_timeout.as_secs() > MAX_TIMEOUT_SECS
        {
            return Err(ConfigError::Invalid(format!(
                "CONNECT_TIMEOUT_SECS/STREAM_TIMEOUT_SECS must be at most {MAX_TIMEOUT_SECS}"
            )));
        }

        let max_retries = parsed(vars, "MAX_RETRIES", DEFAULT_MAX_RETRIES)?;
        if max_retries > 10 {
            return Err(ConfigError::Invalid(
                "MAX_RETRIES must be at most 10".to_string(),
            ));
        }
        let max_history = parsed(vars, "MAX_HISTORY", DEFAULT_MAX_HISTORY)?;
        let max_history_bytes = parsed(vars, "MAX_HISTORY_BYTES", DEFAULT_MAX_HISTORY_BYTES)?;
        let max_input_bytes = parsed(vars, "MAX_INPUT_BYTES", DEFAULT_MAX_INPUT_BYTES)?;
        for (name, value, limit) in [
            ("MAX_HISTORY", max_history, MAX_HISTORY_LIMIT),
            (
                "MAX_HISTORY_BYTES",
                max_history_bytes,
                MAX_HISTORY_BYTES_LIMIT,
            ),
            ("MAX_INPUT_BYTES", max_input_bytes, MAX_INPUT_BYTES_LIMIT),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid(format!(
                    "{name} must be greater than 0"
                )));
            }
            if value > limit {
                return Err(ConfigError::Invalid(format!(
                    "{name} must be at most {limit}"
                )));
            }
        }

        let system_prompt =
            optional(vars, "SYSTEM_PROMPT").unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        if system_prompt.len() > max_history_bytes {
            // The system prompt is always retained, so a prompt larger than
            // the whole history budget could never be satisfied.
            return Err(ConfigError::Invalid(format!(
                "SYSTEM_PROMPT ({} bytes) exceeds MAX_HISTORY_BYTES ({max_history_bytes} bytes)",
                system_prompt.len()
            )));
        }

        Ok(Self {
            provider,
            api_key,
            api_url,
            model,
            system_prompt,
            max_history,
            max_history_bytes,
            max_input_bytes,
            connect_timeout,
            stream_timeout,
            max_retries,
        })
    }
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn cleaned(value: String) -> Option<String> {
    let value = value.trim().to_owned();
    (!value.is_empty()).then_some(value)
}

fn first_present(vars: &HashMap<String, String>, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| optional(vars, name))
}

fn required_any(vars: &HashMap<String, String>, names: &[&str]) -> Result<String, ConfigError> {
    first_present(vars, names).ok_or_else(|| {
        ConfigError::Missing(format!(
            "{} must be set (copy .env.example to .env)",
            names.join(" or ")
        ))
    })
}

/// Trimmed, non-empty value for `name`, if any. Trimming means a
/// whitespace-only variable behaves as unset (rather than shadowing `.env`
/// with e.g. a blank API key).
fn optional(vars: &HashMap<String, String>, name: &str) -> Option<String> {
    vars.get(name).and_then(|v| cleaned(v.clone()))
}

fn parsed<T: std::str::FromStr>(
    vars: &HashMap<String, String>,
    name: &str,
    default: T,
) -> Result<T, ConfigError> {
    match optional(vars, name) {
        Some(raw) => raw
            .parse()
            .map_err(|_| ConfigError::Invalid(format!("{name}='{raw}' is not a valid number"))),
        None => Ok(default),
    }
}
