//! Sandboxed OpenAI-compatible HTTP LLM client (`temperature = 0.0`, JSON object mode).
//!
//! Provides a dyn-compatible [`LlmClient`] trait using boxed futures (no `async-trait`
//! dependency) plus [`OpenAiCompatClient`] for any OpenAI-compatible endpoint (OpenAI,
//! vLLM, llama.cpp, Ollama). Transient HTTP 429/5xx and transport failures retry with
//! exponential backoff matching the ingestion poller's rigor.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

/// One chat message in an OpenAI-compatible request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: String,
    pub content: String,
}

impl LlmMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Lowest-level deterministic completion request.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmRequest {
    pub model: String,
    pub messages: Vec<LlmMessage>,
    pub temperature: f32,
    pub max_tokens: u32,
    pub json_mode: bool,
}

/// Token accounting returned by OpenAI-compatible backends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Parsed completion response with code-fence stripping already applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmResponse {
    pub content: String,
    pub model: String,
    pub usage: Option<LlmUsage>,
}

/// Manual error enum for all LLM client failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmError {
    InvalidConfig(String),
    Http(String),
    HttpStatus { status: u16, body: String },
    InvalidResponse(String),
    EmptyContent,
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid LLM client configuration: {msg}"),
            Self::Http(msg) => write!(f, "LLM HTTP transport error: {msg}"),
            Self::HttpStatus { status, body } => {
                write!(f, "LLM endpoint returned HTTP {status}: {body}")
            }
            Self::InvalidResponse(msg) => write!(f, "invalid LLM response payload: {msg}"),
            Self::EmptyContent => f.write_str("LLM returned empty message content"),
        }
    }
}

impl std::error::Error for LlmError {}

/// Dyn-compatible async LLM completion interface using a boxed future.
pub trait LlmClient: Send + Sync {
    fn complete<'a>(
        &'a self,
        request: &'a LlmRequest,
    ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>>;
}

/// Configuration for an OpenAI-compatible `/chat/completions` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiCompatConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub timeout: Duration,
    pub max_retries: usize,
    pub base_backoff: Duration,
}

impl Default for OpenAiCompatConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            api_key: String::new(),
            model: "gpt-4o-mini".to_string(),
            timeout: Duration::from_secs(60),
            max_retries: 2,
            base_backoff: Duration::from_millis(250),
        }
    }
}

/// OpenAI-compatible blocking-style HTTP client with bounded exponential-backoff retries.
#[derive(Clone)]
pub struct OpenAiCompatClient {
    config: OpenAiCompatConfig,
    client: Client,
}

impl OpenAiCompatClient {
    pub fn new(config: OpenAiCompatConfig) -> Result<Self, LlmError> {
        let trimmed_base = config.base_url.trim().to_string();
        if trimmed_base.is_empty() {
            return Err(LlmError::InvalidConfig(
                "base_url must not be empty".to_string(),
            ));
        }
        let is_http =
            trimmed_base.starts_with("http://") || trimmed_base.starts_with("https://");
        if !is_http || trimmed_base.chars().any(char::is_whitespace) {
            return Err(LlmError::InvalidConfig(format!(
                "base_url must be an http:// or https:// URL without whitespace: {trimmed_base}"
            )));
        }
        if config.model.trim().is_empty() {
            return Err(LlmError::InvalidConfig(
                "model must not be empty".to_string(),
            ));
        }
        if config.timeout.is_zero() {
            return Err(LlmError::InvalidConfig(
                "timeout must be greater than zero".to_string(),
            ));
        }

        let mut normalized = config;
        normalized.base_url = trimmed_base.trim_end_matches('/').to_string();
        let client = Client::builder()
            .timeout(normalized.timeout)
            .build()
            .map_err(|err| LlmError::InvalidConfig(err.to_string()))?;
        Ok(Self {
            config: normalized,
            client,
        })
    }

    #[inline]
    pub fn config(&self) -> &OpenAiCompatConfig {
        &self.config
    }

    async fn send_with_retries(&self, request: &LlmRequest) -> Result<LlmResponse, LlmError> {
        let model = if request.model.trim().is_empty() {
            self.config.model.clone()
        } else {
            request.model.clone()
        };
        // Stage 02/03 deterministic invariant: temperature is always pinned to 0.0.
        let temperature = if request.temperature.is_finite() {
            request.temperature.clamp(0.0, 0.0)
        } else {
            0.0
        };

        let payload = ChatCompletionsPayload {
            model: model.as_str(),
            messages: &request.messages,
            temperature,
            max_tokens: request.max_tokens,
            response_format: request
                .json_mode
                .then_some(ResponseFormat { kind: "json_object" }),
        };
        let body = serde_json::to_string(&payload)
            .map_err(|err| LlmError::InvalidConfig(format!("failed to serialize request: {err}")))?;

        let endpoint = format!("{}/chat/completions", self.config.base_url);
        let total_attempts = self.config.max_retries.saturating_add(1);
        let mut last_error: Option<LlmError> = None;

        for attempt in 0..total_attempts {
            let mut builder = self
                .client
                .post(&endpoint)
                .header(CONTENT_TYPE, "application/json")
                .body(body.clone());
            if !self.config.api_key.is_empty() {
                builder = builder.header(AUTHORIZATION, format!("Bearer {}", self.config.api_key));
            }

            let response = match builder.send().await {
                Ok(response) => response,
                Err(err) => {
                    last_error = Some(LlmError::Http(err.to_string()));
                    if attempt + 1 < total_attempts {
                        self.sleep_backoff(attempt).await;
                        continue;
                    }
                    break;
                }
            };

            let status = response.status();
            let text = match response.text().await {
                Ok(text) => text,
                Err(err) => {
                    last_error = Some(LlmError::Http(err.to_string()));
                    if attempt + 1 < total_attempts {
                        self.sleep_backoff(attempt).await;
                        continue;
                    }
                    break;
                }
            };

            if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                last_error = Some(LlmError::HttpStatus {
                    status: status.as_u16(),
                    body: truncate_body(&text),
                });
                if attempt + 1 < total_attempts {
                    self.sleep_backoff(attempt).await;
                    continue;
                }
                break;
            }

            if !status.is_success() {
                return Err(LlmError::HttpStatus {
                    status: status.as_u16(),
                    body: truncate_body(&text),
                });
            }

            return parse_completion_response(&text, &model);
        }

        Err(last_error.unwrap_or_else(|| {
            LlmError::Http("LLM request exhausted retries without a definite outcome".to_string())
        }))
    }

    async fn sleep_backoff(&self, attempt: usize) {
        let factor = 1_u32.checked_shl(attempt as u32).unwrap_or(u32::MAX);
        tokio::time::sleep(self.config.base_backoff.saturating_mul(factor)).await;
    }
}

impl LlmClient for OpenAiCompatClient {
    fn complete<'a>(
        &'a self,
        request: &'a LlmRequest,
    ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>> {
        Box::pin(async move { self.send_with_retries(request).await })
    }
}

#[derive(Serialize)]
struct ChatCompletionsPayload<'a> {
    model: &'a str,
    messages: &'a [LlmMessage],
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct ChatCompletionPayload {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    choices: Vec<ChatChoicePayload>,
    #[serde(default)]
    usage: Option<ChatUsagePayload>,
}

#[derive(Deserialize)]
struct ChatChoicePayload {
    #[serde(default)]
    message: Option<ChatMessagePayload>,
}

#[derive(Deserialize)]
struct ChatMessagePayload {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct ChatUsagePayload {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    #[serde(default)]
    total_tokens: u32,
}

fn parse_completion_response(
    body: &str,
    requested_model: &str,
) -> Result<LlmResponse, LlmError> {
    let payload: ChatCompletionPayload = serde_json::from_str(body)
        .map_err(|err| LlmError::InvalidResponse(err.to_string()))?;

    let raw_content = payload
        .choices
        .first()
        .and_then(|choice| choice.message.as_ref())
        .and_then(|message| message.content.as_deref())
        .ok_or_else(|| {
            LlmError::InvalidResponse("missing choices[0].message.content".to_string())
        })?;

    let content = strip_markdown_code_fence(raw_content).trim();
    if content.is_empty() {
        return Err(LlmError::EmptyContent);
    }

    Ok(LlmResponse {
        content: content.to_string(),
        model: payload
            .model
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| requested_model.to_string()),
        usage: payload.usage.map(|usage| LlmUsage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
        }),
    })
}

/// Removes a wrapping markdown code fence (``` or ```json) if present.
fn strip_markdown_code_fence(content: &str) -> &str {
    let trimmed = content.trim();
    let Some(rest) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let Some(newline_offset) = rest.find('\n') else {
        return trimmed;
    };
    let body = &rest[newline_offset + 1..];
    match body.rfind("```") {
        Some(end) => body[..end].trim(),
        None => body.trim(),
    }
}

fn truncate_body(body: &str) -> String {
    const MAX_CHARS: usize = 2048;
    if body.chars().count() <= MAX_CHARS {
        return body.to_string();
    }
    body.chars().take(MAX_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    struct MockServer {
        addr: SocketAddr,
        task: JoinHandle<()>,
        requests: Arc<Mutex<Vec<String>>>,
        attempts: Arc<AtomicUsize>,
    }

    impl MockServer {
        async fn start<F>(handler: F) -> Self
        where
            F: Fn(usize, &str) -> String + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handler = Arc::new(handler);
            let requests = Arc::new(Mutex::new(Vec::new()));
            let attempts = Arc::new(AtomicUsize::new(0));
            let requests_bg = Arc::clone(&requests);
            let attempts_bg = Arc::clone(&attempts);
            let task = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let handler = Arc::clone(&handler);
                    let requests = Arc::clone(&requests_bg);
                    let attempts = Arc::clone(&attempts_bg);
                    tokio::spawn(async move {
                        let Some(request) = read_http_request(&mut stream).await else {
                            return;
                        };
                        let idx = attempts.fetch_add(1, Ordering::SeqCst);
                        requests.lock().unwrap().push(request.clone());
                        let response = handler(idx, &request);
                        let _ = stream.write_all(response.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
            Self {
                addr,
                task,
                requests,
                attempts,
            }
        }

        fn base_url(&self) -> String {
            format!("http://{}/v1", self.addr)
        }

        fn requests(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<String> {
        let mut buf = Vec::with_capacity(1024);
        let mut tmp = [0_u8; 1024];
        let header_end = loop {
            match stream.read(&mut tmp).await {
                Ok(0) | Err(_) => return None,
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                        break pos + 4;
                    }
                }
            }
        };

        let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                if name.trim().eq_ignore_ascii_case("content-length") {
                    value.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);

        while buf.len() < header_end + content_length {
            match stream.read(&mut tmp).await {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    fn http_response(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn completion_body(content: &str) -> String {
        serde_json::json!({
            "id": "chatcmpl-test",
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        })
        .to_string()
    }

    fn test_config(base_url: String) -> OpenAiCompatConfig {
        OpenAiCompatConfig {
            base_url,
            api_key: "test-key".to_string(),
            model: "test-model".to_string(),
            timeout: Duration::from_secs(2),
            max_retries: 2,
            base_backoff: Duration::from_millis(5),
        }
    }

    fn sample_request() -> LlmRequest {
        LlmRequest {
            model: "test-model".to_string(),
            messages: vec![
                LlmMessage::system("Return JSON only."),
                LlmMessage::user("Summarize."),
            ],
            temperature: 0.0,
            max_tokens: 256,
            json_mode: true,
        }
    }

    #[tokio::test]
    async fn posts_openai_request_and_parses_success_json() {
        let server = MockServer::start(|_, _req| {
            http_response("200 OK", &completion_body("{\"ok\":true}"))
        })
        .await;
        let client = OpenAiCompatClient::new(test_config(server.base_url())).unwrap();

        let response = client.complete(&sample_request()).await.unwrap();
        assert_eq!(response.content, "{\"ok\":true}");
        assert_eq!(response.model, "test-model");
        assert_eq!(
            response.usage,
            Some(LlmUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            })
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        let req = &requests[0];
        assert!(req.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(req.to_ascii_lowercase().contains("authorization: bearer test-key"));
        assert!(req.to_ascii_lowercase().contains("content-type: application/json"));
        assert!(req.contains("\"temperature\":0.0"));
        assert!(req.contains("\"response_format\":{\"type\":\"json_object\"}"));
        assert!(req.contains("\"max_tokens\":256"));
        assert!(!req.contains("\"response_format\":null"));
    }

    #[tokio::test]
    async fn strips_markdown_json_code_fences() {
        let fenced = "```json\n{\"headline\":\"neutral\"}\n```";
        let server = MockServer::start(move |_, _req| {
            http_response("200 OK", &completion_body(fenced))
        })
        .await;
        let client = OpenAiCompatClient::new(test_config(server.base_url())).unwrap();

        let response = client.complete(&sample_request()).await.unwrap();
        assert_eq!(response.content, "{\"headline\":\"neutral\"}");

        let plain_server = MockServer::start(|_, _req| {
            http_response("200 OK", &completion_body("  plain-body  "))
        })
        .await;
        let plain_client =
            OpenAiCompatClient::new(test_config(plain_server.base_url())).unwrap();
        let plain = plain_client.complete(&sample_request()).await.unwrap();
        assert_eq!(plain.content, "plain-body");
    }

    #[tokio::test]
    async fn retries_transient_503_then_succeeds() {
        let server = MockServer::start(|idx, _req| match idx {
            0 => http_response("503 Service Unavailable", "busy"),
            _ => http_response("200 OK", &completion_body("{\"ok\":true}")),
        })
        .await;
        let mut config = test_config(server.base_url());
        config.max_retries = 3;
        let client = OpenAiCompatClient::new(config).unwrap();

        let response = client.complete(&sample_request()).await.unwrap();
        assert_eq!(response.content, "{\"ok\":true}");
        assert_eq!(server.attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn retries_429_and_reports_503_after_exhaustion() {
        let server = MockServer::start(|idx, _req| match idx {
            0 => http_response("429 Too Many Requests", "slow down"),
            _ => http_response("500 Internal Server Error", "down"),
        })
        .await;
        let mut config = test_config(server.base_url());
        config.max_retries = 1;
        let client = OpenAiCompatClient::new(config).unwrap();

        let err = client.complete(&sample_request()).await.unwrap_err();
        assert!(
            matches!(
                err,
                LlmError::HttpStatus { status: 500, ref body } if body == "down"
            ),
            "unexpected error: {err}"
        );
        assert_eq!(server.attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn does_not_retry_non_transient_401() {
        let server = MockServer::start(|_, _req| {
            http_response("401 Unauthorized", "{\"error\":\"bad key\"}")
        })
        .await;
        let client = OpenAiCompatClient::new(test_config(server.base_url())).unwrap();

        let err = client.complete(&sample_request()).await.unwrap_err();
        assert!(
            matches!(
                err,
                LlmError::HttpStatus { status: 401, ref body } if body.contains("bad key")
            ),
            "unexpected error: {err}"
        );
        assert_eq!(server.attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn omits_authorization_header_when_api_key_is_empty_and_disables_json_mode() {
        let server = MockServer::start(|_, _req| {
            http_response("200 OK", &completion_body("plain text"))
        })
        .await;
        let config = OpenAiCompatConfig {
            api_key: String::new(),
            ..test_config(server.base_url())
        };
        let client = OpenAiCompatClient::new(config).unwrap();
        let mut request = sample_request();
        request.json_mode = false;
        request.temperature = 0.9;

        let response = client.complete(&request).await.unwrap();
        assert_eq!(response.content, "plain text");
        let req = &server.requests()[0];
        assert!(!req.to_ascii_lowercase().contains("authorization:"));
        assert!(!req.contains("response_format"));
        // Temperature is pinned to 0.0 regardless of request value.
        assert!(req.contains("\"temperature\":0.0"));
    }

    #[tokio::test]
    async fn rejects_empty_content_missing_choice_and_invalid_config() {
        let empty_server = MockServer::start(|_, _req| {
            http_response("200 OK", &completion_body("   "))
        })
        .await;
        let client = OpenAiCompatClient::new(test_config(empty_server.base_url())).unwrap();
        assert_eq!(
            client.complete(&sample_request()).await.unwrap_err(),
            LlmError::EmptyContent
        );

        let malformed_server = MockServer::start(|_, _req| {
            http_response("200 OK", "{\"choices\":[]}")
        })
        .await;
        let malformed =
            OpenAiCompatClient::new(test_config(malformed_server.base_url())).unwrap();
        assert!(matches!(
            malformed.complete(&sample_request()).await.unwrap_err(),
            LlmError::InvalidResponse(_)
        ));

        assert!(matches!(
            OpenAiCompatClient::new(OpenAiCompatConfig {
                base_url: " ".to_string(),
                ..OpenAiCompatConfig::default()
            }),
            Err(LlmError::InvalidConfig(_))
        ));
        assert!(matches!(
            OpenAiCompatClient::new(OpenAiCompatConfig {
                base_url: "ftp://example.com".to_string(),
                ..OpenAiCompatConfig::default()
            }),
            Err(LlmError::InvalidConfig(_))
        ));
        assert!(matches!(
            OpenAiCompatClient::new(OpenAiCompatConfig {
                model: "  ".to_string(),
                ..OpenAiCompatConfig::default()
            }),
            Err(LlmError::InvalidConfig(_))
        ));
    }
}
