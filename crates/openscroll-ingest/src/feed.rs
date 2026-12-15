//! Stage 01A: async RSS 2.0 / Atom / RSS 1.0 polling with conditional GET,
//! bounded retries, body-size caps, and bounded-concurrency batch polling.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use feed_rs::model::Entry;
use openscroll_core::contracts::RawArticle;
use openscroll_core::registry::SourceEntry;
use reqwest::header::{ETAG, HeaderMap, IF_MODIFIED_SINCE, IF_NONE_MATCH, LAST_MODIFIED};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedSource {
    pub id: String,
    pub name: String,
    pub parent_group: String,
    pub region_id: String,
    pub lang: String,
    pub rss_url: String,
}

impl From<&SourceEntry> for FeedSource {
    fn from(entry: &SourceEntry) -> Self {
        Self {
            id: entry.id.clone(),
            name: entry.name.clone(),
            parent_group: entry.parent_group.clone(),
            region_id: entry.region_id.clone(),
            lang: entry.lang.clone(),
            rss_url: entry.rss_url.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedItem {
    pub article_id: u64,
    pub source_id: String,
    pub parent_group: String,
    pub region_id: String,
    pub lang: String,
    pub url: String,
    pub title: String,
    pub summary: String,
    pub published_at: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedCacheState {
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PollOutcome {
    Modified {
        items: Vec<FeedItem>,
        cache: FeedCacheState,
    },
    NotModified {
        cache: FeedCacheState,
    },
}

impl PollOutcome {
    pub fn items(&self) -> &[FeedItem] {
        match self {
            Self::Modified { items, .. } => items,
            Self::NotModified { .. } => &[],
        }
    }

    pub fn cache(&self) -> &FeedCacheState {
        match self {
            Self::Modified { cache, .. } | Self::NotModified { cache } => cache,
        }
    }
}

#[derive(Debug)]
pub enum IngestError {
    ClientBuild(String),
    Http(String),
    HttpStatus { status: u16, url: String },
    BodyTooLarge { limit: usize },
    FeedParse(String),
    TaskFailed(String),
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClientBuild(msg) => write!(f, "failed to build HTTP client: {msg}"),
            Self::Http(msg) => write!(f, "HTTP transport error: {msg}"),
            Self::HttpStatus { status, url } => {
                write!(f, "HTTP status {status} while polling {url}")
            }
            Self::BodyTooLarge { limit } => {
                write!(f, "feed body exceeded configured limit of {limit} bytes")
            }
            Self::FeedParse(msg) => write!(f, "failed to parse feed: {msg}"),
            Self::TaskFailed(msg) => write!(f, "polling task failed: {msg}"),
        }
    }
}

impl std::error::Error for IngestError {}

#[derive(Debug, Clone)]
pub struct RssPollerConfig {
    pub timeout: Duration,
    pub max_concurrency: usize,
    pub max_retries: usize,
    pub base_backoff: Duration,
    pub user_agent: String,
    pub max_body_bytes: usize,
}

impl Default for RssPollerConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(15),
            max_concurrency: 16,
            max_retries: 2,
            base_backoff: Duration::from_millis(250),
            user_agent: "OpenScrollBot/0.1 (+https://github.com/Rahul-Vijay/openscroll)"
                .to_string(),
            max_body_bytes: 4 * 1024 * 1024,
        }
    }
}

/// Deterministic article id: `xxh3_64(source_id || '\0' || canonical_url_or_entry_id)`.
#[inline]
pub fn compute_article_id(source_id: &str, canonical_url_or_entry_id: &str) -> u64 {
    RawArticle::compute_id(source_id, canonical_url_or_entry_id)
}

/// Parse a feed from bytes completely offline. Handles RSS 2.0, Atom, and RSS 1.0
/// via `feed-rs`. Entries without a usable link or title are skipped.
pub fn parse_feed_bytes(bytes: &[u8], source: &FeedSource) -> Result<Vec<FeedItem>, IngestError> {
    let feed = feed_rs::parser::parse(bytes).map_err(|e| IngestError::FeedParse(e.to_string()))?;
    let mut items = Vec::with_capacity(feed.entries.len());

    for entry in &feed.entries {
        let Some(item) = entry_to_item(entry, source) else {
            continue;
        };
        items.push(item);
    }
    Ok(items)
}

fn entry_to_item(entry: &Entry, source: &FeedSource) -> Option<FeedItem> {
    let title_raw = entry
        .title
        .as_ref()
        .map(|t| t.content.as_str())
        .unwrap_or("");
    let title = clean_inline_text(title_raw);
    if title.is_empty() {
        return None;
    }

    let link = pick_entry_link(entry);
    let id_trimmed = entry.id.trim();
    let url = match link {
        Some(href) if !href.is_empty() => href.to_string(),
        _ if id_trimmed.starts_with("http://") || id_trimmed.starts_with("https://") => {
            id_trimmed.to_string()
        }
        _ => return None,
    };

    let summary_raw = entry
        .summary
        .as_ref()
        .map(|t| t.content.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| entry.content.as_ref().and_then(|c| c.body.as_deref()))
        .unwrap_or("");
    let summary = clean_inline_text(summary_raw);

    let published_at = entry
        .published
        .or(entry.updated)
        .map(|dt| dt.timestamp())
        .unwrap_or(0);

    let article_id = compute_article_id(&source.id, &url);

    Some(FeedItem {
        article_id,
        source_id: source.id.clone(),
        parent_group: source.parent_group.clone(),
        region_id: source.region_id.clone(),
        lang: source.lang.clone(),
        url,
        title,
        summary,
        published_at,
    })
}

fn pick_entry_link(entry: &Entry) -> Option<&str> {
    let mut fallback = None;
    for link in &entry.links {
        let href = link.href.trim();
        if href.is_empty() {
            continue;
        }
        let rel = link.rel.as_deref().unwrap_or("");
        if rel.is_empty() || rel.eq_ignore_ascii_case("alternate") {
            return Some(href);
        }
        if fallback.is_none() {
            fallback = Some(href);
        }
    }
    fallback
}

/// Strip inline HTML tags and collapse all whitespace runs to single spaces.
fn clean_inline_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    let mut pending_space = false;

    for ch in input.chars() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                pending_space = true;
            }
            continue;
        }
        if ch == '<' {
            in_tag = true;
            pending_space = true;
            continue;
        }
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space && !out.is_empty() {
            out.push(' ');
        }
        pending_space = false;
        out.push(ch);
    }
    out
}

#[derive(Debug)]
enum BodyReadError {
    TooLarge,
    Transport(String),
}

#[derive(Clone)]
pub struct RssPoller {
    config: RssPollerConfig,
    client: Client,
}

impl RssPoller {
    pub fn new(config: RssPollerConfig) -> Result<Self, IngestError> {
        let client = Client::builder()
            .timeout(config.timeout)
            .user_agent(config.user_agent.clone())
            .build()
            .map_err(|e| IngestError::ClientBuild(e.to_string()))?;
        Ok(Self { config, client })
    }

    pub fn with_default_config() -> Result<Self, IngestError> {
        Self::new(RssPollerConfig::default())
    }

    pub fn config(&self) -> &RssPollerConfig {
        &self.config
    }

    pub async fn poll_one(
        &self,
        source: &FeedSource,
        cache: Option<&FeedCacheState>,
    ) -> Result<PollOutcome, IngestError> {
        poll_one_with(&self.client, &self.config, source, cache).await
    }

    /// Poll a batch of sources with bounded concurrency. Every input produces
    /// exactly one output entry in input order; a failing feed never aborts the batch.
    pub async fn poll_batch(
        &self,
        sources: &[(FeedSource, Option<FeedCacheState>)],
    ) -> Vec<(String, Result<PollOutcome, IngestError>)> {
        if sources.is_empty() {
            return Vec::new();
        }

        let semaphore = Arc::new(Semaphore::new(self.config.max_concurrency.max(1)));
        let mut handles = Vec::with_capacity(sources.len());
        let mut ids = Vec::with_capacity(sources.len());

        for (source, cache) in sources {
            ids.push(source.id.clone());
            let Ok(permit) = semaphore.clone().acquire_owned().await else {
                let id = source.id.clone();
                handles.push(tokio::spawn(async move {
                    (
                        id,
                        Err(IngestError::TaskFailed(
                            "polling semaphore was closed".to_string(),
                        )),
                    )
                }));
                continue;
            };
            let client = self.client.clone();
            let config = self.config.clone();
            let source = source.clone();
            let cache = cache.clone();
            handles.push(tokio::spawn(async move {
                let _permit = permit;
                let id = source.id.clone();
                let result = poll_one_with(&client, &config, &source, cache.as_ref()).await;
                (id, result)
            }));
        }

        let mut results = Vec::with_capacity(handles.len());
        for (index, handle) in handles.into_iter().enumerate() {
            match handle.await {
                Ok(entry) => results.push(entry),
                Err(join_err) => {
                    let id = ids.get(index).cloned().unwrap_or_default();
                    results.push((id, Err(IngestError::TaskFailed(join_err.to_string()))));
                }
            }
        }
        results
    }
}

async fn poll_one_with(
    client: &Client,
    config: &RssPollerConfig,
    source: &FeedSource,
    cache: Option<&FeedCacheState>,
) -> Result<PollOutcome, IngestError> {
    let total_attempts = config.max_retries.saturating_add(1);
    let mut last_error: Option<IngestError> = None;

    for attempt in 0..total_attempts {
        let mut request = client.get(&source.rss_url);
        if let Some(cache) = cache {
            if let Some(etag) = &cache.etag {
                request = request.header(IF_NONE_MATCH, etag);
            }
            if let Some(last_modified) = &cache.last_modified {
                request = request.header(IF_MODIFIED_SINCE, last_modified);
            }
        }

        let response = match request.send().await {
            Ok(resp) => resp,
            Err(err) => {
                last_error = Some(IngestError::Http(err.to_string()));
                if attempt + 1 < total_attempts {
                    sleep_backoff(config, attempt).await;
                    continue;
                }
                break;
            }
        };

        let status = response.status();
        let headers = response.headers().clone();

        if status == StatusCode::NOT_MODIFIED {
            return Ok(PollOutcome::NotModified {
                cache: merge_cache_state(cache, &headers),
            });
        }

        let transient = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
        if transient {
            last_error = Some(IngestError::HttpStatus {
                status: status.as_u16(),
                url: source.rss_url.clone(),
            });
            if attempt + 1 < total_attempts {
                sleep_backoff(config, attempt).await;
                continue;
            }
            break;
        }

        if !status.is_success() {
            return Err(IngestError::HttpStatus {
                status: status.as_u16(),
                url: source.rss_url.clone(),
            });
        }

        match read_body_capped(response, config.max_body_bytes).await {
            Ok(body) => {
                let items = parse_feed_bytes(&body, source)?;
                return Ok(PollOutcome::Modified {
                    items,
                    cache: cache_from_headers(&headers),
                });
            }
            Err(BodyReadError::TooLarge) => {
                return Err(IngestError::BodyTooLarge {
                    limit: config.max_body_bytes,
                });
            }
            Err(BodyReadError::Transport(msg)) => {
                last_error = Some(IngestError::Http(msg));
                if attempt + 1 < total_attempts {
                    sleep_backoff(config, attempt).await;
                    continue;
                }
                break;
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        IngestError::Http("feed poll exhausted retries without a definite outcome".to_string())
    }))
}

async fn read_body_capped(
    mut response: reqwest::Response,
    limit: usize,
) -> Result<Vec<u8>, BodyReadError> {
    if let Some(length) = response.content_length()
        && length > limit as u64
    {
        return Err(BodyReadError::TooLarge);
    }

    let mut body = Vec::with_capacity(limit.min(64 * 1024));
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if body.len().saturating_add(chunk.len()) > limit {
                    return Err(BodyReadError::TooLarge);
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(err) => return Err(BodyReadError::Transport(err.to_string())),
        }
    }
    Ok(body)
}

fn cache_from_headers(headers: &HeaderMap) -> FeedCacheState {
    FeedCacheState {
        etag: header_string(headers, ETAG),
        last_modified: header_string(headers, LAST_MODIFIED),
    }
}

fn merge_cache_state(previous: Option<&FeedCacheState>, headers: &HeaderMap) -> FeedCacheState {
    let etag = header_string(headers, ETAG).or_else(|| previous.and_then(|c| c.etag.clone()));
    let last_modified = header_string(headers, LAST_MODIFIED)
        .or_else(|| previous.and_then(|c| c.last_modified.clone()));
    FeedCacheState {
        etag,
        last_modified,
    }
}

fn header_string(headers: &HeaderMap, name: reqwest::header::HeaderName) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

async fn sleep_backoff(config: &RssPollerConfig, attempt: usize) {
    let factor = 1u32.checked_shl(attempt as u32).unwrap_or(u32::MAX);
    tokio::time::sleep(config.base_backoff.saturating_mul(factor)).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;
    use xxhash_rust::xxh3::xxh3_64;

    const RSS2_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example India Feed</title>
    <link>https://example.in</link>
    <description>Latest headlines</description>
    <item>
      <title>  RBI   cuts repo
        rate to 6.00%  </title>
      <link>https://example.in/news/rbi-cut?utm_source=rss</link>
      <description><![CDATA[<p>Home loan EMIs fall by <b>25 bps</b> across banks.</p>]]></description>
      <pubDate>Mon, 15 Dec 2026 08:30:00 +0000</pubDate>
      <guid isPermaLink="false">rbi-2026-12-15</guid>
    </item>
    <item>
      <title>Chennai reservoir levels rise after monsoon</title>
      <link>https://example.in/news/chennai-reservoir</link>
      <description>Water supply    improved  </description>
      <pubDate>Mon, 15 Dec 2026 07:00:00 +0530</pubDate>
    </item>
    <item>
      <title>Entry without link should be skipped</title>
      <description>No link present</description>
    </item>
    <item>
      <link>https://example.in/news/no-title</link>
      <description>Title missing</description>
    </item>
  </channel>
</rss>
"#;

    const ATOM_FIXTURE: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Jakarta Wire</title>
  <id>urn:uuid:feed-1</id>
  <updated>2026-12-15T09:00:00Z</updated>
  <entry>
    <id>urn:uuid:entry-1</id>
    <title>Jakarta commuter rail extension opens</title>
    <link rel="alternate" href="https://jakarta.example/rail-extension"/>
    <link rel="enclosure" href="https://jakarta.example/img.jpg"/>
    <published>2026-12-15T03:00:00Z</published>
    <summary>  New   stations  connect   commuters  </summary>
  </entry>
  <entry>
    <id>https://jakarta.example/id-only</id>
    <title>Entry with URL id fallback</title>
    <updated>2026-12-15T04:00:00Z</updated>
    <content type="html">&lt;p&gt;Flood   alert issued&lt;/p&gt;</content>
  </entry>
</feed>
"#;

    const RSS1_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns="http://purl.org/rss/1.0/"
         xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel rdf:about="https://sea.example/rss">
    <title>SEA News</title>
    <link>https://sea.example</link>
    <description>RSS 1.0 test</description>
  </channel>
  <item rdf:about="https://sea.example/story-1">
    <title>Manila flood warning issued</title>
    <link>https://sea.example/story-1</link>
    <description>Residents advised to move to higher ground.</description>
    <dc:date>2026-12-15T05:00:00Z</dc:date>
  </item>
</rdf:RDF>
"#;

    fn test_source(rss_url: impl Into<String>) -> FeedSource {
        FeedSource {
            id: "src-in".to_string(),
            name: "Example India".to_string(),
            parent_group: "example-group".to_string(),
            region_id: "in-mh".to_string(),
            lang: "en".to_string(),
            rss_url: rss_url.into(),
        }
    }

    #[test]
    fn parses_rss2_fixture_and_skips_incomplete_entries() {
        let source = test_source("https://example.in/rss.xml");
        let items = parse_feed_bytes(RSS2_FIXTURE.as_bytes(), &source).unwrap();
        assert_eq!(items.len(), 2);
        let first = &items[0];
        assert_eq!(first.title, "RBI cuts repo rate to 6.00%");
        assert_eq!(first.url, "https://example.in/news/rbi-cut?utm_source=rss");
        assert_eq!(first.summary, "Home loan EMIs fall by 25 bps across banks.");
        assert_eq!(first.source_id, "src-in");
        assert_eq!(first.parent_group, "example-group");
        assert_eq!(first.region_id, "in-mh");
        assert_eq!(first.lang, "en");
        assert_eq!(first.published_at, 1_797_323_400);
        assert_eq!(first.article_id, compute_article_id(&source.id, &first.url));

        let second = &items[1];
        assert_eq!(second.title, "Chennai reservoir levels rise after monsoon");
        assert_eq!(second.summary, "Water supply improved");
        assert_eq!(second.published_at, 1_797_298_200);
        assert_ne!(first.article_id, second.article_id);
    }

    #[test]
    fn article_id_is_deterministic_and_source_scoped() {
        let source = test_source("https://example.in/rss.xml");
        let items_a = parse_feed_bytes(RSS2_FIXTURE.as_bytes(), &source).unwrap();
        let items_b = parse_feed_bytes(RSS2_FIXTURE.as_bytes(), &source).unwrap();
        assert_eq!(items_a, items_b);

        let mut other_source = source.clone();
        other_source.id = "src-other".to_string();
        let items_c = parse_feed_bytes(RSS2_FIXTURE.as_bytes(), &other_source).unwrap();
        assert_ne!(items_a[0].article_id, items_c[0].article_id);

        // Exact manual xxh3_64 check on source_id || '\0' || canonical URL.
        let mut expected_input = Vec::new();
        expected_input.extend_from_slice(b"src-in");
        expected_input.push(0);
        expected_input.extend_from_slice(b"https://example.in/news/rbi-cut?utm_source=rss");
        assert_eq!(items_a[0].article_id, xxh3_64(&expected_input));
    }

    #[test]
    fn parses_atom_and_rss1_fixtures() {
        let source = test_source("https://jakarta.example/atom.xml");
        let items = parse_feed_bytes(ATOM_FIXTURE.as_bytes(), &source).unwrap();
        assert_eq!(items.len(), 2);

        assert_eq!(items[0].title, "Jakarta commuter rail extension opens");
        assert_eq!(items[0].url, "https://jakarta.example/rail-extension");
        assert_eq!(items[0].summary, "New stations connect commuters");
        assert_eq!(items[0].published_at, 1_797_303_600);

        assert_eq!(items[1].title, "Entry with URL id fallback");
        assert_eq!(items[1].url, "https://jakarta.example/id-only");
        assert_eq!(items[1].summary, "Flood alert issued");
        assert_eq!(items[1].published_at, 1_797_307_200);

        let rss1_items = parse_feed_bytes(RSS1_FIXTURE.as_bytes(), &source).unwrap();
        assert_eq!(rss1_items.len(), 1);
        assert_eq!(rss1_items[0].title, "Manila flood warning issued");
        assert_eq!(rss1_items[0].url, "https://sea.example/story-1");
        assert_eq!(
            rss1_items[0].summary,
            "Residents advised to move to higher ground."
        );
        assert_eq!(rss1_items[0].published_at, 1_797_310_800);
    }

    #[test]
    fn rejects_invalid_feed_bytes() {
        let source = test_source("https://example.in/rss.xml");
        let err = parse_feed_bytes(b"not xml at all", &source).unwrap_err();
        assert!(matches!(err, IngestError::FeedParse(_)));
    }

    struct MockServer {
        addr: std::net::SocketAddr,
        task: JoinHandle<()>,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
    }

    impl MockServer {
        async fn start<F>(handler: F) -> Self
        where
            F: Fn(usize, &str) -> String + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handler = Arc::new(handler);
            let requests = Arc::new(AtomicUsize::new(0));
            let active = Arc::new(AtomicUsize::new(0));
            let max_active = Arc::new(AtomicUsize::new(0));
            let active_bg = Arc::clone(&active);
            let max_active_bg = Arc::clone(&max_active);
            let task = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let handler = Arc::clone(&handler);
                    let requests = Arc::clone(&requests);
                    let active = Arc::clone(&active_bg);
                    let max_active = Arc::clone(&max_active_bg);
                    tokio::spawn(async move {
                        let mut buf = Vec::with_capacity(1024);
                        let mut tmp = [0u8; 1024];
                        loop {
                            match stream.read(&mut tmp).await {
                                Ok(0) => break,
                                Ok(n) => {
                                    buf.extend_from_slice(&tmp[..n]);
                                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                        break;
                                    }
                                }
                                Err(_) => return,
                            }
                        }
                        if buf.is_empty() {
                            return;
                        }
                        let req = String::from_utf8_lossy(&buf).into_owned();
                        let idx = requests.fetch_add(1, Ordering::SeqCst);
                        let now_active = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(now_active, Ordering::SeqCst);
                        let response = handler(idx, &req);
                        // Optional synthetic Think time encoded in handler via path is not needed;
                        // concurrency tests use this handler-side delay.
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        let _ = stream.write_all(response.as_bytes()).await;
                        let _ = stream.shutdown().await;
                        active.fetch_sub(1, Ordering::SeqCst);
                    });
                }
            });
            Self {
                addr,
                task,
                active,
                max_active,
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{}", self.addr, path)
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn http_response(status: &str, headers: &[(&str, &str)], body: &str) -> String {
        let mut out = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        out.push_str("\r\n");
        out.push_str(body);
        out
    }

    fn test_config() -> RssPollerConfig {
        RssPollerConfig {
            timeout: Duration::from_secs(2),
            max_concurrency: 4,
            max_retries: 2,
            base_backoff: Duration::from_millis(5),
            user_agent: "OpenScrollTest/0.1".to_string(),
            max_body_bytes: 64 * 1024,
        }
    }

    #[tokio::test]
    async fn polls_feed_200_then_conditional_get_304() {
        let server = MockServer::start(|_, req| {
            let lower = req.to_ascii_lowercase();
            if lower.contains("if-none-match: \"v1\"")
                && lower.contains("if-modified-since: mon, 15 dec 2026 08:00:00 gmt")
            {
                http_response("304 Not Modified", &[("ETag", "\"v1\"")], "")
            } else {
                http_response(
                    "200 OK",
                    &[
                        ("Content-Type", "application/rss+xml; charset=utf-8"),
                        ("ETag", "\"v1\""),
                        ("Last-Modified", "Mon, 15 Dec 2026 08:00:00 GMT"),
                    ],
                    RSS2_FIXTURE,
                )
            }
        })
        .await;

        let poller = RssPoller::new(test_config()).unwrap();
        let source = test_source(server.url("/rss.xml"));

        let first = poller.poll_one(&source, None).await.unwrap();
        let PollOutcome::Modified { items, cache } = &first else {
            panic!("expected Modified on first poll");
        };
        assert_eq!(items.len(), 2);
        assert_eq!(cache.etag.as_deref(), Some("\"v1\""));
        assert_eq!(
            cache.last_modified.as_deref(),
            Some("Mon, 15 Dec 2026 08:00:00 GMT")
        );

        let second = poller.poll_one(&source, Some(cache)).await.unwrap();
        match second {
            PollOutcome::NotModified { cache } => {
                assert_eq!(cache.etag.as_deref(), Some("\"v1\""));
                assert_eq!(
                    cache.last_modified.as_deref(),
                    Some("Mon, 15 Dec 2026 08:00:00 GMT")
                );
                assert!(cache.last_modified.is_some());
            }
            other => panic!("expected NotModified, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn retries_transient_503_and_429_with_backoff() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_handler = Arc::clone(&attempts);
        let server = MockServer::start(move |idx, _req| {
            attempts_handler.fetch_add(1, Ordering::SeqCst);
            match idx {
                0 => http_response("503 Service Unavailable", &[], "busy"),
                1 => http_response(
                    "429 Too Many Requests",
                    &[("Retry-After", "0")],
                    "slow down",
                ),
                _ => http_response("200 OK", &[("ETag", "\"retry-ok\"")], RSS2_FIXTURE),
            }
        })
        .await;

        let config = RssPollerConfig {
            max_retries: 3,
            base_backoff: Duration::from_millis(1),
            ..test_config()
        };
        let poller = RssPoller::new(config).unwrap();
        let source = test_source(server.url("/rss.xml"));

        let outcome = poller.poll_one(&source, None).await.unwrap();
        assert_eq!(outcome.items().len(), 2);
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        assert_eq!(outcome.cache().etag.as_deref(), Some("\"retry-ok\""));
    }

    #[tokio::test]
    async fn returns_error_after_exhausting_retries() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_handler = Arc::clone(&attempts);
        let server = MockServer::start(move |_, _req| {
            attempts_handler.fetch_add(1, Ordering::SeqCst);
            http_response("500 Internal Server Error", &[], "down")
        })
        .await;

        let config = RssPollerConfig {
            max_retries: 2,
            base_backoff: Duration::from_millis(1),
            ..test_config()
        };
        let poller = RssPoller::new(config).unwrap();
        let source = test_source(server.url("/rss.xml"));

        let err = poller.poll_one(&source, None).await.unwrap_err();
        assert!(
            matches!(err, IngestError::HttpStatus { status: 500, .. }),
            "unexpected error: {err}"
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn rejects_oversized_body_without_retry() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_handler = Arc::clone(&attempts);
        let big_body = format!("<rss><channel>{}</channel></rss>", "x".repeat(4096));
        let server = MockServer::start(move |_, _req| {
            attempts_handler.fetch_add(1, Ordering::SeqCst);
            http_response("200 OK", &[], &big_body)
        })
        .await;

        let config = RssPollerConfig {
            max_body_bytes: 1024,
            max_retries: 2,
            base_backoff: Duration::from_millis(1),
            ..test_config()
        };
        let poller = RssPoller::new(config).unwrap();
        let source = test_source(server.url("/huge.xml"));

        let err = poller.poll_one(&source, None).await.unwrap_err();
        assert!(
            matches!(err, IngestError::BodyTooLarge { limit: 1024 }),
            "unexpected error: {err}"
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn poll_batch_runs_concurrently_and_isolates_failures() {
        let server = MockServer::start(|_, req| {
            if req.starts_with("GET /good-a") || req.starts_with("GET /good-b") {
                http_response("200 OK", &[], RSS2_FIXTURE)
            } else if req.starts_with("GET /bad-feed") {
                http_response("200 OK", &[], "not a valid feed")
            } else {
                http_response("404 Not Found", &[], "missing")
            }
        })
        .await;

        let config = RssPollerConfig {
            max_concurrency: 2,
            max_retries: 0,
            base_backoff: Duration::from_millis(1),
            ..test_config()
        };
        let poller = RssPoller::new(config).unwrap();

        let mut sources = Vec::new();
        for (id, path) in [
            ("good-a", "/good-a"),
            ("missing", "/missing"),
            ("good-b", "/good-b"),
            ("bad-feed", "/bad-feed"),
        ] {
            let mut source = test_source(server.url(path));
            source.id = id.to_string();
            sources.push((source, None));
        }

        let results = poller.poll_batch(&sources).await;
        assert_eq!(results.len(), 4);
        assert_eq!(results[0].0, "good-a");
        assert_eq!(results[0].1.as_ref().unwrap().items().len(), 2);
        assert!(matches!(
            results[1].1,
            Err(IngestError::HttpStatus { status: 404, .. })
        ));
        assert_eq!(results[2].0, "good-b");
        assert_eq!(results[2].1.as_ref().unwrap().items().len(), 2);
        assert!(matches!(results[3].1, Err(IngestError::FeedParse(_))));

        assert!(
            server.max_active.load(Ordering::SeqCst) >= 2,
            "batch should execute requests concurrently"
        );
        assert!(
            server.max_active.load(Ordering::SeqCst) <= 2,
            "concurrency cap must be respected, saw {}",
            server.max_active.load(Ordering::SeqCst)
        );
        assert_eq!(server.active.load(Ordering::SeqCst), 0);
    }
}
