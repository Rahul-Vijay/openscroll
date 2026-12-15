//! Production batch/daemon worker (`openscroll-ingest run`).
//!
//! Orchestrates a full Stages 01–05 edition cycle: poll RSS feeds, fetch and
//! extract article HTML with bounded concurrency, wire-dedup/cluster/score
//! through [`Stage01Pipeline`], synthesize grounded story cards, persist the
//! DuckDB drift audit ledger, atomically write the `rkyv` edition snapshot,
//! and optionally notify `openscroll-serve` via `POST /v1/admin/reload`.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use openscroll_core::contracts::RawArticle;
use openscroll_core::geo::{GeoError, GeoNormalizer};
use openscroll_core::lint::{Neutralizer, NeutralizerError};
use openscroll_core::masker::{EntityMasker, MaskerError};
use openscroll_core::registry::{OwnershipGraph, RegistryError, SourceRegistry};
use openscroll_core::scoring::ScoringParams;
use openscroll_core::storyline::{Storyline, StorylineConfig};
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::archive::InMemoryArchive;
use crate::audit::{AuditError, DriftAuditLedger};
use crate::cluster::ClusterConfig;
use crate::edition::{
    EditionCompileConfig, EditionCompileContext, EditionError, build_default_zoom_blocks,
    compile_and_write_edition,
};
use crate::embed::{
    BGE_M3_EMBEDDING_DIM, DEFAULT_MAX_SEQ_LEN, EmbedError, HashProjectionEmbedder,
    OnnxBgeM3Config, OnnxBgeM3Embedder, PoolingStrategy, TextEmbedder,
};
use crate::feed::{FeedCacheState, FeedSource, RssPoller, RssPollerConfig};
use crate::html::HtmlExtractor;
use crate::llm::{LlmClient, LlmError, OpenAiCompatClient, OpenAiCompatConfig};
use crate::pipeline::{PipelineError, Stage01Pipeline};
use crate::synthesize::{BreakingGateConfig, SynthesisConfig};

const HTML_FETCH_CONCURRENCY: usize = 8;
const HTML_FETCH_TIMEOUT_SECS: u64 = 15;
const MAX_HTML_BYTES: usize = 2 * 1024 * 1024;
const RELOAD_TIMEOUT_SECS: u64 = 10;
const USER_AGENT: &str = "OpenScrollBot/0.1 (+https://github.com/Rahul-Vijay/openscroll)";

/// Manual error enum covering every worker failure mode.
#[derive(Debug)]
pub enum RunnerError {
    Io(std::io::Error),
    Config(String),
    Registry(RegistryError),
    Geo(GeoError),
    Masker(MaskerError),
    Lint(NeutralizerError),
    Embed(EmbedError),
    Llm(LlmError),
    Audit(AuditError),
    Edition(EditionError),
    Pipeline(PipelineError),
    ReloadFailed(String),
}

impl fmt::Display for RunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Config(msg) => write!(f, "invalid worker configuration: {msg}"),
            Self::Registry(err) => write!(f, "registry error: {err}"),
            Self::Geo(err) => write!(f, "geo registry error: {err}"),
            Self::Masker(err) => write!(f, "entity masker error: {err}"),
            Self::Lint(err) => write!(f, "lint registry error: {err}"),
            Self::Embed(err) => write!(f, "embedder error: {err}"),
            Self::Llm(err) => write!(f, "LLM client error: {err}"),
            Self::Audit(err) => write!(f, "audit ledger error: {err}"),
            Self::Edition(err) => write!(f, "edition compile error: {err}"),
            Self::Pipeline(err) => write!(f, "Stage 01 pipeline error: {err}"),
            Self::ReloadFailed(msg) => write!(f, "reload notification failed: {msg}"),
        }
    }
}

impl std::error::Error for RunnerError {}

impl From<std::io::Error> for RunnerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<RegistryError> for RunnerError {
    fn from(err: RegistryError) -> Self {
        Self::Registry(err)
    }
}

impl From<GeoError> for RunnerError {
    fn from(err: GeoError) -> Self {
        Self::Geo(err)
    }
}

impl From<MaskerError> for RunnerError {
    fn from(err: MaskerError) -> Self {
        Self::Masker(err)
    }
}

impl From<NeutralizerError> for RunnerError {
    fn from(err: NeutralizerError) -> Self {
        Self::Lint(err)
    }
}

impl From<EmbedError> for RunnerError {
    fn from(err: EmbedError) -> Self {
        Self::Embed(err)
    }
}

impl From<LlmError> for RunnerError {
    fn from(err: LlmError) -> Self {
        Self::Llm(err)
    }
}

impl From<AuditError> for RunnerError {
    fn from(err: AuditError) -> Self {
        Self::Audit(err)
    }
}

impl From<EditionError> for RunnerError {
    fn from(err: EditionError) -> Self {
        Self::Edition(err)
    }
}

impl From<PipelineError> for RunnerError {
    fn from(err: PipelineError) -> Self {
        Self::Pipeline(err)
    }
}

/// Runtime configuration for the production worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerConfig {
    pub registries_dir: PathBuf,
    pub snapshot_out: PathBuf,
    pub audit_db: PathBuf,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_api_key: String,
    pub onnx_model: Option<PathBuf>,
    pub onnx_tokenizer: Option<PathBuf>,
    pub onnx_dylib: Option<PathBuf>,
    pub reload_url: Option<String>,
    pub interval_secs: u64,
    pub max_articles_per_feed: usize,
    pub edition_id_prefix: String,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            registries_dir: PathBuf::from("registries"),
            snapshot_out: PathBuf::from("data/edition.rkyv"),
            audit_db: PathBuf::from("data/audit.duckdb"),
            llm_base_url: env_nonempty(&["OPENSCROLL_LLM_BASE_URL", "OPENAI_BASE_URL"])
                .unwrap_or_default(),
            llm_model: env_nonempty(&["OPENSCROLL_LLM_MODEL"]).unwrap_or_default(),
            llm_api_key: env_nonempty(&["OPENSCROLL_LLM_API_KEY", "OPENAI_API_KEY"])
                .unwrap_or_default(),
            onnx_model: None,
            onnx_tokenizer: None,
            onnx_dylib: None,
            reload_url: None,
            interval_secs: 0,
            max_articles_per_feed: 10,
            edition_id_prefix: "ed".to_string(),
        }
    }
}

impl RunnerConfig {
    /// Validates the mandatory fields and cross-field invariants.
    pub fn validate(&self) -> Result<(), RunnerError> {
        if self.llm_base_url.trim().is_empty() {
            return Err(RunnerError::Config(
                "llm_base_url must not be empty (pass --llm-base-url or set OPENSCROLL_LLM_BASE_URL / OPENAI_BASE_URL)"
                    .to_string(),
            ));
        }
        if self.llm_model.trim().is_empty() {
            return Err(RunnerError::Config(
                "llm_model must not be empty (pass --llm-model or set OPENSCROLL_LLM_MODEL)"
                    .to_string(),
            ));
        }
        if self.max_articles_per_feed == 0 {
            return Err(RunnerError::Config(
                "max_articles_per_feed must be at least 1".to_string(),
            ));
        }
        if self.onnx_model.is_some() != self.onnx_tokenizer.is_some() {
            return Err(RunnerError::Config(
                "onnx_model and onnx_tokenizer must either both be set or both be omitted"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Parses `run` subcommand flags supporting both `--flag value` and `--flag=value`.
    pub fn from_cli_args(args: &[String]) -> Result<Self, RunnerError> {
        let mut config = Self::default();
        let mut once = false;
        let mut index = 0usize;

        while index < args.len() {
            let arg = &args[index];
            if !arg.starts_with("--") {
                return Err(RunnerError::Config(format!(
                    "unexpected positional argument: {arg}"
                )));
            }

            let (name, inline_value) = match arg.split_once('=') {
                Some((name, value)) => (name, Some(value.to_string())),
                None => (arg.as_str(), None),
            };

            if name == "--once" {
                if inline_value.is_some() {
                    return Err(RunnerError::Config(
                        "--once does not accept a value".to_string(),
                    ));
                }
                once = true;
                index += 1;
                continue;
            }

            let value = match inline_value {
                Some(value) => value,
                None => {
                    let next = args.get(index + 1);
                    match next {
                        Some(next) if !next.starts_with("--") => {
                            index += 1;
                            next.clone()
                        }
                        _ => {
                            return Err(RunnerError::Config(format!(
                                "missing value for flag {name}"
                            )));
                        }
                    }
                }
            };

            match name {
                "--registries-dir" => config.registries_dir = PathBuf::from(value),
                "--snapshot-out" => config.snapshot_out = PathBuf::from(value),
                "--audit-db" => config.audit_db = PathBuf::from(value),
                "--llm-base-url" => config.llm_base_url = value,
                "--llm-model" => config.llm_model = value,
                "--llm-api-key" => config.llm_api_key = value,
                "--onnx-model" => config.onnx_model = Some(PathBuf::from(value)),
                "--onnx-tokenizer" => config.onnx_tokenizer = Some(PathBuf::from(value)),
                "--onnx-dylib" => config.onnx_dylib = Some(PathBuf::from(value)),
                "--reload-url" => config.reload_url = Some(value),
                "--interval-secs" => {
                    config.interval_secs = value.parse::<u64>().map_err(|err| {
                        RunnerError::Config(format!(
                            "invalid value for --interval-secs: {value} ({err})"
                        ))
                    })?;
                }
                "--max-articles-per-feed" => {
                    config.max_articles_per_feed = value.parse::<usize>().map_err(|err| {
                        RunnerError::Config(format!(
                            "invalid value for --max-articles-per-feed: {value} ({err})"
                        ))
                    })?;
                }
                "--edition-id-prefix" | "--edition-id" => config.edition_id_prefix = value,
                other => {
                    return Err(RunnerError::Config(format!("unknown flag: {other}")));
                }
            }
            index += 1;
        }

        if once {
            config.interval_secs = 0;
        }
        Ok(config)
    }
}

fn env_nonempty(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(value) = std::env::var(name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Loaded, cross-validated registries required for one worker cycle.
pub struct RunnerRegistries {
    pub sources: SourceRegistry,
    pub ownership: OwnershipGraph,
    pub geo: GeoNormalizer,
    pub masker: EntityMasker,
    pub neutralizer: Neutralizer,
}

impl RunnerRegistries {
    /// Loads all five registries from `dir` and validates source-ownership references.
    pub fn load_from_dir(dir: &Path) -> Result<Self, RunnerError> {
        let sources = SourceRegistry::from_yaml_file(dir.join("sources.yaml"))?;
        let ownership = OwnershipGraph::from_json_file(dir.join("ownership_graph.json"))?;
        ownership.validate_sources(&sources)?;
        let geo = GeoNormalizer::from_json_str(&read_text_file(&dir.join("geo_aliases.json"))?)?;
        let masker =
            EntityMasker::from_json_str(&read_text_file(&dir.join("entity_mask_dict.json"))?)?;
        let neutralizer =
            Neutralizer::from_json_str(&read_text_file(&dir.join("neutral_verbs.json"))?)?;
        Ok(Self {
            sources,
            ownership,
            geo,
            masker,
            neutralizer,
        })
    }
}

fn read_text_file(path: &Path) -> Result<String, RunnerError> {
    std::fs::read_to_string(path).map_err(|err| {
        RunnerError::Io(std::io::Error::new(
            err.kind(),
            format!("failed to read {}: {err}", path.display()),
        ))
    })
}

/// Concise cycle metrics emitted by the worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RunnerReport {
    pub edition_id: String,
    pub feeds_polled: usize,
    pub feeds_succeeded: usize,
    pub feeds_failed: usize,
    pub articles_fetched: usize,
    pub articles_ingested: usize,
    pub clusters_published: usize,
    pub clusters_held: usize,
    pub snapshot_path: PathBuf,
    pub snapshot_bytes: usize,
    pub reload_notified: bool,
}

/// Runs one complete edition cycle with injected dependencies.
pub async fn run_once_with_deps<E: TextEmbedder>(
    config: &RunnerConfig,
    registries: RunnerRegistries,
    llm: &dyn LlmClient,
    embedder: E,
    now_unix: i64,
) -> Result<RunnerReport, RunnerError> {
    // 1. Poll all registered feeds with per-feed failure isolation.
    let poller = RssPoller::new(RssPollerConfig::default())
        .map_err(|err| RunnerError::Config(format!("failed to build RSS poller: {err}")))?;
    let batch: Vec<(FeedSource, Option<FeedCacheState>)> = registries
        .sources
        .sources()
        .iter()
        .map(|entry| (FeedSource::from(entry), None))
        .collect();
    let feeds_polled = batch.len();
    let poll_results = poller.poll_batch(&batch).await;

    let mut feeds_succeeded = 0usize;
    let mut feeds_failed = 0usize;
    let mut feed_items = Vec::new();
    for (source_id, result) in poll_results {
        match result {
            Ok(outcome) => {
                feeds_succeeded += 1;
                for item in outcome
                    .items()
                    .iter()
                    .take(config.max_articles_per_feed)
                {
                    feed_items.push(item.clone());
                }
            }
            Err(err) => {
                feeds_failed += 1;
                eprintln!("openscroll-ingest: feed {source_id} failed: {err}");
            }
        }
    }
    let articles_fetched = feed_items.len();

    // 2. Fetch article HTML concurrently with bounded permits, timeout, and byte cap.
    let html_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(HTML_FETCH_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|err| {
            RunnerError::Config(format!("failed to build article HTTP client: {err}"))
        })?;
    let semaphore = Arc::new(Semaphore::new(HTML_FETCH_CONCURRENCY));
    let mut handles = Vec::with_capacity(feed_items.len());
    for item in &feed_items {
        let permit = semaphore.clone().acquire_owned().await.map_err(|err| {
            RunnerError::Config(format!("article fetch semaphore closed: {err}"))
        })?;
        let client = html_client.clone();
        let url = item.url.clone();
        handles.push(tokio::spawn(async move {
            let _permit = permit;
            match tokio::time::timeout(
                Duration::from_secs(HTML_FETCH_TIMEOUT_SECS),
                fetch_html_bytes(&client, &url),
            )
            .await
            {
                Ok(Some(bytes)) => Some(bytes),
                _ => None,
            }
        }));
    }
    let mut html_pages: Vec<Option<Vec<u8>>> = Vec::with_capacity(handles.len());
    for handle in handles {
        html_pages.push(handle.await.unwrap_or_default());
    }

    // 3. Extract clean bodies with a single reusable Bump arena, falling back to RSS text.
    let mut extractor = HtmlExtractor::new();
    let mut articles = Vec::with_capacity(feed_items.len());
    for (item, html) in feed_items.into_iter().zip(html_pages) {
        let (body_text, citations) = match html {
            Some(bytes) => match extractor.extract(&bytes) {
                Ok(page) if !page.body_text.trim().is_empty() => {
                    (page.body_text, page.citations)
                }
                _ => (fallback_body(&item), Vec::new()),
            },
            None => (fallback_body(&item), Vec::new()),
        };
        let article_id = RawArticle::compute_id(&item.source_id, &item.url);
        articles.push(RawArticle {
            article_id,
            source_id: item.source_id,
            url: item.url,
            lang: item.lang,
            published_at: item.published_at,
            title: item.title,
            body_text,
            citations,
        });
    }

    // 4. Stage 01 ingest: wire dedup, geo/NER, embedding, HNSW clustering, storylines.
    let RunnerRegistries {
        sources,
        ownership,
        geo,
        masker,
        neutralizer,
    } = registries;
    let embedder_dims = embedder.dim();
    let mut pipeline = Stage01Pipeline::new(
        sources,
        ownership,
        geo,
        masker.clone(),
        embedder,
        ClusterConfig {
            dims: embedder_dims,
            ..ClusterConfig::default()
        },
        StorylineConfig::default(),
    )?;

    let mut articles_ingested = 0usize;
    for article in articles {
        pipeline.ingest_article(article)?;
        articles_ingested += 1;
    }
    let clusters = pipeline.export_clusters()?;
    pipeline.sync_storylines()?;
    let storylines: Vec<Storyline> = pipeline.storylines().into_iter().cloned().collect();

    // 5. Compile and atomically write the edition snapshot, recording DuckDB audit rows.
    ensure_parent_dir(&config.audit_db)?;
    ensure_parent_dir(&config.snapshot_out)?;
    let mut ledger = DriftAuditLedger::open_file(&config.audit_db)?;
    let archive = InMemoryArchive::new();
    let edition_number = u64::try_from(now_unix).unwrap_or(0);
    let edition_id = format!("{}-{edition_number}", config.edition_id_prefix);
    let blocks = build_default_zoom_blocks(pipeline.geo());
    let compile_config = EditionCompileConfig {
        edition_id: edition_number,
        now_unix,
        blocks,
        breaking_gate: BreakingGateConfig::default(),
        scoring_params: ScoringParams::default(),
        synthesis_config: SynthesisConfig::default(),
    };
    let output = {
        let mut context = EditionCompileContext {
            sources: pipeline.sources(),
            ownership: pipeline.ownership(),
            masker: &masker,
            neutralizer: &neutralizer,
            llm,
            embedder: pipeline.embedder(),
            archive: &archive,
            audit_ledger: &mut ledger,
            config: &compile_config,
        };
        compile_and_write_edition(&clusters, &storylines, &mut context, &config.snapshot_out)
            .await?
    };
    let snapshot_bytes = usize::try_from(std::fs::metadata(&config.snapshot_out)?.len())
        .unwrap_or(usize::MAX);

    // 6. Optionally notify openscroll-serve to hot-reload the new snapshot.
    let reload_notified = match &config.reload_url {
        Some(url) => {
            notify_reload(url).await?;
            true
        }
        None => false,
    };

    Ok(RunnerReport {
        edition_id,
        feeds_polled,
        feeds_succeeded,
        feeds_failed,
        articles_fetched,
        articles_ingested,
        clusters_published: output.published_cards.len(),
        clusters_held: output.held_cluster_ids.len(),
        snapshot_path: config.snapshot_out.clone(),
        snapshot_bytes,
        reload_notified,
    })
}

fn fallback_body(item: &crate::feed::FeedItem) -> String {
    if !item.summary.trim().is_empty() {
        item.summary.clone()
    } else {
        item.title.clone()
    }
}

async fn fetch_html_bytes(client: &reqwest::Client, url: &str) -> Option<Vec<u8>> {
    let mut response = client.get(url).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    if let Some(length) = response.content_length()
        && length > MAX_HTML_BYTES as u64
    {
        return None;
    }
    let mut body = Vec::with_capacity(MAX_HTML_BYTES.min(64 * 1024));
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if body.len().saturating_add(chunk.len()) > MAX_HTML_BYTES {
                    return None;
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => return None,
        }
    }
    Some(body)
}

async fn notify_reload(url: &str) -> Result<(), RunnerError> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(RELOAD_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|err| {
            RunnerError::Config(format!("failed to build reload HTTP client: {err}"))
        })?;
    let response = client
        .post(url)
        .send()
        .await
        .map_err(|err| RunnerError::ReloadFailed(format!("POST {url}: {err}")))?;
    let status = response.status();
    if !status.is_success() {
        return Err(RunnerError::ReloadFailed(format!(
            "POST {url} returned HTTP {}",
            status.as_u16()
        )));
    }
    Ok(())
}

fn ensure_parent_dir(path: &Path) -> Result<(), RunnerError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Production entry point: validates config, loads registries, builds clients, and runs one cycle.
pub async fn run_once(config: &RunnerConfig) -> Result<RunnerReport, RunnerError> {
    config.validate()?;
    let registries = RunnerRegistries::load_from_dir(&config.registries_dir)?;
    let llm = OpenAiCompatClient::new(OpenAiCompatConfig {
        base_url: config.llm_base_url.clone(),
        api_key: config.llm_api_key.clone(),
        model: config.llm_model.clone(),
        ..OpenAiCompatConfig::default()
    })?;
    let now_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0);

    match (&config.onnx_model, &config.onnx_tokenizer) {
        (Some(model_path), Some(tokenizer_path)) => {
            let embedder = OnnxBgeM3Embedder::from_config(OnnxBgeM3Config {
                model_path: model_path.clone(),
                tokenizer_path: tokenizer_path.clone(),
                dylib_path: config.onnx_dylib.clone(),
                max_seq_len: DEFAULT_MAX_SEQ_LEN,
                pooling: PoolingStrategy::Cls,
                intra_threads: 1,
            })?;
            run_once_with_deps(config, registries, &llm, embedder, now_unix).await
        }
        _ => {
            let embedder = HashProjectionEmbedder::new(BGE_M3_EMBEDDING_DIM);
            run_once_with_deps(config, registries, &llm, embedder, now_unix).await
        }
    }
}

/// Runs the worker immediately and then every `interval_secs` until `Ctrl-C` interrupts.
pub async fn run_daemon(config: &RunnerConfig) -> Result<(), RunnerError> {
    config.validate()?;
    loop {
        let report = run_once(config).await?;
        println!(
            "openscroll-ingest cycle: edition={} feeds={}/{} failed={} fetched={} ingested={} published={} held={} snapshot={} ({} bytes) reload_notified={}",
            report.edition_id,
            report.feeds_succeeded,
            report.feeds_polled,
            report.feeds_failed,
            report.articles_fetched,
            report.articles_ingested,
            report.clusters_published,
            report.clusters_held,
            report.snapshot_path.display(),
            report.snapshot_bytes,
            report.reload_notified
        );
        if config.interval_secs == 0 {
            return Ok(());
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(config.interval_secs)) => {}
            signal = tokio::signal::ctrl_c() => {
                signal?;
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use openscroll_core::snapshot::LoadedEdition;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::task::JoinHandle;

    use crate::llm::{LlmRequest, LlmResponse};

    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");
    const GEO_JSON: &str = include_str!("../../../registries/geo_aliases.json");
    const MASK_JSON: &str = include_str!("../../../registries/entity_mask_dict.json");
    const NEUTRAL_JSON: &str = include_str!("../../../registries/neutral_verbs.json");

    const RBI_SUMMARY: &str = "The Reserve Bank of India cut the repo rate by 25 basis points to 6.00 percent on Monday, a decision that lowers home loan interest costs for borrowers across the country while banks adjust deposit rates and lending terms for customers nationwide today, and financial planners review household budgets and savings plans carefully after the announcement.";

    const ARTICLE_BODY: &str = "The Reserve Bank of India Monetary Policy Committee cut the repo rate by 25 bps to 6.00 percent on Monday, lowering floating home loan EMIs and prompting commercial banks to revise fixed deposit yields across all maturities nationwide. Governor officials noted that retail inflation stayed within the target band and projected steady growth through the next fiscal year.";

    struct ScriptedLlm {
        calls: AtomicUsize,
    }

    impl ScriptedLlm {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl LlmClient for ScriptedLlm {
        fn complete<'a>(
            &'a self,
            request: &'a LlmRequest,
        ) -> Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let system = request
                .messages
                .first()
                .map(|message| message.content.as_str())
                .unwrap_or("");
            let content = if system.contains("rubric extractor") {
                r#"{"domain_score":9.0,"population_scale":8.5,"action_class":"Enacted","evidence_score":8.8,"gravity_half_life_hours":8.0,"gravity_exponent":1.5}"#.to_string()
            } else if system.contains("claim-matrix") {
                r#"{"corroborated_facts":["The Reserve Bank of India cut the repo rate by 25 bps to 6.00 percent."],"unverified_claims":[],"official_counter_records":[],"evidence_gap":null,"claim_tracker_status":"Corroborated","outlet_framings":[]}"#.to_string()
            } else {
                format!(
                    r#"{{"headline_neutral":"RBI cuts repo rate by 25 bps","summary_60w":"{RBI_SUMMARY}"}}"#
                )
            };
            Box::pin(async move {
                Ok(LlmResponse {
                    content,
                    model: "offline-runner-mock".to_string(),
                    usage: None,
                })
            })
        }
    }

    fn base_config() -> RunnerConfig {
        RunnerConfig {
            registries_dir: PathBuf::from("registries"),
            snapshot_out: PathBuf::from("out/edition.rkyv"),
            audit_db: PathBuf::from("out/audit.duckdb"),
            llm_base_url: "http://127.0.0.1:11434/v1".to_string(),
            llm_model: "test-model".to_string(),
            llm_api_key: String::new(),
            onnx_model: None,
            onnx_tokenizer: None,
            onnx_dylib: None,
            reload_url: None,
            interval_secs: 0,
            max_articles_per_feed: 10,
            edition_id_prefix: "ed".to_string(),
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "openscroll-runner-{label}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn custom_registries(sources_yaml: &str) -> RunnerRegistries {
        RunnerRegistries {
            sources: SourceRegistry::from_yaml_str(sources_yaml).expect("sources"),
            ownership: OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("ownership"),
            geo: GeoNormalizer::from_json_str(GEO_JSON).expect("geo"),
            masker: EntityMasker::from_json_str(MASK_JSON).expect("masker"),
            neutralizer: Neutralizer::from_json_str(NEUTRAL_JSON).expect("neutralizer"),
        }
    }

    fn spawn_server<F>(listener: TcpListener, handler: F) -> JoinHandle<()>
    where
        F: Fn(&str, &str) -> (u16, String) + Send + Sync + 'static,
    {
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let Some((method, path)) = read_http_request(&mut stream).await else {
                        return;
                    };
                    let (status, body) = handler(&method, &path);
                    let _ = write_http_response(&mut stream, status, &body).await;
                });
            }
        })
    }

    async fn read_http_request(stream: &mut TcpStream) -> Option<(String, String)> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..read]);
            if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..pos]);
                let line = head.lines().next().unwrap_or("");
                let mut parts = line.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();
                return Some((method, path));
            }
        }
    }

    async fn write_http_response(
        stream: &mut TcpStream,
        status: u16,
        body: &str,
    ) -> std::io::Result<()> {
        let reason = match status {
            200 => "OK",
            404 => "Not Found",
            500 => "Internal Server Error",
            _ => "Status",
        };
        let head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).await?;
        stream.write_all(body.as_bytes()).await
    }

    fn rss_feed(base_url: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<title>Mock Feed</title>
<link>{base_url}</link>
<description>Offline mock feed</description>
<item>
<title>RBI cuts repo rate by 25 bps to 6.00%</title>
<link>{base_url}/article-1</link>
<description>Fallback summary text.</description>
<pubDate>Tue, 15 Dec 2026 10:00:00 GMT</pubDate>
</item>
</channel></rss>"#
        )
    }

    fn article_html() -> String {
        format!(
            r#"<html><head><title>RBI cuts repo rate</title></head><body><nav>Menu Home</nav><article><h1>RBI cuts repo rate by 25 bps to 6.00%</h1><p>{ARTICLE_BODY}</p></article></body></html>"#
        )
    }

    fn single_source_yaml(rss_url: &str) -> String {
        format!(
            "version: 1\nsources:\n  - id: rbi_press\n    name: Reserve Bank of India (Press Releases)\n    parent_group: official_rbi\n    outlet_type: official_primary\n    region_id: IN\n    lang: en\n    rss_url: {rss_url}\n"
        )
    }

    #[test]
    fn cli_parser_supports_both_syntaxes_once_and_rejects_bad_input() {
        let args = vec![
            "--registries-dir=regs".to_string(),
            "--snapshot-out".to_string(),
            "/tmp/snap.rkyv".to_string(),
            "--audit-db=/tmp/audit.duckdb".to_string(),
            "--llm-base-url=http://127.0.0.1:8000/v1".to_string(),
            "--llm-model".to_string(),
            "local-model".to_string(),
            "--llm-api-key=secret".to_string(),
            "--onnx-model=/m.ort".to_string(),
            "--onnx-tokenizer".to_string(),
            "/t.json".to_string(),
            "--onnx-dylib=/libonnx.so".to_string(),
            "--reload-url=http://127.0.0.1:3000/v1/admin/reload".to_string(),
            "--interval-secs".to_string(),
            "30".to_string(),
            "--max-articles-per-feed=5".to_string(),
            "--edition-id-prefix".to_string(),
            "noon".to_string(),
            "--once".to_string(),
        ];
        let parsed = RunnerConfig::from_cli_args(&args).expect("parse flags");
        assert_eq!(parsed.registries_dir, PathBuf::from("regs"));
        assert_eq!(parsed.snapshot_out, PathBuf::from("/tmp/snap.rkyv"));
        assert_eq!(parsed.audit_db, PathBuf::from("/tmp/audit.duckdb"));
        assert_eq!(parsed.llm_base_url, "http://127.0.0.1:8000/v1");
        assert_eq!(parsed.llm_model, "local-model");
        assert_eq!(parsed.llm_api_key, "secret");
        assert_eq!(parsed.onnx_model, Some(PathBuf::from("/m.ort")));
        assert_eq!(parsed.onnx_tokenizer, Some(PathBuf::from("/t.json")));
        assert_eq!(parsed.onnx_dylib, Some(PathBuf::from("/libonnx.so")));
        assert_eq!(
            parsed.reload_url.as_deref(),
            Some("http://127.0.0.1:3000/v1/admin/reload")
        );
        assert_eq!(parsed.interval_secs, 0);
        assert_eq!(parsed.max_articles_per_feed, 5);
        assert_eq!(parsed.edition_id_prefix, "noon");

        let interval = RunnerConfig::from_cli_args(&[
            "--interval-secs=45".to_string(),
            "--edition-id=evening".to_string(),
        ])
        .expect("parse interval");
        assert_eq!(interval.interval_secs, 45);
        assert_eq!(interval.edition_id_prefix, "evening");

        let unknown = RunnerConfig::from_cli_args(&["--bogus".to_string()]);
        assert!(matches!(unknown, Err(RunnerError::Config(_))));

        let missing = RunnerConfig::from_cli_args(&["--llm-model".to_string()]);
        assert!(matches!(missing, Err(RunnerError::Config(_))));

        let missing_before_flag = RunnerConfig::from_cli_args(&[
            "--llm-model".to_string(),
            "--once".to_string(),
        ]);
        assert!(matches!(missing_before_flag, Err(RunnerError::Config(_))));

        let positional = RunnerConfig::from_cli_args(&["run".to_string()]);
        assert!(matches!(positional, Err(RunnerError::Config(_))));
    }

    #[test]
    fn config_validation_enforces_required_fields_and_onnx_pairing() {
        let valid = base_config();
        assert!(valid.validate().is_ok());

        let mut missing_url = base_config();
        missing_url.llm_base_url = "   ".to_string();
        assert!(matches!(missing_url.validate(), Err(RunnerError::Config(_))));

        let mut missing_model = base_config();
        missing_model.llm_model = String::new();
        assert!(matches!(
            missing_model.validate(),
            Err(RunnerError::Config(_))
        ));

        let mut zero_per_feed = base_config();
        zero_per_feed.max_articles_per_feed = 0;
        assert!(matches!(
            zero_per_feed.validate(),
            Err(RunnerError::Config(_))
        ));

        let mut model_only = base_config();
        model_only.onnx_model = Some(PathBuf::from("model.onnx"));
        assert!(matches!(model_only.validate(), Err(RunnerError::Config(_))));

        let mut tokenizer_only = base_config();
        tokenizer_only.onnx_tokenizer = Some(PathBuf::from("tokenizer.json"));
        assert!(matches!(
            tokenizer_only.validate(),
            Err(RunnerError::Config(_))
        ));

        let mut both = base_config();
        both.onnx_model = Some(PathBuf::from("model.onnx"));
        both.onnx_tokenizer = Some(PathBuf::from("tokenizer.json"));
        assert!(both.validate().is_ok());
    }

    #[test]
    fn registries_load_from_repository_directory() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../registries");
        let registries = RunnerRegistries::load_from_dir(&dir).expect("load registries");
        assert!(!registries.sources.sources().is_empty());
        assert!(!registries.geo.is_empty());
        assert!(!registries.masker.is_empty());
        assert!(!registries.neutralizer.is_empty());
    }

    #[tokio::test]
    async fn run_once_with_deps_end_to_end_offline() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr: SocketAddr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");
        let rss_body = rss_feed(&base_url);
        let html_body = article_html();
        let reload_hits = Arc::new(AtomicUsize::new(0));
        let reload_hits_bg = Arc::clone(&reload_hits);

        let server = spawn_server(listener, move |method, path| match (method, path) {
            ("GET", "/feed.xml") => (200, rss_body.clone()),
            ("GET", "/article-1") => (200, html_body.clone()),
            ("POST", "/v1/admin/reload") => {
                reload_hits_bg.fetch_add(1, Ordering::SeqCst);
                (200, "reloaded".to_string())
            }
            _ => (404, "not found".to_string()),
        });

        let dir = temp_dir("e2e");
        let mut config = base_config();
        config.snapshot_out = dir.join("edition.rkyv");
        config.audit_db = dir.join("audit.duckdb");
        config.reload_url = Some(format!("{base_url}/v1/admin/reload"));
        config.edition_id_prefix = "ed".to_string();

        let registries = custom_registries(&single_source_yaml(&format!("{base_url}/feed.xml")));
        let llm = ScriptedLlm::new();
        let embedder = HashProjectionEmbedder::new(256);
        let now_unix = 1_797_332_400_i64;

        let report = run_once_with_deps(&config, registries, &llm, embedder, now_unix)
            .await
            .expect("run once");

        assert_eq!(report.edition_id, format!("ed-{now_unix}"));
        assert_eq!(report.feeds_polled, 1);
        assert_eq!(report.feeds_succeeded, 1);
        assert_eq!(report.feeds_failed, 0);
        assert_eq!(report.articles_fetched, 1);
        assert_eq!(report.articles_ingested, 1);
        assert_eq!(report.clusters_published, 1);
        assert_eq!(report.clusters_held, 0);
        assert_eq!(report.snapshot_path, config.snapshot_out);
        assert!(report.snapshot_bytes > 0);
        assert!(report.reload_notified);
        assert_eq!(reload_hits.load(Ordering::SeqCst), 1);
        assert!(llm.calls.load(Ordering::SeqCst) > 0);
        assert_eq!(
            std::fs::metadata(&config.snapshot_out)
                .expect("snapshot metadata")
                .len() as usize,
            report.snapshot_bytes
        );

        let loaded = LoadedEdition::from_file(&config.snapshot_out).expect("load snapshot");
        assert_eq!(
            u64::from(loaded.archived().edition_id),
            u64::try_from(now_unix).expect("positive timestamp")
        );
        assert_eq!(loaded.archived().blocks.len(), 5);
        let world = loaded
            .archived()
            .blocks
            .iter()
            .find(|block| block.block_id.as_str() == "WORLD")
            .expect("WORLD block");
        assert_eq!(world.cards.len(), 1);

        let conn = duckdb::Connection::open(&config.audit_db).expect("open audit db");
        let rows: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM published_cards_audit",
                [],
                |row| row.get(0),
            )
            .expect("count audit rows");
        assert_eq!(rows, 1);
        drop(conn);

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn per_feed_failure_isolation_keeps_sibling_feed_success() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr: SocketAddr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");
        let empty_rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Empty</title><link>http://example.com</link><description>Empty feed</description></channel></rss>"#
            .to_string();

        let server = spawn_server(listener, move |method, path| match (method, path) {
            ("GET", "/bad.xml") => (404, "missing".to_string()),
            ("GET", "/good.xml") => (200, empty_rss.clone()),
            _ => (404, "not found".to_string()),
        });

        let sources_yaml = format!(
            "version: 1\nsources:\n  - id: bad_source\n    name: Bad Source\n    parent_group: official_rbi\n    outlet_type: official_primary\n    region_id: IN\n    lang: en\n    rss_url: {base_url}/bad.xml\n  - id: good_source\n    name: Good Source\n    parent_group: official_pib\n    outlet_type: official_primary\n    region_id: IN\n    lang: en\n    rss_url: {base_url}/good.xml\n"
        );

        let dir = temp_dir("isolation");
        let mut config = base_config();
        config.snapshot_out = dir.join("nested").join("edition.rkyv");
        config.audit_db = dir.join("nested").join("audit.duckdb");
        let registries = custom_registries(&sources_yaml);
        let llm = ScriptedLlm::new();
        let embedder = HashProjectionEmbedder::new(128);

        let report = run_once_with_deps(&config, registries, &llm, embedder, 1_797_332_400)
            .await
            .expect("run once");

        assert_eq!(report.feeds_polled, 2);
        assert_eq!(report.feeds_succeeded, 1);
        assert_eq!(report.feeds_failed, 1);
        assert_eq!(report.articles_fetched, 0);
        assert_eq!(report.articles_ingested, 0);
        assert_eq!(report.clusters_published, 0);
        assert_eq!(report.clusters_held, 0);
        assert!(!report.reload_notified);
        assert_eq!(llm.calls.load(Ordering::SeqCst), 0);
        assert!(config.snapshot_out.is_file());
        assert!(config.audit_db.is_file());
        assert!(LoadedEdition::from_file(&config.snapshot_out).is_ok());

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn reload_failure_returns_typed_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr: SocketAddr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");
        let empty_rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Empty</title><link>http://example.com</link><description>Empty feed</description></channel></rss>"#
            .to_string();
        let server = spawn_server(listener, move |method, path| match (method, path) {
            ("GET", "/feed.xml") => (200, empty_rss.clone()),
            ("POST", "/v1/admin/reload") => (500, "boom".to_string()),
            _ => (404, "not found".to_string()),
        });

        let dir = temp_dir("reload-failure");
        let mut config = base_config();
        config.snapshot_out = dir.join("edition.rkyv");
        config.audit_db = dir.join("audit.duckdb");
        config.reload_url = Some(format!("{base_url}/v1/admin/reload"));
        let registries = custom_registries(&single_source_yaml(&format!("{base_url}/feed.xml")));
        let llm = ScriptedLlm::new();
        let embedder = HashProjectionEmbedder::new(64);

        let result = run_once_with_deps(&config, registries, &llm, embedder, 1_797_332_400).await;
        assert!(matches!(result, Err(RunnerError::ReloadFailed(_))));
        assert!(config.snapshot_out.is_file());

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
