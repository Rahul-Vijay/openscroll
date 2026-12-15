//! Stage 01A: streaming HTML main-body and citation extraction using
//! `lol_html` plus a reusable `bumpalo::Bump` scratch arena.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use bumpalo::Bump;
use bumpalo::collections::{String as BumpString, Vec as BumpVec};
use lol_html::html_content::{Element, TextChunk};
use lol_html::{HtmlRewriter, Settings, doc_text, element, end_tag};

/// Internal block-separator marker inserted while streaming. Source-formatting
/// newlines remain ordinary whitespace and are collapsed to single spaces.
const BLOCK_BREAK: char = '\u{001E}';

/// Hard per-script cap for captured JSON-LD payloads.
const MAX_JSON_LD_BYTES: usize = 256 * 1024;

/// Maximum character length for conservative leading/trailing boilerplate
/// stripping. Genuine reporting paragraphs above this length are never dropped.
const MAX_CLEANUP_LINE_CHARS: usize = 140;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedPage {
    pub title: Option<String>,
    pub canonical_url: Option<String>,
    pub published_time: Option<String>,
    pub body_text: String,
    pub citations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HtmlExtractError {
    Rewriting(String),
}

impl fmt::Display for HtmlExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rewriting(msg) => write!(f, "HTML rewriting failed: {msg}"),
        }
    }
}

impl std::error::Error for HtmlExtractError {}

pub struct HtmlExtractor {
    arena: Bump,
}

impl Default for HtmlExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl HtmlExtractor {
    pub fn new() -> Self {
        Self { arena: Bump::new() }
    }

    /// Bytes currently allocated inside the reusable scratch arena.
    pub fn arena_allocated_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    pub fn extract(&mut self, html: &[u8]) -> Result<ExtractedPage, HtmlExtractError> {
        self.arena.reset();
        let bump: &Bump = &self.arena;
        let counters = Rc::new(Counters::new());
        let state = Rc::new(RefCell::new(ExtractorState::new(bump)));

        {
            let counters_el = Rc::clone(&counters);
            let state_el = Rc::clone(&state);
            let counters_text = Rc::clone(&counters);
            let state_text = Rc::clone(&state);

            let mut rewriter = HtmlRewriter::new(
                Settings {
                    element_content_handlers: vec![element!("*", move |el| {
                        let tag = el.tag_name();
                        process_element(el, &tag, &counters_el, &state_el)?;
                        Ok(())
                    })],
                    document_content_handlers: vec![doc_text!(move |chunk: &mut TextChunk| {
                        let text = chunk.as_str();
                        let mut s = state_text.borrow_mut();
                        if counters_text.json_ld_depth.get() > 0 {
                            s.append_json_ld(counters_text.json_ld_seq.get(), text);
                        } else if counters_text.title_depth.get() > 0 {
                            s.title.push_str(text);
                        } else if counters_text.skip_depth.get() == 0 {
                            if counters_text.article_depth.get() > 0 {
                                s.article_text.push_str(text);
                            } else {
                                s.fallback_text.push_str(text);
                            }
                        }
                        Ok(())
                    })],
                    ..Settings::new()
                },
                |_: &[u8]| {},
            );

            rewriter
                .write(html)
                .map_err(|e| HtmlExtractError::Rewriting(e.to_string()))?;
            rewriter
                .end()
                .map_err(|e| HtmlExtractError::Rewriting(e.to_string()))?;
        }

        let page = state.borrow_mut().finalize();
        Ok(page)
    }
}

struct Counters {
    skip_depth: Cell<u32>,
    article_depth: Cell<u32>,
    title_depth: Cell<u32>,
    json_ld_depth: Cell<usize>,
    json_ld_seq: Cell<usize>,
}

impl Counters {
    fn new() -> Self {
        Self {
            skip_depth: Cell::new(0),
            article_depth: Cell::new(0),
            title_depth: Cell::new(0),
            json_ld_depth: Cell::new(0),
            json_ld_seq: Cell::new(0),
        }
    }
}

struct ExtractorState<'bump> {
    bump: &'bump Bump,
    title: BumpString<'bump>,
    og_title: Option<&'bump str>,
    canonical_url: Option<&'bump str>,
    published_time: Option<&'bump str>,
    time_datetime: Option<&'bump str>,
    article_text: BumpString<'bump>,
    fallback_text: BumpString<'bump>,
    article_citations: BumpVec<'bump, &'bump str>,
    fallback_citations: BumpVec<'bump, &'bump str>,
    json_ld_blocks: BumpVec<'bump, BumpString<'bump>>,
    json_ld_buffer: BumpString<'bump>,
    json_ld_seq: usize,
}

impl<'bump> ExtractorState<'bump> {
    fn new(bump: &'bump Bump) -> Self {
        Self {
            bump,
            title: BumpString::new_in(bump),
            og_title: None,
            canonical_url: None,
            published_time: None,
            time_datetime: None,
            article_text: BumpString::new_in(bump),
            fallback_text: BumpString::new_in(bump),
            article_citations: BumpVec::new_in(bump),
            fallback_citations: BumpVec::new_in(bump),
            json_ld_blocks: BumpVec::new_in(bump),
            json_ld_buffer: BumpString::new_in(bump),
            json_ld_seq: 0,
        }
    }

    fn intern(&self, value: &str) -> &'bump str {
        let stored: &'bump mut str = self.bump.alloc_str(value);
        stored
    }

    fn append_json_ld(&mut self, seq: usize, text: &str) {
        if self.json_ld_seq != seq {
            self.flush_json_ld();
            self.json_ld_seq = seq;
        }
        let remaining = MAX_JSON_LD_BYTES.saturating_sub(self.json_ld_buffer.len());
        if remaining == 0 || text.is_empty() {
            return;
        }
        if text.len() <= remaining {
            self.json_ld_buffer.push_str(text);
        } else {
            let mut end = remaining;
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            self.json_ld_buffer.push_str(&text[..end]);
        }
    }

    fn flush_json_ld(&mut self) {
        if self.json_ld_buffer.is_empty() {
            return;
        }
        let mut completed = BumpString::new_in(self.bump);
        std::mem::swap(&mut self.json_ld_buffer, &mut completed);
        self.json_ld_blocks.push(completed);
    }

    fn finalize(&mut self) -> ExtractedPage {
        self.flush_json_ld();

        let JsonLdArticleData {
            article_body: json_body,
            headline: json_headline,
            canonical_url: json_canonical,
            date_published: json_date,
        } = parse_json_ld_blocks(&self.json_ld_blocks);

        let title = self
            .og_title
            .map(normalize_inline)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let t = normalize_inline(&self.title);
                (!t.is_empty()).then_some(t)
            })
            .or(json_headline);

        let article_body = clean_extracted_body(&normalize_flow(&self.article_text));
        let fallback_body = clean_extracted_body(&normalize_flow(&self.fallback_text));
        let json_body = json_body.unwrap_or_default();

        let article_len = article_body.chars().count();
        let json_len = json_body.chars().count();

        let (body_text, use_article_citations) = if article_len >= 200 {
            (article_body, true)
        } else if json_len > 0 && json_len > article_len {
            (json_body, article_len > 0)
        } else if !article_body.is_empty() {
            (article_body, true)
        } else {
            (fallback_body, false)
        };

        let citation_source = if use_article_citations {
            &self.article_citations
        } else {
            &self.fallback_citations
        };
        let citations = citation_source
            .iter()
            .map(|url| (*url).to_string())
            .collect();

        ExtractedPage {
            title,
            canonical_url: self
                .canonical_url
                .map(str::to_string)
                .or(json_canonical),
            published_time: self
                .published_time
                .map(str::to_string)
                .or_else(|| self.time_datetime.map(str::to_string))
                .or(json_date),
            body_text,
            citations,
        }
    }
}

fn process_element<'bump>(
    el: &mut Element<'_, '_>,
    tag: &str,
    counters: &Rc<Counters>,
    state: &Rc<RefCell<ExtractorState<'bump>>>,
) -> lol_html::HandlerResult {
    if tag == "title" {
        let c = Rc::clone(counters);
        if el
            .on_end_tag(end_tag!(move |_| {
                c.title_depth.set(c.title_depth.get().saturating_sub(1));
                Ok(())
            }))
            .is_ok()
        {
            counters.title_depth.set(counters.title_depth.get() + 1);
        }
    }

    if tag == "script" && is_json_ld_script(el) {
        let c = Rc::clone(counters);
        if el
            .on_end_tag(end_tag!(move |_| {
                c.json_ld_depth
                    .set(c.json_ld_depth.get().saturating_sub(1));
                Ok(())
            }))
            .is_ok()
        {
            counters
                .json_ld_depth
                .set(counters.json_ld_depth.get().saturating_add(1));
            counters
                .json_ld_seq
                .set(counters.json_ld_seq.get().saturating_add(1));
        }
    }

    if tag == "meta" {
        let key = el
            .get_attribute("property")
            .or_else(|| el.get_attribute("name"))
            .unwrap_or_default();
        let key = key.trim();
        if key.eq_ignore_ascii_case("og:title") {
            if let Some(content) = el.get_attribute("content") {
                let decoded = decode_entities(&content);
                let value = decoded.trim();
                if !value.is_empty() {
                    let mut s = state.borrow_mut();
                    if s.og_title.is_none() {
                        let stored = s.intern(value);
                        s.og_title = Some(stored);
                    }
                }
            }
        } else if key.eq_ignore_ascii_case("article:published_time")
            && let Some(content) = el.get_attribute("content")
        {
            let decoded = decode_entities(&content);
            let value = decoded.trim();
            if !value.is_empty() {
                let mut s = state.borrow_mut();
                if s.published_time.is_none() {
                    let stored = s.intern(value);
                    s.published_time = Some(stored);
                }
            }
        }
    } else if tag == "link" {
        let is_canonical = el
            .get_attribute("rel")
            .map(|rel| {
                rel.split_whitespace()
                    .any(|token| token.eq_ignore_ascii_case("canonical"))
            })
            .unwrap_or(false);
        if is_canonical && let Some(href) = el.get_attribute("href") {
            let decoded = decode_entities(&href);
            let value = decoded.trim();
            if !value.is_empty() {
                let mut s = state.borrow_mut();
                if s.canonical_url.is_none() {
                    let stored = s.intern(value);
                    s.canonical_url = Some(stored);
                }
            }
        }
    } else if tag == "time"
        && let Some(datetime) = el.get_attribute("datetime")
    {
        let decoded = decode_entities(&datetime);
        let value = decoded.trim();
        if !value.is_empty() {
            let mut s = state.borrow_mut();
            if s.time_datetime.is_none() {
                let stored = s.intern(value);
                s.time_datetime = Some(stored);
            }
        }
    }

    let explicit_skip = matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "nav"
            | "header"
            | "footer"
            | "aside"
            | "form"
            | "svg"
            | "iframe"
            | "template"
    );
    let heuristic_skip = !explicit_skip
        && !matches!(
            tag,
            "html"
                | "body"
                | "head"
                | "title"
                | "article"
                | "main"
                | "meta"
                | "link"
                | "br"
                | "img"
                | "input"
                | "hr"
                | "source"
                | "area"
                | "base"
                | "col"
                | "embed"
                | "param"
                | "track"
                | "wbr"
        )
        && is_boilerplate_container(el);

    if explicit_skip || heuristic_skip {
        let c = Rc::clone(counters);
        if el
            .on_end_tag(end_tag!(move |_| {
                c.skip_depth.set(c.skip_depth.get().saturating_sub(1));
                Ok(())
            }))
            .is_ok()
        {
            counters.skip_depth.set(counters.skip_depth.get() + 1);
        }
    }

    if matches!(tag, "article" | "main") {
        let c = Rc::clone(counters);
        if el
            .on_end_tag(end_tag!(move |_| {
                c.article_depth.set(c.article_depth.get().saturating_sub(1));
                Ok(())
            }))
            .is_ok()
        {
            counters.article_depth.set(counters.article_depth.get() + 1);
        }
    }

    if is_block_tag(tag) && counters.skip_depth.get() == 0 && counters.title_depth.get() == 0 {
        let mut s = state.borrow_mut();
        if counters.article_depth.get() > 0 {
            s.article_text.push(BLOCK_BREAK);
        } else {
            s.fallback_text.push(BLOCK_BREAK);
        }
    }

    if tag == "a"
        && counters.skip_depth.get() == 0
        && counters.title_depth.get() == 0
        && !(explicit_skip || heuristic_skip)
        && let Some(href) = el.get_attribute("href")
    {
        let decoded = decode_entities(&href);
        let href = decoded.trim();
        if is_http_url(href) {
            let mut s = state.borrow_mut();
            if counters.article_depth.get() > 0 {
                record_citation(s.bump, &mut s.article_citations, href);
            } else {
                record_citation(s.bump, &mut s.fallback_citations, href);
            }
        }
    }

    Ok(())
}

fn is_json_ld_script(el: &Element<'_, '_>) -> bool {
    let Some(raw_type) = el.get_attribute("type") else {
        return false;
    };
    let mime = raw_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim();
    mime.eq_ignore_ascii_case("application/ld+json")
}

#[derive(Default)]
struct JsonLdArticleData {
    article_body: Option<String>,
    headline: Option<String>,
    canonical_url: Option<String>,
    date_published: Option<String>,
}

fn parse_json_ld_blocks(blocks: &[BumpString<'_>]) -> JsonLdArticleData {
    let mut data = JsonLdArticleData::default();
    for block in blocks {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(block.as_str()) else {
            continue;
        };
        collect_json_ld_articles(&value, &mut data);
    }
    data
}

fn collect_json_ld_articles(value: &serde_json::Value, data: &mut JsonLdArticleData) {
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                collect_json_ld_articles(item, data);
            }
        }
        serde_json::Value::Object(map) => {
            if is_json_ld_article_node(map) {
                apply_json_ld_article(map, data);
            }
            for child in map.values() {
                if matches!(
                    child,
                    serde_json::Value::Array(_) | serde_json::Value::Object(_)
                ) {
                    collect_json_ld_articles(child, data);
                }
            }
        }
        _ => {}
    }
}

fn is_json_ld_article_node(map: &serde_json::Map<String, serde_json::Value>) -> bool {
    map.get("@type").is_some_and(json_ld_type_matches)
}

fn json_ld_type_matches(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(ty) => is_json_ld_article_type(ty),
        serde_json::Value::Array(types) => types
            .iter()
            .filter_map(serde_json::Value::as_str)
            .any(is_json_ld_article_type),
        _ => false,
    }
}

fn is_json_ld_article_type(raw: &str) -> bool {
    const ARTICLE_TYPES: &[&str] = &[
        "NewsArticle",
        "ReportageNewsArticle",
        "AnalysisNewsArticle",
        "OpinionNewsArticle",
        "Article",
    ];
    let ty = strip_schema_type_prefix(raw.trim());
    ARTICLE_TYPES
        .iter()
        .any(|candidate| ty.eq_ignore_ascii_case(candidate))
}

fn strip_schema_type_prefix(ty: &str) -> &str {
    for prefix in ["https://schema.org/", "http://schema.org/", "schema:"] {
        if ty
            .get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
        {
            return &ty[prefix.len()..];
        }
    }
    ty
}

fn apply_json_ld_article(
    map: &serde_json::Map<String, serde_json::Value>,
    data: &mut JsonLdArticleData,
) {
    if let Some(body) = map
        .get("articleBody")
        .and_then(serde_json::Value::as_str)
    {
        let cleaned = clean_extracted_body(&clean_json_ld_body(body));
        if !cleaned.is_empty()
            && data
                .article_body
                .as_ref()
                .is_none_or(|current| cleaned.chars().count() > current.chars().count())
        {
            data.article_body = Some(cleaned);
        }
    }
    if data.headline.is_none() {
        data.headline = map
            .get("headline")
            .and_then(serde_json::Value::as_str)
            .or_else(|| map.get("title").and_then(serde_json::Value::as_str))
            .map(clean_json_ld_inline)
            .filter(|value| !value.is_empty());
    }
    if data.date_published.is_none() {
        data.date_published = map
            .get("datePublished")
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                map.get("published_time")
                    .and_then(serde_json::Value::as_str)
            })
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
    }
    if data.canonical_url.is_none()
        && let Some(raw_url) = map
            .get("mainEntityOfPage")
            .and_then(json_ld_main_entity_url)
    {
        let decoded = decode_entities(raw_url);
        let value = decoded.trim();
        if !value.is_empty() {
            data.canonical_url = Some(value.to_string());
        }
    }
}

fn json_ld_main_entity_url(value: &serde_json::Value) -> Option<&str> {
    match value {
        serde_json::Value::String(url) => {
            let trimmed = url.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        serde_json::Value::Object(map) => map
            .get("@id")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty()),
        _ => None,
    }
}

fn clean_json_ld_inline(raw: &str) -> String {
    let decoded = decode_entities(raw);
    let stripped = strip_html_tags(&decoded, false);
    collapse_inline(&stripped)
}

fn clean_json_ld_body(raw: &str) -> String {
    let decoded = decode_entities(raw);
    let stripped = strip_html_tags(&decoded, true);
    normalize_json_ld_flow(&stripped)
}

fn strip_html_tags(input: &str, block_breaks: bool) -> Cow<'_, str> {
    if !input.contains('<') {
        return Cow::Borrowed(input);
    }
    let bytes = input.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some((next, is_block)) = parse_html_tag(input, i)
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            buf.push_str(&input[last..i]);
            if block_breaks && is_block {
                buf.push(BLOCK_BREAK);
            } else {
                buf.push(' ');
            }
            last = next;
            i = next;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&input[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(input),
    }
}

fn parse_html_tag(input: &str, start: usize) -> Option<(usize, bool)> {
    let bytes = input.as_bytes();
    let mut i = start + 1;
    if i < bytes.len() && bytes[i] == b'/' {
        i += 1;
    }
    if i >= bytes.len() || !bytes[i].is_ascii_alphabetic() {
        return None;
    }
    let name_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-' || bytes[i] == b':')
    {
        i += 1;
    }
    let is_block = is_json_ld_block_tag(&input[name_start..i]);
    let mut j = i;
    while j < bytes.len() {
        match bytes[j] {
            b'>' => return Some((j + 1, is_block)),
            b'<' => return None,
            _ => j += 1,
        }
    }
    None
}

fn is_json_ld_block_tag(tag: &str) -> bool {
    const BLOCK_TAGS: &[&str] = &[
        "p",
        "br",
        "div",
        "li",
        "ul",
        "ol",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "section",
        "article",
        "figcaption",
        "figure",
        "table",
        "tr",
        "pre",
    ];
    BLOCK_TAGS
        .iter()
        .any(|candidate| tag.eq_ignore_ascii_case(candidate))
}

fn normalize_json_ld_flow(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut current = String::new();
    let mut pending_space = false;
    let mut newline_run = 0usize;

    for ch in input.chars() {
        if ch == BLOCK_BREAK {
            flush_paragraph(&mut current, &mut out);
            pending_space = false;
            newline_run = 0;
        } else if ch == '\n' || ch == '\r' {
            newline_run += 1;
            if newline_run >= 2 {
                flush_paragraph(&mut current, &mut out);
                pending_space = false;
            } else if !current.is_empty() {
                pending_space = true;
            }
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                pending_space = true;
            }
        } else {
            newline_run = 0;
            if pending_space && !current.is_empty() {
                current.push(' ');
            }
            pending_space = false;
            current.push(ch);
        }
    }
    flush_paragraph(&mut current, &mut out);
    out
}

fn clean_extracted_body(raw: &str) -> String {
    let paragraphs: Vec<&str> = raw
        .split('\n')
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if paragraphs.is_empty() {
        return String::new();
    }

    let mut start = 0usize;
    while start < paragraphs.len() && is_leading_boilerplate_line(paragraphs[start]) {
        start += 1;
    }
    let mut end = paragraphs.len();
    while end > start && is_trailing_boilerplate_line(paragraphs[end - 1]) {
        end -= 1;
    }
    if start >= end {
        return String::new();
    }

    let mut out = String::with_capacity(raw.len());
    for (index, line) in paragraphs[start..end].iter().enumerate() {
        if index > 0 {
            out.push_str("\n\n");
        }
        out.push_str(line);
    }
    out
}

fn is_leading_boilerplate_line(line: &str) -> bool {
    if line.chars().count() > MAX_CLEANUP_LINE_CHARS {
        return false;
    }
    is_breadcrumb_line(line) || is_all_caps_banner(line) || is_leading_metadata_line(line)
}

fn is_breadcrumb_line(line: &str) -> bool {
    if line.chars().count() > MAX_CLEANUP_LINE_CHARS || line.contains("://") {
        return false;
    }
    let ends_sentence = line.ends_with('.') || line.ends_with('!') || line.ends_with('?');
    for separator in ['»', '›'] {
        if line.contains(separator) {
            let segments = line
                .split(separator)
                .map(str::trim)
                .filter(|segment| !segment.is_empty())
                .count();
            if segments >= 2 && !ends_sentence {
                return true;
            }
        }
    }
    for separator in ['/', '|', '>'] {
        if !line.contains(separator) {
            continue;
        }
        let segments: Vec<&str> = line
            .split(separator)
            .map(str::trim)
            .filter(|segment| !segment.is_empty())
            .collect();
        if segments.len() < 2 {
            continue;
        }
        let first = segments[0];
        let known_start = ["home", "news", "homepage", "you are here"]
            .iter()
            .any(|candidate| first.eq_ignore_ascii_case(candidate));
        if known_start {
            return true;
        }
        if segments.len() >= 3 && !ends_sentence {
            return true;
        }
    }
    false
}

fn is_all_caps_banner(line: &str) -> bool {
    if line.chars().count() > MAX_CLEANUP_LINE_CHARS {
        return false;
    }
    if line.ends_with('.') || line.ends_with('!') || line.ends_with('?') {
        return false;
    }
    let mut has_uppercase = false;
    for ch in line.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            has_uppercase = true;
        }
    }
    has_uppercase
}

fn is_leading_metadata_line(line: &str) -> bool {
    if line.chars().count() > MAX_CLEANUP_LINE_CHARS {
        return false;
    }
    if starts_with_keyword_ignore_ascii_case(line, "updated:")
        || starts_with_keyword_ignore_ascii_case(line, "published:")
        || starts_with_keyword_ignore_ascii_case(line, "written by")
        || starts_with_keyword_ignore_ascii_case(line, "follow us on")
        || starts_with_keyword_ignore_ascii_case(line, "read more:")
        || starts_with_keyword_ignore_ascii_case(line, "also read:")
    {
        return true;
    }
    if starts_with_ignore_ascii_case(line, "by ") {
        let rest = line[3..].trim_start();
        if rest.is_empty()
            || line.ends_with('.')
            || line.ends_with('!')
            || line.ends_with('?')
        {
            return false;
        }
        if rest.chars().next().is_some_and(char::is_alphabetic) {
            return true;
        }
    }
    false
}

fn is_trailing_boilerplate_line(line: &str) -> bool {
    if line.chars().count() > MAX_CLEANUP_LINE_CHARS {
        return false;
    }
    if line.contains('©')
        || starts_with_keyword_ignore_ascii_case(line, "copyright")
        || contains_ignore_ascii_case(line, "all rights reserved")
    {
        return true;
    }
    const TRAILING_PREFIXES: &[&str] = &[
        "subscribe",
        "sign up",
        "signup",
        "newsletter",
        "get our newsletter",
        "join our newsletter",
        "get the latest",
        "stay updated",
        "never miss",
        "follow us on",
        "follow us",
        "connect with us",
        "share this",
        "share on",
        "share via",
        "share article",
        "share:",
        "copy link",
        "download the app",
        "download our app",
        "install the app",
        "read more:",
        "also read:",
        "click here",
        "for more updates",
        "for more news",
    ];
    TRAILING_PREFIXES
        .iter()
        .any(|prefix| starts_with_keyword_ignore_ascii_case(line, prefix))
}

fn starts_with_ignore_ascii_case(haystack: &str, prefix: &str) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn starts_with_keyword_ignore_ascii_case(line: &str, keyword: &str) -> bool {
    if !starts_with_ignore_ascii_case(line, keyword) {
        return false;
    }
    if keyword.ends_with(':') || keyword.ends_with(' ') {
        return true;
    }
    line.get(keyword.len()..)
        .and_then(|rest| rest.chars().next())
        .is_none_or(|ch| !ch.is_alphanumeric())
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let hay = haystack.as_bytes();
    let needle = needle.as_bytes();
    if needle.len() > hay.len() {
        return false;
    }
    hay.windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn is_block_tag(tag: &str) -> bool {
    matches!(
        tag,
        "p" | "h1" | "h2" | "h3" | "li" | "blockquote" | "br" | "pre" | "figcaption"
    )
}

fn is_http_url(href: &str) -> bool {
    let rest = if href.len() >= 8 && href.as_bytes()[..8].eq_ignore_ascii_case(b"https://") {
        &href[8..]
    } else if href.len() >= 7 && href.as_bytes()[..7].eq_ignore_ascii_case(b"http://") {
        &href[7..]
    } else {
        return false;
    };
    !rest.is_empty() && !rest.chars().any(char::is_whitespace)
}

fn record_citation<'bump>(bump: &'bump Bump, target: &mut BumpVec<'bump, &'bump str>, href: &str) {
    if target.contains(&href) {
        return;
    }
    let stored: &'bump mut str = bump.alloc_str(href);
    target.push(stored);
}

fn is_boilerplate_container(el: &Element<'_, '_>) -> bool {
    for attr in ["class", "id"] {
        let Some(value) = el.get_attribute(attr) else {
            continue;
        };
        for token in value.split(|c: char| !c.is_ascii_alphanumeric()) {
            if !token.is_empty() && is_boilerplate_token(token) {
                return true;
            }
        }
    }
    false
}

fn is_boilerplate_token(token: &str) -> bool {
    const EXACT: &[&str] = &[
        "ad",
        "ads",
        "adslot",
        "adunit",
        "adsbygoogle",
        "dfp",
        "gpt",
        "promo",
        "promoted",
        "promotion",
        "sponsor",
        "sponsored",
        "sponsorship",
        "related",
        "recommended",
        "recommendation",
        "recommendations",
        "newsletter",
        "subscribe",
        "subscription",
        "social",
        "share",
        "sharing",
        "sidebar",
        "breadcrumb",
        "breadcrumbs",
        "cookie",
        "cookies",
        "consent",
        "outbrain",
        "taboola",
        "popular",
        "trending",
        "comments",
        "disqus",
        "toolbar",
        "popup",
        "modal",
        "paywall",
        "regwall",
    ];
    if EXACT
        .iter()
        .any(|candidate| token.eq_ignore_ascii_case(candidate))
    {
        return true;
    }
    let bytes = token.as_bytes();
    bytes.len() >= 6 && bytes[..6].eq_ignore_ascii_case(b"advert")
}

fn normalize_inline(raw: &str) -> String {
    let decoded = decode_entities(raw);
    collapse_inline(&decoded)
}

fn collapse_inline(decoded: &str) -> String {
    let mut out = String::with_capacity(decoded.len());
    let mut pending_space = false;
    for ch in decoded.chars() {
        if ch == BLOCK_BREAK || ch.is_whitespace() {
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

fn normalize_flow(raw: &str) -> String {
    let decoded = decode_entities(raw);
    let mut out = String::with_capacity(decoded.len());
    let mut current = String::new();
    let mut pending_space = false;

    for ch in decoded.chars() {
        if ch == BLOCK_BREAK {
            flush_paragraph(&mut current, &mut out);
            pending_space = false;
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space && !current.is_empty() {
                current.push(' ');
            }
            pending_space = false;
            current.push(ch);
        }
    }
    flush_paragraph(&mut current, &mut out);
    out
}

fn flush_paragraph(current: &mut String, out: &mut String) {
    if current.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(current);
    current.clear();
}

fn decode_entities(input: &str) -> Cow<'_, str> {
    if !input.contains('&') {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some((decoded, consumed)) = parse_entity(&input[i..])
        {
            out.push(decoded);
            i += consumed;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    Cow::Owned(out)
}

fn parse_entity(slice: &str) -> Option<(char, usize)> {
    let end = slice.get(1..)?.find(';')?;
    if end == 0 || end > 10 {
        return None;
    }
    let entity = &slice[1..1 + end];
    let consumed = end + 2;
    let named = match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{00A0}'),
        "ndash" => Some('\u{2013}'),
        "mdash" => Some('\u{2014}'),
        "lsquo" => Some('\u{2018}'),
        "rsquo" => Some('\u{2019}'),
        "ldquo" => Some('\u{201C}'),
        "rdquo" => Some('\u{201D}'),
        "hellip" => Some('\u{2026}'),
        "copy" => Some('\u{00A9}'),
        "reg" => Some('\u{00AE}'),
        "trade" => Some('\u{2122}'),
        _ => None,
    };
    if let Some(ch) = named {
        return Some((ch, consumed));
    }
    if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        if let Ok(code) = u32::from_str_radix(hex, 16)
            && let Some(ch) = char::from_u32(code)
        {
            return Some((ch, consumed));
        }
        return None;
    }
    if let Some(dec) = entity.strip_prefix('#')
        && let Ok(code) = dec.parse::<u32>()
        && let Some(ch) = char::from_u32(code)
    {
        return Some((ch, consumed));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const MESSY_INDIA_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>  Fallback &amp; Site Title  </title>
  <meta property="og:title" content="आरबीआई ने रेपो दर 25   आधार अंक घटाई"/>
  <meta property="article:published_time" content="2026-12-15T08:30:00+05:30"/>
  <link rel="stylesheet" href="/static/app.css"/>
  <link rel="canonical" href="https://news.example.in/story/rbi-rate-cut"/>
  <script>window.__DATA__ = {adBlocker: false};</script>
  <style>.ad-slot { display: block; }</style>
</head>
<body>
  <header class="site-header"><div class="logo">News Example</div></header>
  <nav class="main-nav"><a href="/india">India</a><a href="/world">World</a></nav>
  <div class="ad-slot top-leaderboard">Advertisement 728x90</div>
  <article class="story-body">
    <h1>आरबीआई ने रेपो दर 25 आधार अंक घटाई</h1>
    <p>   मुंबई: भारतीय रिज़र्व   बैंक (RBI) ने सोमवार को रेपो दर 25 आधार अंक घटाकर 6.00% कर दी, जिससे होम लोन की EMI में राहत मिलेगी।   </p>
    <p>தமிழ்நாட்டில் வங்கிகள் வட்டி விகிதத்தை குறைத்ததால் மாத தவணை ₹2,450 வரை குறையும் என்று அதிகாரிகள் தெரிவித்தனர்.</p>
    <blockquote>“Retail inflation remained within the 4% target band,” the Governor said.</blockquote>
    <ul>
      <li>Repo rate: 6.00%</li>
      <li>Standing Deposit Facility: 5.50%</li>
    </ul>
    <div class="related-articles">
      <a href="https://news.example.in/story/other">Related story that must be skipped</a>
    </div>
    <p>Read the official <a href="https://rbi.org.in/pressrelease">RBI press release</a> and the
      <a href="https://rbi.org.in/pressrelease">same official press release</a>.
      <a href="#top">Back to top</a>
      <a href="javascript:void(0)">Share</a>
      <a href="mailto:desk@news.example.in">Email desk</a>
      <a href="/story/relative">Relative link</a>
      <a href="http://example.org/data?x=1&amp;y=2">Data annex</a>
    </p>
    <form class="subscribe"><input type="email"/><button>Subscribe</button></form>
    <svg><text>SVG SHOULD NOT APPEAR</text></svg>
    <noscript>NOSCRIPT SHOULD NOT APPEAR</noscript>
    <iframe src="https://ads.example/frame">IFRAME SHOULD NOT APPEAR</iframe>
  </article>
  <aside class="sidebar"><h3>Most read</h3><p>Sidebar promo text</p></aside>
  <footer class="site-footer"><p>Copyright News Example</p></footer>
  <script>console.log("SHOULD NOT APPEAR");</script>
</body>
</html>"##;

    #[test]
    fn extracts_article_body_metadata_and_citations_from_messy_html() {
        let mut extractor = HtmlExtractor::new();
        let page = extractor
            .extract(MESSY_INDIA_HTML.as_bytes())
            .expect("extract succeeds");

        assert_eq!(
            page.title.as_deref(),
            Some("आरबीआई ने रेपो दर 25 आधार अंक घटाई")
        );
        assert_eq!(
            page.canonical_url.as_deref(),
            Some("https://news.example.in/story/rbi-rate-cut")
        );
        assert_eq!(
            page.published_time.as_deref(),
            Some("2026-12-15T08:30:00+05:30")
        );

        let body = &page.body_text;
        assert!(body.contains("भारतीय रिज़र्व बैंक (RBI) ने सोमवार को रेपो दर 25 आधार अंक"));
        assert!(body.contains("தமிழ்நாட்டில் வங்கிகள் வட்டி விகிதத்தை"));
        assert!(body.contains("₹2,450"));
        assert!(body.contains("Retail inflation remained within the 4% target band"));
        assert!(body.contains("Repo rate: 6.00%"));
        assert!(body.contains("Read the official RBI press release"));
        assert!(!body.contains("Advertisement"));
        assert!(!body.contains("Related story"));
        assert!(!body.contains("SHOULD NOT APPEAR"));
        assert!(!body.contains("Sidebar promo text"));
        assert!(!body.contains("Copyright News Example"));
        assert!(!body.contains("India World"));
        assert!(!body.contains("window.__DATA__"));
        assert!(!body.contains("  "), "runs of spaces should be collapsed");
        assert!(
            body.contains("\n\n"),
            "block elements become paragraph breaks"
        );

        assert_eq!(
            page.citations,
            vec![
                "https://rbi.org.in/pressrelease".to_string(),
                "http://example.org/data?x=1&y=2".to_string(),
            ]
        );
    }

    #[test]
    fn falls_back_to_body_blocks_when_no_article_or_main_exists() {
        let html = r#"<html>
        <head><title>  Chennai   water   update  </title></head>
        <body>
          <nav>Home | Tamil Nadu | Chennai</nav>
          <div class="promo-banner">Subscribe now at a discount</div>
          <h1>Chennai reservoir levels rise</h1>
          <p class="lead">Water levels at Chembarambakkam and Puzhal reservoirs rose after overnight rains.</p>
          <div id="sidebar-related"><p>Related: old story</p></div>
          <h2>Supply schedule</h2>
          <p>Metrowater will supply 830 MLD across zones, officials said. Source: <a href="https://chennaimetrowater.gov.in/report">CMWSSB report</a>.</p>
          <blockquote>Residents should store drinking water cleanly.</blockquote>
          <ul><li>Zone 1: 6 AM to 9 AM</li></ul>
          <footer>Contact us</footer>
        </body>
        </html>"#;
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(html.as_bytes()).unwrap();

        assert_eq!(page.title.as_deref(), Some("Chennai water update"));
        assert!(page.canonical_url.is_none());
        assert!(page.published_time.is_none());
        let body = &page.body_text;
        assert!(body.contains("Chennai reservoir levels rise"));
        assert!(body.contains("Chembarambakkam and Puzhal reservoirs"));
        assert!(body.contains("Metrowater will supply 830 MLD"));
        assert!(body.contains("Residents should store drinking water cleanly."));
        assert!(body.contains("Zone 1: 6 AM to 9 AM"));
        assert!(!body.contains("Home | Tamil Nadu"));
        assert!(!body.contains("Subscribe now"));
        assert!(!body.contains("Related: old story"));
        assert!(!body.contains("Contact us"));
        assert_eq!(
            page.citations,
            vec!["https://chennaimetrowater.gov.in/report".to_string()]
        );
    }

    #[test]
    fn prefers_main_over_loose_body_content() {
        let html = r#"<body>
          <div class="cookie-banner">Accept cookies</div>
          <p>Loose teaser outside main.</p>
          <main>
            <h2>Main story headline</h2>
            <p>Main story paragraph with details.</p>
          </main>
          <p>Footer-ish promo.</p>
        </body>"#;
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(html.as_bytes()).unwrap();
        assert_eq!(page.title, None);
        assert!(page.body_text.contains("Main story headline"));
        assert!(
            page.body_text
                .contains("Main story paragraph with details.")
        );
        assert!(!page.body_text.contains("Loose teaser"));
        assert!(!page.body_text.contains("Footer-ish promo"));
        assert!(!page.body_text.contains("Accept cookies"));
    }

    #[test]
    fn handles_empty_and_malformed_documents_safely() {
        let mut extractor = HtmlExtractor::new();
        let empty = extractor.extract(b"").unwrap();
        assert_eq!(empty.title, None);
        assert_eq!(empty.body_text, "");
        assert!(empty.citations.is_empty());

        let malformed = b"<html><body><article><p>First paragraph <b>unclosed<p>Second paragraph</article></body></html>";
        let page = extractor.extract(malformed).unwrap();
        assert!(page.body_text.contains("First paragraph"));
        assert!(page.body_text.contains("Second paragraph"));
    }

    #[test]
    fn reuses_bump_arena_across_fifty_sequential_documents() {
        let mut extractor = HtmlExtractor::new();
        let mut first_arena_bytes = 0usize;
        let mut last_arena_bytes = 0usize;

        for i in 0..50 {
            let canonical = format!("https://daily.example.in/story/{i}");
            let html = format!(
                r#"<html><head><title>Story {i}</title><link rel="canonical" href="{canonical}"/></head>
                <body><nav>Nav {i}</nav><article><h1>Headline number {i}</h1>
                <p>Paragraph {i} with Devanagari कहानी and Tamil செய்தி and rupees ₹{i}00 and enough repeated text to exercise the streaming scratch buffers in the extractor arena.</p>
                <p>Citation source <a href="https://source.example.org/report/{i}">report {i}</a> plus details.</p>
                <div class="ad-slot">ad {i}</div></article></body></html>"#
            );
            let page = extractor.extract(html.as_bytes()).unwrap();
            assert_eq!(page.title.as_deref(), Some(format!("Story {i}").as_str()));
            assert_eq!(page.canonical_url.as_deref(), Some(canonical.as_str()));
            assert!(page.body_text.contains(&format!("Headline number {i}")));
            assert!(page.body_text.contains(&format!("₹{i}00")));
            assert!(!page.body_text.contains(&format!("ad {i}")));
            assert!(!page.body_text.contains(&format!("Nav {i}")));
            assert_eq!(
                page.citations,
                vec![format!("https://source.example.org/report/{i}")]
            );
            if i == 0 {
                first_arena_bytes = extractor.arena_allocated_bytes();
            }
            last_arena_bytes = extractor.arena_allocated_bytes();
            assert!(extractor.arena_allocated_bytes() < 256 * 1024);
        }

        assert!(
            last_arena_bytes <= first_arena_bytes.max(16 * 1024),
            "arena should be reset and reused rather than growing: first={first_arena_bytes}, last={last_arena_bytes}"
        );
    }

    #[test]
    fn extracts_react_shell_article_body_and_metadata_from_valid_json_ld_graph() {
        let html = r#"<!doctype html>
        <html><head>
          <meta charset="utf-8">
          <script id="__NEXT_DATA__" type="application/json">{"props":{"pageProps":{}}}</script>
          <script type="application/ld+json">
            {"@context":"https://schema.org","@type":"NewsArticle","headline":"Broken","articleBody":"truncated
          </script>
          <script type="APPLICATION/LD+JSON; charset=utf-8">
            {
              "@context": "https://schema.org",
              "@graph": [
                {"@type": "Organization", "name": "Daily Example"},
                {
                  "@type": ["schema:NewsArticle"],
                  "headline": "Chennai &amp; Mumbai Metro <b>Expansion</b> Approved",
                  "datePublished": "2026-12-15T08:30:00+05:30",
                  "mainEntityOfPage": {"@id": "https://daily.example.in/story/metro"},
                  "articleBody": "<p>The Union Cabinet on Monday approved the second phase of the metro expansion covering two new corridors.</p><p>Officials said construction will begin next quarter &amp; tenders will be issued soon.</p>"
                }
              ]
            }
          </script>
        </head><body><div id="__next"><div id="root"></div></div></body></html>"#;
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(html.as_bytes()).unwrap();

        assert_eq!(
            page.title.as_deref(),
            Some("Chennai & Mumbai Metro Expansion Approved")
        );
        assert_eq!(
            page.canonical_url.as_deref(),
            Some("https://daily.example.in/story/metro")
        );
        assert_eq!(
            page.published_time.as_deref(),
            Some("2026-12-15T08:30:00+05:30")
        );
        assert_eq!(
            page.body_text,
            "The Union Cabinet on Monday approved the second phase of the metro expansion covering two new corridors.\n\nOfficials said construction will begin next quarter & tenders will be issued soon."
        );
        assert!(!page.body_text.contains("Broken"));
        assert!(!page.body_text.contains("__NEXT_DATA__"));
    }

    #[test]
    fn rich_article_dom_body_takes_precedence_over_json_ld_article_body() {
        let rich_dom = "The state electricity regulator approved a new tariff schedule for industrial consumers on Monday, cutting peak-hour surcharges by six percent while keeping residential slabs unchanged for the rest of the financial year.";
        let html = format!(
            r#"<html><head>
            <meta property="og:title" content="HTML Meta Title"/>
            <meta property="article:published_time" content="2026-12-14T10:00:00+05:30"/>
            <link rel="canonical" href="https://news.example.in/html-canonical"/>
            <script type="application/ld+json">
              {{
                "@context": "https://schema.org",
                "@type": "NewsArticle",
                "headline": "JSON-LD Other Headline",
                "datePublished": "2020-01-01T00:00:00Z",
                "mainEntityOfPage": "https://jsonld.example.in/other",
                "articleBody": "JSON-LD body should lose to the rich DOM article even though this JSON-LD paragraph is deliberately written to be longer than the short DOM article text for precedence testing."
              }}
            </script>
            </head><body><article><p>{rich_dom}</p><p>Residential consumers will see no change in their monthly bills this quarter, officials confirmed.</p></article></body></html>"#
        );
        assert!(rich_dom.len() + 90 >= 200);
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(html.as_bytes()).unwrap();

        assert!(page.body_text.contains("peak-hour surcharges by six percent"));
        assert!(page.body_text.contains("Residential consumers will see no change"));
        assert!(!page.body_text.contains("JSON-LD body should lose"));
        assert_eq!(page.title.as_deref(), Some("HTML Meta Title"));
        assert_eq!(
            page.canonical_url.as_deref(),
            Some("https://news.example.in/html-canonical")
        );
        assert_eq!(
            page.published_time.as_deref(),
            Some("2026-12-14T10:00:00+05:30")
        );
    }

    #[test]
    fn strips_newsroom_breadcrumbs_bylines_and_trailing_boilerplate_only() {
        let html = r#"<html><body><article>
          <p>Home / India / Business</p>
          <p>INDIA NEWS</p>
          <p>Updated: December 15, 2026 at 08:30 AM IST</p>
          <p>Written by News Desk</p>
          <p>By Ananya Sharma</p>
          <p>The finance ministry Published its quarterly review on Monday and later Updated the fiscal deficit projection after new data arrived.</p>
          <p>Published reports said the measure will take effect from April 2027.</p>
          <p>Updated norms for small businesses will be notified separately, the ministry said.</p>
          <p>Updated: The ministry's full 180-page report, released alongside the budget documents, also revised the capital expenditure target for the current financial year and outlined new borrowing rules.</p>
          <p>Subscribe to our daily newsletter for more updates.</p>
          <p>Share this article on WhatsApp</p>
          <p>Copyright © 2026 Daily Example. All rights reserved.</p>
        </article></body></html>"#;
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(html.as_bytes()).unwrap();
        let body = &page.body_text;

        assert!(body.contains("The finance ministry Published its quarterly review"));
        assert!(body.contains("Published reports said the measure will take effect"));
        assert!(body.contains("Updated norms for small businesses will be notified"));
        assert!(body.contains("The ministry's full 180-page report"));
        assert!(!body.contains("Home / India"));
        assert!(!body.contains("INDIA NEWS"));
        assert!(!body.contains("Updated: December 15"));
        assert!(!body.contains("Written by News Desk"));
        assert!(!body.contains("By Ananya Sharma"));
        assert!(!body.contains("Subscribe to our daily newsletter"));
        assert!(!body.contains("Share this article on WhatsApp"));
        assert!(!body.contains("Copyright ©"));
        assert!(!body.contains("All rights reserved"));
        assert!(
            body.split("\n\n").count() == 4,
            "only genuine prose paragraphs should remain"
        );
    }

    #[test]
    fn bounds_oversized_json_ld_and_clears_state_between_documents() {
        let huge_body = "LEAKED_FROM_FIRST_DOCUMENT ".repeat(12_000);
        let huge_html = format!(
            r#"<html><body><script type="application/ld+json">{{"@context":"https://schema.org","@type":"NewsArticle","articleBody":"{huge_body}"}}</script></body></html>"#
        );
        let mut extractor = HtmlExtractor::new();
        let page = extractor.extract(huge_html.as_bytes()).unwrap();
        assert_eq!(page.body_text, "");
        let first_arena_bytes = extractor.arena_allocated_bytes();
        assert!(first_arena_bytes < 1024 * 1024);

        let next_html = r#"<html><body>
          <script type="application/ld+json">{"@context":"https://schema.org","@type":"NewsArticle","headline":"Second Story","datePublished":"2026-12-15T09:00:00+05:30","articleBody":"Second document body with clean reporting text selected from JSON-LD."}</script>
        </body></html>"#;
        let page = extractor.extract(next_html.as_bytes()).unwrap();
        assert_eq!(page.title.as_deref(), Some("Second Story"));
        assert_eq!(
            page.published_time.as_deref(),
            Some("2026-12-15T09:00:00+05:30")
        );
        assert_eq!(
            page.body_text,
            "Second document body with clean reporting text selected from JSON-LD."
        );
        assert!(!page.body_text.contains("LEAKED_FROM_FIRST_DOCUMENT"));
        assert!(extractor.arena_allocated_bytes() <= first_arena_bytes);
    }
}
