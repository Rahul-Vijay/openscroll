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
                        if counters_text.title_depth.get() > 0 {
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

        let page = state.borrow().finish();
        Ok(page)
    }
}

struct Counters {
    skip_depth: Cell<u32>,
    article_depth: Cell<u32>,
    title_depth: Cell<u32>,
}

impl Counters {
    fn new() -> Self {
        Self {
            skip_depth: Cell::new(0),
            article_depth: Cell::new(0),
            title_depth: Cell::new(0),
        }
    }
}

struct ExtractorState<'bump> {
    bump: &'bump Bump,
    title: BumpString<'bump>,
    og_title: Option<&'bump str>,
    canonical_url: Option<&'bump str>,
    published_time: Option<&'bump str>,
    article_text: BumpString<'bump>,
    fallback_text: BumpString<'bump>,
    article_citations: BumpVec<'bump, &'bump str>,
    fallback_citations: BumpVec<'bump, &'bump str>,
}

impl<'bump> ExtractorState<'bump> {
    fn new(bump: &'bump Bump) -> Self {
        Self {
            bump,
            title: BumpString::new_in(bump),
            og_title: None,
            canonical_url: None,
            published_time: None,
            article_text: BumpString::new_in(bump),
            fallback_text: BumpString::new_in(bump),
            article_citations: BumpVec::new_in(bump),
            fallback_citations: BumpVec::new_in(bump),
        }
    }

    fn intern(&self, value: &str) -> &'bump str {
        let stored: &'bump mut str = self.bump.alloc_str(value);
        stored
    }

    fn finish(&self) -> ExtractedPage {
        let title = self
            .og_title
            .map(normalize_inline)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let t = normalize_inline(&self.title);
                (!t.is_empty()).then_some(t)
            });

        let article_body = normalize_flow(&self.article_text);
        let use_article = !article_body.is_empty();
        let body_text = if use_article {
            article_body
        } else {
            normalize_flow(&self.fallback_text)
        };
        let citation_source = if use_article {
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
            canonical_url: self.canonical_url.map(str::to_string),
            published_time: self.published_time.map(str::to_string),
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
}
