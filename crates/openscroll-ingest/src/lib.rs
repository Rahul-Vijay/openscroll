//! OpenScroll ingestion primitives (Stage 01):
//! async RSS/Atom polling, streaming HTML extraction, and MinHash wire-copy deduplication.

pub mod archive;
pub mod audit;
pub mod cluster;
pub mod dedup;
pub mod edition;
pub mod embed;
pub mod feed;
pub mod html;
pub mod llm;
pub mod pipeline;
pub mod runner;
pub mod synthesize;
