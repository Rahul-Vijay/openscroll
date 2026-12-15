CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS raw_articles (
    article_id BIGINT PRIMARY KEY,
    source_id TEXT NOT NULL,
    url TEXT NOT NULL,
    lang TEXT NOT NULL,
    published_at BIGINT NOT NULL,
    title TEXT NOT NULL,
    body_text TEXT NOT NULL,
    citations JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_raw_articles_source_published
    ON raw_articles (source_id, published_at DESC);

CREATE TABLE IF NOT EXISTS event_clusters (
    cluster_id BIGINT PRIMARY KEY,
    wire_collapsed_count INTEGER NOT NULL,
    parent_groups JSONB NOT NULL,
    outlet_types JSONB NOT NULL,
    geo_scope JSONB NOT NULL,
    entities JSONB NOT NULL,
    centroid_vec vector(1024),
    articles JSONB NOT NULL,
    last_material_update_at BIGINT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_event_clusters_last_material_update
    ON event_clusters (last_material_update_at DESC);

CREATE INDEX IF NOT EXISTS idx_event_clusters_centroid_hnsw
    ON event_clusters USING hnsw (centroid_vec vector_cosine_ops);

CREATE TABLE IF NOT EXISTS story_cards (
    story_id BIGINT PRIMARY KEY,
    cluster_id BIGINT NOT NULL REFERENCES event_clusters(cluster_id),
    headline_neutral TEXT NOT NULL,
    summary_60w TEXT NOT NULL,
    word_count SMALLINT NOT NULL,
    badge TEXT NOT NULL,
    evidence_gap TEXT,
    d_frame REAL NOT NULL,
    framing_perspectives JSONB NOT NULL,
    claim_tracker_status TEXT NOT NULL,
    primary_region TEXT NOT NULL,
    geo_mask BIGINT NOT NULL,
    topic_id SMALLINT NOT NULL,
    controversy_id INTEGER NOT NULL,
    score JSONB NOT NULL,
    sources JSONB NOT NULL,
    published_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_story_cards_region_published
    ON story_cards (primary_region, published_at DESC);

CREATE INDEX IF NOT EXISTS idx_story_cards_published
    ON story_cards (published_at DESC);

CREATE TABLE IF NOT EXISTS storylines (
    storyline_id BIGINT PRIMARY KEY,
    title TEXT NOT NULL,
    primary_region TEXT NOT NULL,
    geo_mask BIGINT NOT NULL,
    entities JSONB NOT NULL,
    centroid_vec vector(1024),
    parent_groups JSONB NOT NULL,
    numeric_facts JSONB NOT NULL,
    best_verification_tier TEXT NOT NULL,
    timeline JSONB NOT NULL,
    created_at BIGINT NOT NULL,
    last_seen_at BIGINT NOT NULL,
    last_material_update_at BIGINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_storylines_last_material_update
    ON storylines (last_material_update_at DESC);

CREATE INDEX IF NOT EXISTS idx_storylines_centroid_hnsw
    ON storylines USING hnsw (centroid_vec vector_cosine_ops);
