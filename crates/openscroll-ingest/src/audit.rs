//! Embedded DuckDB weekly public drift audit ledger (Stage 05 transparency).
//!
//! Every published [`StoryCard`] is appended to an embedded DuckDB table so the
//! ledger can compute vectorized weekly aggregates over arbitrary time windows,
//! evaluate deterministic drift alerts, and export windows as native Parquet.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use duckdb::{Connection, params};
use openscroll_core::contracts::{FRAMING_DIVERGENCE_THRESHOLD, StoryCard};
use openscroll_core::scoring::{ActionClass, VerificationTier};
use serde::{Deserialize, Serialize};

const ACTION_CLASS_ENACTED: &str = "enacted";
const ACTION_CLASS_FORMAL_PROPOSAL: &str = "formal_proposal";
const ACTION_CLASS_TALK_OR_REACTION: &str = "talk_or_reaction";

const VERIFICATION_TIER_VERIFIED: &str = "verified";
const VERIFICATION_TIER_DEVELOPING: &str = "developing";
const VERIFICATION_TIER_UNVERIFIED_CLAIM: &str = "unverified_claim";

const INIT_SCHEMA_SQL: &str = r"
CREATE TABLE IF NOT EXISTS published_cards_audit (
    edition_id UBIGINT NOT NULL,
    published_at BIGINT NOT NULL,
    story_id UBIGINT NOT NULL,
    cluster_id UBIGINT NOT NULL,
    primary_region VARCHAR NOT NULL,
    topic_id UTINYINT NOT NULL,
    action_class VARCHAR NOT NULL,
    verification_tier VARCHAR NOT NULL,
    s_obj DOUBLE NOT NULL,
    livelihood DOUBLE NOT NULL,
    evidence DOUBLE NOT NULL,
    breadth_norm DOUBLE NOT NULL,
    d_frame DOUBLE NOT NULL,
    rumor_capped BOOLEAN NOT NULL,
    under_reported_boosted BOOLEAN NOT NULL,
    emergency_eligible BOOLEAN NOT NULL,
    parent_group_count UINTEGER NOT NULL,
    wire_collapsed_count UINTEGER NOT NULL,
    parent_groups_json VARCHAR NOT NULL,
    PRIMARY KEY (edition_id, story_id)
);
";

const INSERT_CARD_SQL: &str = r"
INSERT OR REPLACE INTO published_cards_audit (
    edition_id,
    published_at,
    story_id,
    cluster_id,
    primary_region,
    topic_id,
    action_class,
    verification_tier,
    s_obj,
    livelihood,
    evidence,
    breadth_norm,
    d_frame,
    rumor_capped,
    under_reported_boosted,
    emergency_eligible,
    parent_group_count,
    wire_collapsed_count,
    parent_groups_json
) VALUES (
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
)
";

const TOTALS_SQL: &str = r"
SELECT
    COUNT(*)::BIGINT,
    COALESCE(AVG(s_obj), 0.0)::DOUBLE,
    COALESCE(AVG(livelihood), 0.0)::DOUBLE,
    COALESCE(AVG(evidence), 0.0)::DOUBLE,
    COALESCE(AVG(breadth_norm), 0.0)::DOUBLE,
    COALESCE(AVG(CAST(rumor_capped AS DOUBLE)), 0.0)::DOUBLE,
    COALESCE(AVG(CAST(under_reported_boosted AS DOUBLE)), 0.0)::DOUBLE,
    COALESCE(
        AVG(CAST(CASE WHEN d_frame >= ? THEN 1 ELSE 0 END AS DOUBLE)),
        0.0
    )::DOUBLE,
    COALESCE(SUM(wire_collapsed_count), 0)::BIGINT
FROM published_cards_audit
WHERE published_at >= ? AND published_at < ?
";

const ACTION_CLASS_SHARES_SQL: &str = r"
SELECT action_class, COUNT(*)::BIGINT
FROM published_cards_audit
WHERE published_at >= ? AND published_at < ?
GROUP BY action_class
";

const VERIFICATION_TIERS_SQL: &str = r"
SELECT verification_tier, COUNT(*)::BIGINT
FROM published_cards_audit
WHERE published_at >= ? AND published_at < ?
GROUP BY verification_tier
";

const REGIONAL_SQL: &str = r"
SELECT
    primary_region,
    COUNT(*)::BIGINT,
    COALESCE(AVG(s_obj), 0.0)::DOUBLE,
    COALESCE(AVG(breadth_norm), 0.0)::DOUBLE,
    COALESCE(SUM(CAST(under_reported_boosted AS BIGINT)), 0)::BIGINT
FROM published_cards_audit
WHERE published_at >= ? AND published_at < ?
GROUP BY primary_region
";

const PARENT_GROUPS_SQL: &str = r#"
WITH expanded AS (
    SELECT DISTINCT
        edition_id,
        story_id,
        unnest(from_json(parent_groups_json, '["VARCHAR"]')) AS parent_group
    FROM published_cards_audit
    WHERE published_at >= ? AND published_at < ?
)
SELECT parent_group, COUNT(*)::BIGINT
FROM expanded
WHERE parent_group IS NOT NULL AND parent_group <> ''
GROUP BY parent_group
ORDER BY COUNT(*) DESC, parent_group ASC
"#;

const WINDOW_COUNT_SQL: &str = r"
SELECT COUNT(*)::BIGINT
FROM published_cards_audit
WHERE published_at >= ? AND published_at < ?
";

/// Errors returned by [`DriftAuditLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditError {
    Open(String),
    Execute(String),
    Query(String),
    Transaction(String),
    Serialize(String),
    InvalidPath(String),
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open(msg) => write!(f, "failed to open duckdb audit ledger: {msg}"),
            Self::Execute(msg) => write!(f, "audit ledger execute error: {msg}"),
            Self::Query(msg) => write!(f, "audit ledger query error: {msg}"),
            Self::Transaction(msg) => write!(f, "audit ledger transaction error: {msg}"),
            Self::Serialize(msg) => write!(f, "audit report serialization error: {msg}"),
            Self::InvalidPath(msg) => write!(f, "invalid audit export path: {msg}"),
        }
    }
}

impl std::error::Error for AuditError {}

/// Thresholds that trigger deterministic weekly public drift alerts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditDriftThresholds {
    pub max_talk_share: f64,
    pub max_single_group_share: f64,
    pub max_parent_group_hhi: f64,
    pub max_rumor_cap_rate: f64,
}

impl Default for AuditDriftThresholds {
    fn default() -> Self {
        Self {
            max_talk_share: 0.20,
            max_single_group_share: 0.35,
            max_parent_group_hhi: 0.25,
            max_rumor_cap_rate: 0.25,
        }
    }
}

/// Kind of deterministic drift alert emitted by a weekly audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftAlertKind {
    HighTalkShare,
    SingleGroupDominance,
    HighParentGroupHhi,
    ElevatedRumorCapRate,
}

/// A single deterministic drift alert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftAlert {
    pub kind: DriftAlertKind,
    pub observed: f64,
    pub threshold: f64,
    pub detail: String,
}

/// Per-region weekly audit slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionalAuditSlice {
    pub region: String,
    pub card_count: u64,
    pub share: f64,
    pub mean_s_obj: f64,
    pub mean_breadth_norm: f64,
    pub under_reported_boosted_count: u64,
}

/// Share of parent-group appearances across the audited window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParentGroupShare {
    pub parent_group: String,
    pub appearances: u64,
    pub share: f64,
}

/// Weekly public drift report computed over `[window_start_unix, window_end_unix)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeeklyDriftReport {
    pub window_start_unix: i64,
    pub window_end_unix: i64,
    pub total_cards: u64,
    pub action_class_shares: BTreeMap<String, f64>,
    pub verification_tier_counts: BTreeMap<String, u64>,
    pub regional_distribution: Vec<RegionalAuditSlice>,
    pub mean_s_obj: f64,
    pub mean_livelihood: f64,
    pub mean_evidence: f64,
    pub mean_breadth_norm: f64,
    pub rumor_cap_rate: f64,
    pub under_reported_boost_rate: f64,
    pub framing_divergence_rate: f64,
    pub total_wire_collapsed: u64,
    pub parent_group_hhi: f64,
    pub top_parent_groups: Vec<ParentGroupShare>,
    pub drift_alerts: Vec<DriftAlert>,
}

/// Audit row input for one published story card in an edition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuditEntry<'a> {
    pub edition_id: u64,
    pub action_class: ActionClass,
    pub wire_collapsed_count: u32,
    pub card: &'a StoryCard,
}

/// Embedded DuckDB ledger of published cards for weekly public drift audits.
pub struct DriftAuditLedger {
    conn: Connection,
}

impl DriftAuditLedger {
    /// Opens an in-memory DuckDB ledger and initializes the audit schema.
    pub fn open_in_memory() -> Result<Self, AuditError> {
        let conn = Connection::open_in_memory().map_err(|e| AuditError::Open(e.to_string()))?;
        Self::from_connection(conn)
    }

    /// Opens or creates a persistent DuckDB ledger at `path` and initializes the schema.
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, AuditError> {
        let conn = Connection::open(path).map_err(|e| AuditError::Open(e.to_string()))?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> Result<Self, AuditError> {
        conn.execute_batch(INIT_SCHEMA_SQL)
            .map_err(|e| AuditError::Execute(e.to_string()))?;
        Ok(Self { conn })
    }

    /// Records or replaces one published card in the ledger.
    pub fn record(&self, entry: &AuditEntry<'_>) -> Result<(), AuditError> {
        let row = AuditRow::try_from_entry(entry)?;
        self.conn
            .execute(
                INSERT_CARD_SQL,
                params![
                    row.edition_id,
                    row.published_at,
                    row.story_id,
                    row.cluster_id,
                    row.primary_region,
                    row.topic_id,
                    row.action_class,
                    row.verification_tier,
                    row.s_obj,
                    row.livelihood,
                    row.evidence,
                    row.breadth_norm,
                    row.d_frame,
                    row.rumor_capped,
                    row.under_reported_boosted,
                    row.emergency_eligible,
                    row.parent_group_count,
                    row.wire_collapsed_count,
                    row.parent_groups_json,
                ],
            )
            .map_err(|e| AuditError::Execute(e.to_string()))?;
        Ok(())
    }

    /// Records a batch of published cards inside a single DuckDB transaction.
    pub fn record_batch(&mut self, entries: &[AuditEntry<'_>]) -> Result<usize, AuditError> {
        if entries.is_empty() {
            return Ok(0);
        }

        let mut stmt = self
            .conn
            .prepare(INSERT_CARD_SQL)
            .map_err(|e| AuditError::Execute(e.to_string()))?;
        self.conn
            .execute_batch("BEGIN TRANSACTION")
            .map_err(|e| AuditError::Transaction(e.to_string()))?;

        for entry in entries {
            let row = match AuditRow::try_from_entry(entry) {
                Ok(row) => row,
                Err(err) => {
                    let _ = self.conn.execute_batch("ROLLBACK");
                    return Err(err);
                }
            };
            if let Err(err) = stmt.execute(params![
                row.edition_id,
                row.published_at,
                row.story_id,
                row.cluster_id,
                row.primary_region,
                row.topic_id,
                row.action_class,
                row.verification_tier,
                row.s_obj,
                row.livelihood,
                row.evidence,
                row.breadth_norm,
                row.d_frame,
                row.rumor_capped,
                row.under_reported_boosted,
                row.emergency_eligible,
                row.parent_group_count,
                row.wire_collapsed_count,
                row.parent_groups_json,
            ]) {
                let _ = self.conn.execute_batch("ROLLBACK");
                return Err(AuditError::Execute(err.to_string()));
            }
        }
        drop(stmt);

        self.conn
            .execute_batch("COMMIT")
            .map_err(|e| AuditError::Transaction(e.to_string()))?;
        Ok(entries.len())
    }

    /// Computes a deterministic weekly drift report over `[window_start_unix, window_end_unix)`.
    pub fn compute_weekly_report(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
        thresholds: &AuditDriftThresholds,
    ) -> Result<WeeklyDriftReport, AuditError> {
        let mut totals_stmt = self.conn.prepare(TOTALS_SQL).map_err(query_err)?;
        let mut totals_rows = totals_stmt
            .query(params![
                f64::from(FRAMING_DIVERGENCE_THRESHOLD),
                window_start_unix,
                window_end_unix
            ])
            .map_err(query_err)?;
        let totals_row = totals_rows
            .next()
            .map_err(query_err)?
            .ok_or_else(|| AuditError::Query("totals aggregate returned no row".to_string()))?;

        let total_cards_i64: i64 = totals_row.get(0).map_err(query_err)?;
        let mean_s_obj: f64 = totals_row.get(1).map_err(query_err)?;
        let mean_livelihood: f64 = totals_row.get(2).map_err(query_err)?;
        let mean_evidence: f64 = totals_row.get(3).map_err(query_err)?;
        let mean_breadth_norm: f64 = totals_row.get(4).map_err(query_err)?;
        let rumor_cap_rate: f64 = totals_row.get(5).map_err(query_err)?;
        let under_reported_boost_rate: f64 = totals_row.get(6).map_err(query_err)?;
        let framing_divergence_rate: f64 = totals_row.get(7).map_err(query_err)?;
        let total_wire_collapsed_i64: i64 = totals_row.get(8).map_err(query_err)?;

        let total_cards = u64::try_from(total_cards_i64)
            .map_err(|_| AuditError::Query(format!("negative card count: {total_cards_i64}")))?;
        let total_wire_collapsed = u64::try_from(total_wire_collapsed_i64).map_err(|_| {
            AuditError::Query(format!(
                "negative wire collapsed count: {total_wire_collapsed_i64}"
            ))
        })?;

        let action_class_shares =
            self.query_action_class_shares(window_start_unix, window_end_unix, total_cards)?;
        let verification_tier_counts =
            self.query_verification_tier_counts(window_start_unix, window_end_unix)?;
        let regional_distribution =
            self.query_regional_distribution(window_start_unix, window_end_unix, total_cards)?;
        let (parent_group_hhi, top_parent_groups) =
            self.query_parent_groups(window_start_unix, window_end_unix)?;

        let mut drift_alerts = Vec::new();
        let talk_share = action_class_shares
            .get(ACTION_CLASS_TALK_OR_REACTION)
            .copied()
            .unwrap_or(0.0);
        if talk_share > thresholds.max_talk_share {
            drift_alerts.push(DriftAlert {
                kind: DriftAlertKind::HighTalkShare,
                observed: talk_share,
                threshold: thresholds.max_talk_share,
                detail: format!(
                    "talk_or_reaction share {talk_share:.4} exceeds max {:.4}",
                    thresholds.max_talk_share
                ),
            });
        }

        let top_group_share = top_parent_groups.first().map(|g| g.share).unwrap_or(0.0);
        if top_group_share > thresholds.max_single_group_share {
            drift_alerts.push(DriftAlert {
                kind: DriftAlertKind::SingleGroupDominance,
                observed: top_group_share,
                threshold: thresholds.max_single_group_share,
                detail: format!(
                    "largest parent group share {top_group_share:.4} exceeds max {:.4}",
                    thresholds.max_single_group_share
                ),
            });
        }
        if parent_group_hhi > thresholds.max_parent_group_hhi {
            drift_alerts.push(DriftAlert {
                kind: DriftAlertKind::HighParentGroupHhi,
                observed: parent_group_hhi,
                threshold: thresholds.max_parent_group_hhi,
                detail: format!(
                    "parent group HHI {parent_group_hhi:.4} exceeds max {:.4}",
                    thresholds.max_parent_group_hhi
                ),
            });
        }
        if rumor_cap_rate > thresholds.max_rumor_cap_rate {
            drift_alerts.push(DriftAlert {
                kind: DriftAlertKind::ElevatedRumorCapRate,
                observed: rumor_cap_rate,
                threshold: thresholds.max_rumor_cap_rate,
                detail: format!(
                    "rumor cap rate {rumor_cap_rate:.4} exceeds max {:.4}",
                    thresholds.max_rumor_cap_rate
                ),
            });
        }

        Ok(WeeklyDriftReport {
            window_start_unix,
            window_end_unix,
            total_cards,
            action_class_shares,
            verification_tier_counts,
            regional_distribution,
            mean_s_obj,
            mean_livelihood,
            mean_evidence,
            mean_breadth_norm,
            rumor_cap_rate,
            under_reported_boost_rate,
            framing_divergence_rate,
            total_wire_collapsed,
            parent_group_hhi,
            top_parent_groups,
            drift_alerts,
        })
    }

    /// Exports the audited card rows in `[window_start_unix, window_end_unix)` as Parquet.
    pub fn export_window_parquet(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
        out_path: impl AsRef<Path>,
    ) -> Result<u64, AuditError> {
        let path = out_path.as_ref();
        let path_str = path
            .to_str()
            .ok_or_else(|| AuditError::InvalidPath("output path is not valid UTF-8".to_string()))?;
        if path_str.is_empty() {
            return Err(AuditError::InvalidPath(
                "output path cannot be empty".to_string(),
            ));
        }
        if path_str.contains('\0') {
            return Err(AuditError::InvalidPath(
                "output path cannot contain NUL bytes".to_string(),
            ));
        }
        if path_str.contains('\'') || path_str.contains('"') {
            return Err(AuditError::InvalidPath(
                "output path cannot contain quote characters".to_string(),
            ));
        }

        let mut count_stmt = self.conn.prepare(WINDOW_COUNT_SQL).map_err(query_err)?;
        let mut count_rows = count_stmt
            .query(params![window_start_unix, window_end_unix])
            .map_err(query_err)?;
        let count_row = count_rows
            .next()
            .map_err(query_err)?
            .ok_or_else(|| AuditError::Query("window count query returned no row".to_string()))?;
        let exported_i64: i64 = count_row.get(0).map_err(query_err)?;
        let exported = u64::try_from(exported_i64)
            .map_err(|_| AuditError::Query(format!("negative export count: {exported_i64}")))?;

        let copy_sql = format!(
            "COPY (\
                SELECT edition_id, published_at, story_id, cluster_id, primary_region, \
                       topic_id, action_class, verification_tier, s_obj, livelihood, \
                       evidence, breadth_norm, d_frame, rumor_capped, \
                       under_reported_boosted, emergency_eligible, parent_group_count, \
                       wire_collapsed_count, parent_groups_json \
                FROM published_cards_audit \
                WHERE published_at >= {window_start_unix} \
                  AND published_at < {window_end_unix} \
                ORDER BY published_at, edition_id, story_id\
            ) TO '{path_str}' (FORMAT PARQUET)"
        );
        self.conn
            .execute_batch(&copy_sql)
            .map_err(|e| AuditError::Execute(e.to_string()))?;
        Ok(exported)
    }

    /// Serializes a weekly drift report to JSON.
    pub fn report_to_json(report: &WeeklyDriftReport) -> Result<String, AuditError> {
        serde_json::to_string(report).map_err(|e| AuditError::Serialize(e.to_string()))
    }

    fn query_action_class_shares(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
        total_cards: u64,
    ) -> Result<BTreeMap<String, f64>, AuditError> {
        let mut shares = BTreeMap::new();
        let mut stmt = self
            .conn
            .prepare(ACTION_CLASS_SHARES_SQL)
            .map_err(query_err)?;
        let rows = stmt
            .query_map(params![window_start_unix, window_end_unix], |row| {
                let class: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((class, count))
            })
            .map_err(query_err)?;
        for row in rows {
            let (class, count_i64) = row.map_err(query_err)?;
            let count = u64::try_from(count_i64).map_err(|_| {
                AuditError::Query(format!("negative action class count: {count_i64}"))
            })?;
            let share = if total_cards == 0 {
                0.0
            } else {
                count as f64 / total_cards as f64
            };
            shares.insert(class, share);
        }
        Ok(shares)
    }

    fn query_verification_tier_counts(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
    ) -> Result<BTreeMap<String, u64>, AuditError> {
        let mut counts = BTreeMap::new();
        let mut stmt = self
            .conn
            .prepare(VERIFICATION_TIERS_SQL)
            .map_err(query_err)?;
        let rows = stmt
            .query_map(params![window_start_unix, window_end_unix], |row| {
                let tier: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((tier, count))
            })
            .map_err(query_err)?;
        for row in rows {
            let (tier, count_i64) = row.map_err(query_err)?;
            let count = u64::try_from(count_i64).map_err(|_| {
                AuditError::Query(format!("negative verification tier count: {count_i64}"))
            })?;
            counts.insert(tier, count);
        }
        Ok(counts)
    }

    fn query_regional_distribution(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
        total_cards: u64,
    ) -> Result<Vec<RegionalAuditSlice>, AuditError> {
        let mut slices = Vec::new();
        let mut stmt = self.conn.prepare(REGIONAL_SQL).map_err(query_err)?;
        let rows = stmt
            .query_map(params![window_start_unix, window_end_unix], |row| {
                let region: String = row.get(0)?;
                let card_count: i64 = row.get(1)?;
                let mean_s_obj: f64 = row.get(2)?;
                let mean_breadth_norm: f64 = row.get(3)?;
                let boosted_count: i64 = row.get(4)?;
                Ok((
                    region,
                    card_count,
                    mean_s_obj,
                    mean_breadth_norm,
                    boosted_count,
                ))
            })
            .map_err(query_err)?;
        for row in rows {
            let (region, count_i64, mean_s_obj, mean_breadth_norm, boosted_i64) =
                row.map_err(query_err)?;
            let card_count = u64::try_from(count_i64)
                .map_err(|_| AuditError::Query(format!("negative regional count: {count_i64}")))?;
            let under_reported_boosted_count = u64::try_from(boosted_i64)
                .map_err(|_| AuditError::Query(format!("negative boosted count: {boosted_i64}")))?;
            let share = if total_cards == 0 {
                0.0
            } else {
                card_count as f64 / total_cards as f64
            };
            slices.push(RegionalAuditSlice {
                region,
                card_count,
                share,
                mean_s_obj,
                mean_breadth_norm,
                under_reported_boosted_count,
            });
        }
        slices.sort_by(|a, b| {
            b.card_count
                .cmp(&a.card_count)
                .then_with(|| a.region.cmp(&b.region))
        });
        Ok(slices)
    }

    fn query_parent_groups(
        &self,
        window_start_unix: i64,
        window_end_unix: i64,
    ) -> Result<(f64, Vec<ParentGroupShare>), AuditError> {
        let mut appearances = Vec::new();
        let mut stmt = self.conn.prepare(PARENT_GROUPS_SQL).map_err(query_err)?;
        let rows = stmt
            .query_map(params![window_start_unix, window_end_unix], |row| {
                let group: String = row.get(0)?;
                let count: i64 = row.get(1)?;
                Ok((group, count))
            })
            .map_err(query_err)?;
        for row in rows {
            let (group, count_i64) = row.map_err(query_err)?;
            let count = u64::try_from(count_i64).map_err(|_| {
                AuditError::Query(format!("negative parent group appearances: {count_i64}"))
            })?;
            appearances.push((group, count));
        }

        appearances.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total_appearances: u64 = appearances.iter().map(|(_, count)| *count).sum();
        if total_appearances == 0 {
            return Ok((0.0, Vec::new()));
        }

        let mut shares = Vec::with_capacity(appearances.len());
        let mut hhi = 0.0_f64;
        for (parent_group, count) in appearances {
            let share = count as f64 / total_appearances as f64;
            hhi += share * share;
            shares.push(ParentGroupShare {
                parent_group,
                appearances: count,
                share,
            });
        }
        hhi = hhi.clamp(0.0, 1.0);
        Ok((hhi, shares))
    }
}

/// Serializes a weekly drift report to JSON.
pub fn report_to_json(report: &WeeklyDriftReport) -> Result<String, AuditError> {
    DriftAuditLedger::report_to_json(report)
}

fn query_err(err: duckdb::Error) -> AuditError {
    AuditError::Query(err.to_string())
}

struct AuditRow {
    edition_id: u64,
    published_at: i64,
    story_id: u64,
    cluster_id: u64,
    primary_region: String,
    topic_id: u8,
    action_class: &'static str,
    verification_tier: &'static str,
    s_obj: f64,
    livelihood: f64,
    evidence: f64,
    breadth_norm: f64,
    d_frame: f64,
    rumor_capped: bool,
    under_reported_boosted: bool,
    emergency_eligible: bool,
    parent_group_count: u32,
    wire_collapsed_count: u32,
    parent_groups_json: String,
}

impl AuditRow {
    fn try_from_entry(entry: &AuditEntry<'_>) -> Result<Self, AuditError> {
        let card = entry.card;
        let parent_groups: BTreeSet<&str> = card
            .sources
            .iter()
            .map(|source| source.parent_group.as_str())
            .filter(|group| !group.is_empty())
            .collect();
        let parent_groups_json = serde_json::to_string(&parent_groups)
            .map_err(|e| AuditError::Serialize(e.to_string()))?;
        let parent_group_count = u32::try_from(parent_groups.len()).map_err(|_| {
            AuditError::Serialize(format!("too many parent groups on story {}", card.story_id))
        })?;

        Ok(Self {
            edition_id: entry.edition_id,
            published_at: card.published_at,
            story_id: card.story_id,
            cluster_id: card.cluster_id,
            primary_region: card.primary_region.clone(),
            topic_id: card.topic_id,
            action_class: action_class_name(entry.action_class),
            verification_tier: verification_tier_name(card.badge),
            s_obj: f64::from(card.score.s_obj),
            livelihood: f64::from(card.score.livelihood),
            evidence: f64::from(card.score.evidence),
            breadth_norm: f64::from(card.score.breadth_norm),
            d_frame: f64::from(card.d_frame),
            rumor_capped: card.score.rumor_capped,
            under_reported_boosted: card.score.under_reported_boosted,
            emergency_eligible: card.score.emergency_eligible,
            parent_group_count,
            wire_collapsed_count: entry.wire_collapsed_count,
            parent_groups_json,
        })
    }
}

fn action_class_name(action_class: ActionClass) -> &'static str {
    match action_class {
        ActionClass::Enacted => ACTION_CLASS_ENACTED,
        ActionClass::FormalProposal => ACTION_CLASS_FORMAL_PROPOSAL,
        ActionClass::TalkOrReaction => ACTION_CLASS_TALK_OR_REACTION,
    }
}

fn verification_tier_name(tier: VerificationTier) -> &'static str {
    match tier {
        VerificationTier::Verified => VERIFICATION_TIER_VERIFIED,
        VerificationTier::Developing => VERIFICATION_TIER_DEVELOPING,
        VerificationTier::UnverifiedClaim => VERIFICATION_TIER_UNVERIFIED_CLAIM,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openscroll_core::contracts::{CardSourceRef, ClaimTrackerStatus, StoryCard};
    use openscroll_core::scoring::{ObjectiveScore, OutletType};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const WEEK_START: i64 = 1_760_000_000;
    const WEEK_END: i64 = WEEK_START + 7 * 86_400;

    #[derive(Clone, Copy)]
    struct CardSpec<'a> {
        story_id: u64,
        region: &'a str,
        topic_id: u8,
        badge: VerificationTier,
        published_at: i64,
        d_frame: f32,
        s_obj: f32,
        livelihood: f32,
        evidence: f32,
        breadth_norm: f32,
        rumor_capped: bool,
        under_reported_boosted: bool,
        emergency_eligible: bool,
        parent_groups: &'a [&'a str],
    }

    impl<'a> CardSpec<'a> {
        fn new(
            story_id: u64,
            region: &'a str,
            published_at: i64,
            parent_groups: &'a [&'a str],
        ) -> Self {
            Self {
                story_id,
                region,
                topic_id: 1,
                badge: VerificationTier::Verified,
                published_at,
                d_frame: 0.0,
                s_obj: 6.0,
                livelihood: 6.0,
                evidence: 6.0,
                breadth_norm: 5.0,
                rumor_capped: false,
                under_reported_boosted: false,
                emergency_eligible: false,
                parent_groups,
            }
        }
    }

    struct RecordSpec<'a> {
        edition_id: u64,
        action_class: ActionClass,
        wire_collapsed_count: u32,
        card: CardSpec<'a>,
    }

    fn card(spec: CardSpec<'_>) -> StoryCard {
        let sources = spec
            .parent_groups
            .iter()
            .enumerate()
            .map(|(idx, group)| CardSourceRef {
                source_id: format!("src_{idx}"),
                source_name: format!("Outlet {idx}"),
                parent_group: (*group).to_string(),
                outlet_type: OutletType::RegionalLocal,
                url: format!("https://example.com/{}", spec.story_id),
            })
            .collect();
        StoryCard {
            story_id: spec.story_id,
            cluster_id: spec.story_id + 10_000,
            headline_neutral: format!("Neutral headline {}", spec.story_id),
            summary_60w: "A neutral fifty-five word summary grounded in verified sources."
                .to_string(),
            word_count: 55,
            badge: spec.badge,
            evidence_gap: None,
            d_frame: spec.d_frame,
            framing_perspectives: Vec::new(),
            claim_tracker_status: ClaimTrackerStatus::Corroborated,
            primary_region: spec.region.to_string(),
            geo_mask: 0,
            topic_id: spec.topic_id,
            controversy_id: 0,
            score: ObjectiveScore {
                s_obj: spec.s_obj,
                livelihood: spec.livelihood,
                evidence: spec.evidence,
                breadth_norm: spec.breadth_norm,
                freshness: 1.0,
                verification_tier: spec.badge,
                rumor_capped: spec.rumor_capped,
                under_reported_boosted: spec.under_reported_boosted,
                emergency_eligible: spec.emergency_eligible,
            },
            sources,
            published_at: spec.published_at,
            updated_at: spec.published_at + 30,
        }
    }

    fn record_specs(ledger: &mut DriftAuditLedger, specs: &[RecordSpec<'_>]) -> usize {
        let cards: Vec<StoryCard> = specs.iter().map(|spec| card(spec.card)).collect();
        let entries: Vec<AuditEntry<'_>> = specs
            .iter()
            .zip(cards.iter())
            .map(|(spec, story_card)| AuditEntry {
                edition_id: spec.edition_id,
                action_class: spec.action_class,
                wire_collapsed_count: spec.wire_collapsed_count,
                card: story_card,
            })
            .collect();
        ledger.record_batch(&entries).expect("record batch")
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    fn temp_path(label: &str, ext: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-audit-{label}-{}-{nanos}-{seq}.{ext}",
            std::process::id()
        ))
    }

    fn realistic_week_specs() -> Vec<RecordSpec<'static>> {
        let mut in_national = CardSpec::new(
            101,
            "IN",
            WEEK_START + 1_000,
            &["grp_hindu", "grp_hindu", "grp_toi"],
        );
        in_national.topic_id = 1;
        in_national.s_obj = 7.0;
        in_national.livelihood = 8.0;
        in_national.evidence = 7.5;
        in_national.breadth_norm = 6.0;
        in_national.d_frame = 0.10;

        let mut bengaluru_proposal =
            CardSpec::new(102, "IN-KA-BLR", WEEK_START + 2_000, &["grp_express"]);
        bengaluru_proposal.topic_id = 4;
        bengaluru_proposal.badge = VerificationTier::Developing;
        bengaluru_proposal.s_obj = 5.0;
        bengaluru_proposal.livelihood = 5.0;
        bengaluru_proposal.evidence = 5.0;
        bengaluru_proposal.breadth_norm = 4.0;
        bengaluru_proposal.d_frame = 0.05;

        let mut assam_scoop = CardSpec::new(
            103,
            "IN-AS",
            WEEK_START + 3_000,
            &["grp_sentinel", "grp_official"],
        );
        assam_scoop.topic_id = 3;
        assam_scoop.s_obj = 8.0;
        assam_scoop.livelihood = 9.0;
        assam_scoop.evidence = 8.5;
        assam_scoop.breadth_norm = 6.5;
        assam_scoop.under_reported_boosted = true;
        assam_scoop.emergency_eligible = true;

        let mut sea_story = CardSpec::new(104, "SEA-ID", WEEK_START + 4_000, &["grp_jakarta"]);
        sea_story.topic_id = 2;
        sea_story.s_obj = 6.0;
        sea_story.livelihood = 7.0;
        sea_story.evidence = 6.0;
        sea_story.breadth_norm = 5.0;
        sea_story.d_frame = 0.30;

        let mut rumor_card = CardSpec::new(
            105,
            "IN",
            WEEK_START + 5_000,
            &["grp_tv_a", "grp_tv_b", "grp_tv_a"],
        );
        rumor_card.badge = VerificationTier::UnverifiedClaim;
        rumor_card.s_obj = 4.5;
        rumor_card.livelihood = 1.0;
        rumor_card.evidence = 2.0;
        rumor_card.breadth_norm = 4.0;
        rumor_card.d_frame = 0.12;
        rumor_card.rumor_capped = true;

        let mut second_proposal = CardSpec::new(106, "IN", WEEK_START + 6_000, &["grp_hindu"]);
        second_proposal.badge = VerificationTier::Developing;
        second_proposal.s_obj = 5.5;
        second_proposal.livelihood = 4.5;
        second_proposal.evidence = 5.25;
        second_proposal.breadth_norm = 5.0;
        second_proposal.d_frame = 0.20;

        let mut second_bengaluru = CardSpec::new(
            107,
            "IN-KA-BLR",
            WEEK_START + 6_000,
            &["grp_express", "grp_toi"],
        );
        second_bengaluru.s_obj = 6.5;
        second_bengaluru.livelihood = 6.75;
        second_bengaluru.evidence = 6.5;
        second_bengaluru.breadth_norm = 5.5;
        second_bengaluru.d_frame = 0.40;

        let mut prior_week = CardSpec::new(199, "IN", WEEK_START - 3_600, &["grp_ghost"]);
        prior_week.badge = VerificationTier::UnverifiedClaim;
        prior_week.s_obj = 9.9;
        prior_week.livelihood = 9.9;
        prior_week.evidence = 1.0;
        prior_week.breadth_norm = 9.9;
        prior_week.d_frame = 0.90;
        prior_week.rumor_capped = true;
        prior_week.under_reported_boosted = true;

        vec![
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::Enacted,
                wire_collapsed_count: 2,
                card: in_national,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::FormalProposal,
                wire_collapsed_count: 0,
                card: bengaluru_proposal,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::Enacted,
                wire_collapsed_count: 1,
                card: assam_scoop,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::Enacted,
                wire_collapsed_count: 3,
                card: sea_story,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::TalkOrReaction,
                wire_collapsed_count: 0,
                card: rumor_card,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::FormalProposal,
                wire_collapsed_count: 0,
                card: second_proposal,
            },
            RecordSpec {
                edition_id: 1,
                action_class: ActionClass::Enacted,
                wire_collapsed_count: 4,
                card: second_bengaluru,
            },
            RecordSpec {
                edition_id: 0,
                action_class: ActionClass::TalkOrReaction,
                wire_collapsed_count: 50,
                card: prior_week,
            },
        ]
    }

    #[test]
    fn weekly_report_aggregates_multi_region_week_excluding_prior_window() {
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let recorded = record_specs(&mut ledger, &realistic_week_specs());
        assert_eq!(recorded, 8);

        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("compute weekly report");

        assert_eq!(report.window_start_unix, WEEK_START);
        assert_eq!(report.window_end_unix, WEEK_END);
        assert_eq!(report.total_cards, 7);

        assert_eq!(report.action_class_shares.len(), 3);
        assert_close(
            *report
                .action_class_shares
                .get("enacted")
                .expect("enacted share"),
            4.0 / 7.0,
        );
        assert_close(
            *report
                .action_class_shares
                .get("formal_proposal")
                .expect("formal proposal share"),
            2.0 / 7.0,
        );
        assert_close(
            *report
                .action_class_shares
                .get("talk_or_reaction")
                .expect("talk share"),
            1.0 / 7.0,
        );

        assert_eq!(report.verification_tier_counts.get("verified"), Some(&4));
        assert_eq!(report.verification_tier_counts.get("developing"), Some(&2));
        assert_eq!(
            report.verification_tier_counts.get("unverified_claim"),
            Some(&1)
        );

        assert_eq!(report.regional_distribution.len(), 4);
        let regions: Vec<&str> = report
            .regional_distribution
            .iter()
            .map(|slice| slice.region.as_str())
            .collect();
        assert_eq!(regions, vec!["IN", "IN-KA-BLR", "IN-AS", "SEA-ID"]);

        let india = &report.regional_distribution[0];
        assert_eq!(india.card_count, 3);
        assert_close(india.share, 3.0 / 7.0);
        assert_close(india.mean_s_obj, 17.0 / 3.0);
        assert_close(india.mean_breadth_norm, 5.0);
        assert_eq!(india.under_reported_boosted_count, 0);

        let bengaluru = &report.regional_distribution[1];
        assert_eq!(bengaluru.card_count, 2);
        assert_close(bengaluru.share, 2.0 / 7.0);
        assert_close(bengaluru.mean_s_obj, 5.75);
        assert_close(bengaluru.mean_breadth_norm, 4.75);

        let assam = &report.regional_distribution[2];
        assert_eq!(assam.card_count, 1);
        assert_close(assam.share, 1.0 / 7.0);
        assert_close(assam.mean_s_obj, 8.0);
        assert_close(assam.mean_breadth_norm, 6.5);
        assert_eq!(assam.under_reported_boosted_count, 1);

        let sea = &report.regional_distribution[3];
        assert_eq!(sea.card_count, 1);
        assert_close(sea.share, 1.0 / 7.0);
        assert_close(sea.mean_s_obj, 6.0);
        assert_close(sea.mean_breadth_norm, 5.0);

        assert_close(report.mean_s_obj, 42.5 / 7.0);
        assert_close(report.mean_livelihood, 41.25 / 7.0);
        assert_close(report.mean_evidence, 40.75 / 7.0);
        assert_close(report.mean_breadth_norm, 36.0 / 7.0);
        assert_close(report.rumor_cap_rate, 1.0 / 7.0);
        assert_close(report.under_reported_boost_rate, 1.0 / 7.0);
        assert_close(report.framing_divergence_rate, 2.0 / 7.0);
        assert_eq!(report.total_wire_collapsed, 10);

        assert_close(report.parent_group_hhi, 17.0 / 121.0);
        let expected_groups = [
            ("grp_express", 2u64),
            ("grp_hindu", 2),
            ("grp_toi", 2),
            ("grp_jakarta", 1),
            ("grp_official", 1),
            ("grp_sentinel", 1),
            ("grp_tv_a", 1),
            ("grp_tv_b", 1),
        ];
        assert_eq!(report.top_parent_groups.len(), expected_groups.len());
        for (actual, (expected_name, expected_appearances)) in
            report.top_parent_groups.iter().zip(expected_groups.iter())
        {
            assert_eq!(actual.parent_group, *expected_name);
            assert_eq!(actual.appearances, *expected_appearances);
            assert_close(actual.share, *expected_appearances as f64 / 11.0);
        }
        assert!(report.drift_alerts.is_empty());
    }

    #[test]
    fn weekly_report_empty_window_is_zeroed_and_alert_free() {
        let ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("compute empty report");
        assert_eq!(report.total_cards, 0);
        assert!(report.action_class_shares.is_empty());
        assert!(report.verification_tier_counts.is_empty());
        assert!(report.regional_distribution.is_empty());
        assert_eq!(report.mean_s_obj, 0.0);
        assert_eq!(report.mean_livelihood, 0.0);
        assert_eq!(report.mean_evidence, 0.0);
        assert_eq!(report.mean_breadth_norm, 0.0);
        assert_eq!(report.rumor_cap_rate, 0.0);
        assert_eq!(report.under_reported_boost_rate, 0.0);
        assert_eq!(report.framing_divergence_rate, 0.0);
        assert_eq!(report.total_wire_collapsed, 0);
        assert_eq!(report.parent_group_hhi, 0.0);
        assert!(report.top_parent_groups.is_empty());
        assert!(report.drift_alerts.is_empty());
    }

    #[test]
    fn report_detects_injected_partisan_talk_blitz() {
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let group_names: [&[&str]; 5] =
            [&["grp_a"], &["grp_b"], &["grp_c"], &["grp_d"], &["grp_e"]];
        let mut cards = Vec::new();
        for (idx, groups) in group_names.iter().enumerate() {
            let mut spec = CardSpec::new(
                200 + idx as u64,
                "IN",
                WEEK_START + 100 + idx as i64,
                groups,
            );
            spec.s_obj = 2.0;
            spec.livelihood = 0.5;
            spec.evidence = 4.0;
            cards.push(spec);
        }
        let built: Vec<StoryCard> = cards.iter().map(|spec| card(*spec)).collect();
        let entries: Vec<AuditEntry<'_>> = built
            .iter()
            .map(|story_card| AuditEntry {
                edition_id: 5,
                action_class: ActionClass::TalkOrReaction,
                wire_collapsed_count: 0,
                card: story_card,
            })
            .collect();
        assert_eq!(ledger.record_batch(&entries).expect("record"), 5);

        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("compute report");
        assert_eq!(report.total_cards, 5);
        assert_close(report.parent_group_hhi, 0.2);
        assert_eq!(report.drift_alerts.len(), 1);
        let alert = &report.drift_alerts[0];
        assert_eq!(alert.kind, DriftAlertKind::HighTalkShare);
        assert_close(alert.observed, 1.0);
        assert_close(alert.threshold, 0.20);
        assert!(alert.detail.contains("talk_or_reaction"));
    }

    #[test]
    fn report_detects_conglomerate_dominance_and_rumor_surge() {
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let mut specs = Vec::new();
        for idx in 0..4u64 {
            let mut spec = CardSpec::new(
                300 + idx,
                "IN",
                WEEK_START + 500 + idx as i64,
                &["megacorp"],
            );
            spec.s_obj = 5.0;
            spec.rumor_capped = idx < 3;
            if spec.rumor_capped {
                spec.badge = VerificationTier::UnverifiedClaim;
            }
            specs.push(RecordSpec {
                edition_id: 9,
                action_class: ActionClass::Enacted,
                wire_collapsed_count: idx as u32,
                card: spec,
            });
        }
        assert_eq!(record_specs(&mut ledger, &specs), 4);

        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("compute report");
        assert_eq!(report.total_cards, 4);
        assert_close(report.rumor_cap_rate, 0.75);
        assert_close(report.parent_group_hhi, 1.0);
        assert_eq!(
            report.top_parent_groups[0].parent_group,
            "megacorp".to_string()
        );
        assert_eq!(report.top_parent_groups[0].appearances, 4);

        let kinds: Vec<DriftAlertKind> =
            report.drift_alerts.iter().map(|alert| alert.kind).collect();
        assert_eq!(
            kinds,
            vec![
                DriftAlertKind::SingleGroupDominance,
                DriftAlertKind::HighParentGroupHhi,
                DriftAlertKind::ElevatedRumorCapRate,
            ]
        );
        assert_close(report.drift_alerts[0].observed, 1.0);
        assert_close(report.drift_alerts[0].threshold, 0.35);
        assert_close(report.drift_alerts[1].observed, 1.0);
        assert_close(report.drift_alerts[1].threshold, 0.25);
        assert_close(report.drift_alerts[2].observed, 0.75);
        assert_close(report.drift_alerts[2].threshold, 0.25);
    }

    #[test]
    fn recording_same_edition_and_story_is_idempotent_and_replaces_row() {
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let mut spec = CardSpec::new(400, "IN", WEEK_START + 10, &["grp_one", "grp_one"]);
        spec.s_obj = 7.0;
        let first = card(spec);
        let entry = AuditEntry {
            edition_id: 12,
            action_class: ActionClass::Enacted,
            wire_collapsed_count: 2,
            card: &first,
        };
        ledger.record(&entry).expect("record first");
        ledger.record(&entry).expect("record duplicate");

        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("report after duplicate");
        assert_eq!(report.total_cards, 1);
        assert_eq!(report.total_wire_collapsed, 2);
        assert_close(report.mean_s_obj, 7.0);
        assert_eq!(report.top_parent_groups[0].parent_group, "grp_one");
        assert_eq!(report.top_parent_groups[0].appearances, 1);

        spec.s_obj = 9.0;
        let updated = card(spec);
        let updated_entry = AuditEntry {
            edition_id: 12,
            action_class: ActionClass::Enacted,
            wire_collapsed_count: 6,
            card: &updated,
        };
        assert_eq!(
            ledger
                .record_batch(&[updated_entry])
                .expect("replace batch"),
            1
        );
        assert_eq!(ledger.record_batch(&[]).expect("empty batch"), 0);
        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("report after replace");
        assert_eq!(report.total_cards, 1);
        assert_eq!(report.total_wire_collapsed, 6);
        assert_close(report.mean_s_obj, 9.0);
    }

    #[test]
    fn persistent_file_round_trips_and_exports_readable_parquet() {
        let db_path = temp_path("persist", "duckdb");
        let parquet_path = temp_path("export", "parquet");
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&parquet_path);

        {
            let mut ledger = DriftAuditLedger::open_file(&db_path).expect("open file ledger");
            let specs = [
                RecordSpec {
                    edition_id: 20,
                    action_class: ActionClass::Enacted,
                    wire_collapsed_count: 2,
                    card: {
                        let mut spec = CardSpec::new(501, "IN", WEEK_START + 100, &["grp_a"]);
                        spec.s_obj = 7.0;
                        spec
                    },
                },
                RecordSpec {
                    edition_id: 20,
                    action_class: ActionClass::FormalProposal,
                    wire_collapsed_count: 1,
                    card: {
                        let mut spec = CardSpec::new(502, "SEA-ID", WEEK_START + 200, &["grp_b"]);
                        spec.badge = VerificationTier::Developing;
                        spec
                    },
                },
                RecordSpec {
                    edition_id: 21,
                    action_class: ActionClass::Enacted,
                    wire_collapsed_count: 2,
                    card: CardSpec::new(503, "IN-AS", WEEK_START + 300, &["grp_c"]),
                },
                RecordSpec {
                    edition_id: 19,
                    action_class: ActionClass::TalkOrReaction,
                    wire_collapsed_count: 9,
                    card: CardSpec::new(499, "IN", WEEK_START - 50, &["grp_old"]),
                },
            ];
            assert_eq!(record_specs(&mut ledger, &specs), 4);
        }

        let reopened = DriftAuditLedger::open_file(&db_path).expect("reopen file ledger");
        let report = reopened
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("reopened report");
        assert_eq!(report.total_cards, 3);
        assert_eq!(report.total_wire_collapsed, 5);
        assert_close(report.mean_s_obj, (7.0 + 6.0 + 6.0) / 3.0);

        let exported = reopened
            .export_window_parquet(WEEK_START, WEEK_END, &parquet_path)
            .expect("export parquet");
        assert_eq!(exported, 3);
        let metadata = std::fs::metadata(&parquet_path).expect("parquet metadata");
        assert!(metadata.len() > 0, "parquet export must be non-empty");

        let parquet_str = parquet_path.to_str().expect("utf8 parquet path");
        let reader = Connection::open_in_memory().expect("open duckdb reader");
        let mut count_stmt = reader
            .prepare(&format!(
                "SELECT COUNT(*)::BIGINT FROM read_parquet('{parquet_str}')"
            ))
            .expect("prepare parquet count");
        let count: i64 = count_stmt
            .query_row([], |row| row.get(0))
            .expect("query parquet count");
        assert_eq!(count, 3);

        let mut wire_stmt = reader
            .prepare(&format!(
                "SELECT COALESCE(SUM(wire_collapsed_count), 0)::BIGINT \
                 FROM read_parquet('{parquet_str}')"
            ))
            .expect("prepare parquet wire sum");
        let wire_sum: i64 = wire_stmt
            .query_row([], |row| row.get(0))
            .expect("query parquet wire sum");
        assert_eq!(wire_sum, 5);

        let invalid_quote =
            reopened.export_window_parquet(WEEK_START, WEEK_END, Path::new("bad'path.parquet"));
        assert!(matches!(invalid_quote, Err(AuditError::InvalidPath(_))));

        let invalid_nul =
            reopened.export_window_parquet(WEEK_START, WEEK_END, Path::new("bad\0path.parquet"));
        assert!(matches!(invalid_nul, Err(AuditError::InvalidPath(_))));

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&parquet_path);
    }

    #[test]
    fn weekly_drift_report_round_trips_through_serde_json() {
        let mut ledger = DriftAuditLedger::open_in_memory().expect("open memory ledger");
        let mut specs = Vec::new();
        for idx in 0..3u64 {
            let mut spec = CardSpec::new(
                600 + idx,
                if idx == 1 { "SEA-ID" } else { "IN" },
                WEEK_START + 100 + idx as i64,
                &["grp_shared"],
            );
            spec.d_frame = 0.35;
            spec.rumor_capped = idx == 0;
            specs.push(RecordSpec {
                edition_id: 30,
                action_class: ActionClass::TalkOrReaction,
                wire_collapsed_count: 1,
                card: spec,
            });
        }
        record_specs(&mut ledger, &specs);
        let report = ledger
            .compute_weekly_report(WEEK_START, WEEK_END, &AuditDriftThresholds::default())
            .expect("compute report");
        assert!(!report.drift_alerts.is_empty());

        let json = DriftAuditLedger::report_to_json(&report).expect("serialize report");
        let back: WeeklyDriftReport = serde_json::from_str(&json).expect("deserialize report");
        assert_eq!(back, report);
        assert_eq!(
            report_to_json(&report).expect("free serialize report"),
            json
        );
        assert!(json.contains("high_talk_share"));
        assert!(json.contains("parent_group_hhi"));
    }
}
