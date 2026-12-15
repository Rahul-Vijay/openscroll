//! Strongly-typed public registry loaders and ownership-collapse engine.
//!
//! Loads `registries/sources.yaml` and `registries/ownership_graph.json` with strict
//! validation so the rest of the pipeline never operates on malformed registries.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::scoring::OutletType;

/// Errors returned while loading, validating, or querying registries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// Reading a registry file from disk failed.
    Io(String),
    /// The source registry YAML was malformed.
    InvalidYaml(String),
    /// The ownership graph JSON was malformed.
    InvalidJson(String),
    /// A registry file declared `version: 0`.
    VersionZero,
    /// Two sources share the same `id`.
    DuplicateSourceId(String),
    /// A required source field was empty or whitespace-only.
    BlankField {
        /// Source identifier (may itself be empty when the `id` field is blank).
        source_id: String,
        /// Name of the offending field.
        field: &'static str,
    },
    /// A source `rss_url` did not start with `http://` or `https://`.
    InvalidRssUrl {
        /// Source identifier.
        source_id: String,
        /// Offending URL value.
        url: String,
    },
    /// A region in `region_vetted_counts` declared a zero outlet count.
    ZeroRegionVettedCount(String),
    /// A parent group had a blank `camp_cluster`.
    BlankCampCluster(String),
    /// An outlet type had a non-finite or non-positive bonus.
    InvalidOutletBonus(String),
    /// A source or ownership lookup referenced an unknown parent group.
    UnknownParentGroup(String),
    /// A source referenced an unknown region.
    UnknownRegion(String),
    /// A collapse lookup referenced an unknown source identifier.
    UnknownSource(String),
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(f, "failed to read registry file: {message}"),
            Self::InvalidYaml(message) => write!(f, "invalid source registry YAML: {message}"),
            Self::InvalidJson(message) => write!(f, "invalid ownership graph JSON: {message}"),
            Self::VersionZero => f.write_str("registry version must be greater than zero"),
            Self::DuplicateSourceId(id) => write!(f, "duplicate source id: {id}"),
            Self::BlankField { source_id, field } => {
                write!(f, "source '{source_id}' has blank field '{field}'")
            }
            Self::InvalidRssUrl { source_id, url } => {
                write!(f, "source '{source_id}' has unsupported RSS URL: {url}")
            }
            Self::ZeroRegionVettedCount(region) => {
                write!(f, "region '{region}' has a zero vetted outlet count")
            }
            Self::BlankCampCluster(group) => {
                write!(f, "parent group '{group}' has a blank camp_cluster")
            }
            Self::InvalidOutletBonus(kind) => {
                write!(f, "outlet type '{kind}' has a non-finite or non-positive bonus")
            }
            Self::UnknownParentGroup(group) => write!(f, "unknown parent group: {group}"),
            Self::UnknownRegion(region) => write!(f, "unknown region: {region}"),
            Self::UnknownSource(id) => write!(f, "unknown source id: {id}"),
        }
    }
}

impl std::error::Error for RegistryError {}

/// One vetted source entry from `sources.yaml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceEntry {
    pub id: String,
    pub name: String,
    pub parent_group: String,
    pub outlet_type: OutletType,
    pub region_id: String,
    pub lang: String,
    pub rss_url: String,
}

#[derive(Deserialize)]
struct SourceRegistryFile {
    version: u32,
    sources: Vec<SourceEntry>,
}

/// Validated source registry with an O(1) lookup index by source `id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRegistry {
    version: u32,
    sources: Vec<SourceEntry>,
    index: HashMap<String, usize>,
}

impl SourceRegistry {
    /// Parses and validates `sources.yaml` from a string.
    pub fn from_yaml_str(yaml: &str) -> Result<Self, RegistryError> {
        let file: SourceRegistryFile = serde_yaml_ng::from_str(yaml)
            .map_err(|err| RegistryError::InvalidYaml(err.to_string()))?;
        if file.version == 0 {
            return Err(RegistryError::VersionZero);
        }

        let mut index = HashMap::with_capacity(file.sources.len());
        for (idx, source) in file.sources.iter().enumerate() {
            if source.id.trim().is_empty() {
                return Err(RegistryError::BlankField {
                    source_id: source.id.clone(),
                    field: "id",
                });
            }
            for (field, value) in [
                ("name", source.name.as_str()),
                ("parent_group", source.parent_group.as_str()),
                ("region_id", source.region_id.as_str()),
                ("lang", source.lang.as_str()),
            ] {
                if value.trim().is_empty() {
                    return Err(RegistryError::BlankField {
                        source_id: source.id.clone(),
                        field,
                    });
                }
            }
            let valid_rss_url = source
                .rss_url
                .strip_prefix("https://")
                .or_else(|| source.rss_url.strip_prefix("http://"))
                .is_some_and(|rest| !rest.is_empty() && !rest.chars().any(char::is_whitespace));
            if !valid_rss_url {
                return Err(RegistryError::InvalidRssUrl {
                    source_id: source.id.clone(),
                    url: source.rss_url.clone(),
                });
            }
            if index.insert(source.id.clone(), idx).is_some() {
                return Err(RegistryError::DuplicateSourceId(source.id.clone()));
            }
        }

        Ok(Self {
            version: file.version,
            sources: file.sources,
            index,
        })
    }

    /// Reads, parses, and validates a `sources.yaml` file from disk.
    pub fn from_yaml_file(path: impl AsRef<Path>) -> Result<Self, RegistryError> {
        let contents = fs::read_to_string(path).map_err(|err| RegistryError::Io(err.to_string()))?;
        Self::from_yaml_str(&contents)
    }

    /// Registry schema version.
    #[inline]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Looks up a source by its exact `id` in O(1).
    #[inline]
    pub fn get(&self, id: &str) -> Option<&SourceEntry> {
        self.index.get(id).map(|&idx| &self.sources[idx])
    }

    /// All sources in registry declaration order.
    #[inline]
    pub fn sources(&self) -> &[SourceEntry] {
        &self.sources
    }

    /// All sources matching an exact `region_id`, in registry declaration order.
    pub fn sources_in_region(&self, region_id: &str) -> Vec<&SourceEntry> {
        self.sources
            .iter()
            .filter(|source| source.region_id == region_id)
            .collect()
    }

    /// All sources belonging to an exact `parent_group`, in registry declaration order.
    pub fn sources_in_parent_group(&self, parent_group: &str) -> Vec<&SourceEntry> {
        self.sources
            .iter()
            .filter(|source| source.parent_group == parent_group)
            .collect()
    }
}

/// Ownership metadata for one parent media group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentGroupInfo {
    pub camp_cluster: String,
    pub independent_org: bool,
}

/// Strongly-typed ownership graph matching `registries/ownership_graph.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OwnershipGraph {
    pub version: u32,
    pub description: String,
    pub region_vetted_counts: BTreeMap<String, u32>,
    pub outlet_type_bonus: BTreeMap<OutletType, f32>,
    pub parent_groups: BTreeMap<String, ParentGroupInfo>,
}

/// Result of collapsing sister outlets under shared parent groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollapsedCoverage {
    /// Unique parent groups in deterministic lexicographic order.
    pub parent_groups: Vec<String>,
    /// Highest-bonus outlet type per parent group, aligned with `parent_groups`.
    pub outlet_types: Vec<OutletType>,
    /// Fraction of unordered parent-group pairs sharing a `camp_cluster`, in `[0.0, 1.0]`.
    pub camp_correlation_rho: f32,
    /// Number of sister outlet entries collapsed into existing parent groups.
    pub collapsed_sister_count: usize,
}

impl OwnershipGraph {
    /// Parses and validates the ownership graph JSON from a string.
    pub fn from_json_str(json: &str) -> Result<Self, RegistryError> {
        let graph: Self =
            serde_json::from_str(json).map_err(|err| RegistryError::InvalidJson(err.to_string()))?;
        graph.validate()?;
        Ok(graph)
    }

    /// Reads, parses, and validates an ownership graph JSON file from disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, RegistryError> {
        let contents = fs::read_to_string(path).map_err(|err| RegistryError::Io(err.to_string()))?;
        Self::from_json_str(&contents)
    }

    fn validate(&self) -> Result<(), RegistryError> {
        if self.version == 0 {
            return Err(RegistryError::VersionZero);
        }
        for (region, &count) in &self.region_vetted_counts {
            if count == 0 {
                return Err(RegistryError::ZeroRegionVettedCount(region.clone()));
            }
        }
        for (group, info) in &self.parent_groups {
            if info.camp_cluster.trim().is_empty() {
                return Err(RegistryError::BlankCampCluster(group.clone()));
            }
        }
        for (&outlet_type, &bonus) in &self.outlet_type_bonus {
            if !bonus.is_finite() || bonus <= 0.0 {
                let kind = serde_json::to_value(outlet_type)
                    .ok()
                    .and_then(|value| value.as_str().map(str::to_owned))
                    .unwrap_or_else(|| format!("{outlet_type:?}"));
                return Err(RegistryError::InvalidOutletBonus(kind));
            }
        }
        Ok(())
    }

    /// Ensures every registered source references a known parent group and region.
    pub fn validate_sources(&self, registry: &SourceRegistry) -> Result<(), RegistryError> {
        for source in registry.sources() {
            if !self.parent_groups.contains_key(&source.parent_group) {
                return Err(RegistryError::UnknownParentGroup(source.parent_group.clone()));
            }
            if !self.region_vetted_counts.contains_key(&source.region_id) {
                return Err(RegistryError::UnknownRegion(source.region_id.clone()));
            }
        }
        Ok(())
    }

    #[inline]
    fn outlet_bonus(&self, outlet_type: OutletType) -> f32 {
        self.outlet_type_bonus
            .get(&outlet_type)
            .copied()
            .unwrap_or_else(|| outlet_type.weight_bonus())
    }

    /// Collapses sister outlets sharing a `parent_group` into a single voice.
    ///
    /// When multiple sister outlets cover the same story, the highest-bonus `OutletType`
    /// wins deterministically (ties break by `OutletType` ordering). Output vectors are
    /// ordered lexicographically by parent group.
    pub fn collapse_sources(
        &self,
        source_ids: &[&str],
        sources: &SourceRegistry,
    ) -> Result<CollapsedCoverage, RegistryError> {
        let mut by_group: BTreeMap<&str, OutletType> = BTreeMap::new();
        for &source_id in source_ids {
            let source = sources
                .get(source_id)
                .ok_or_else(|| RegistryError::UnknownSource(source_id.to_string()))?;
            let group = source.parent_group.as_str();
            if !self.parent_groups.contains_key(group) {
                return Err(RegistryError::UnknownParentGroup(source.parent_group.clone()));
            }

            match by_group.get(group).copied() {
                Some(existing) => {
                    let candidate_bonus = self.outlet_bonus(source.outlet_type);
                    let existing_bonus = self.outlet_bonus(existing);
                    let better = match candidate_bonus.total_cmp(&existing_bonus) {
                        Ordering::Greater => true,
                        Ordering::Equal => source.outlet_type < existing,
                        Ordering::Less => false,
                    };
                    if better {
                        by_group.insert(group, source.outlet_type);
                    }
                }
                None => {
                    by_group.insert(group, source.outlet_type);
                }
            }
        }

        let collapsed_sister_count = source_ids.len().saturating_sub(by_group.len());
        let parent_groups: Vec<String> = by_group.keys().map(|&g| g.to_owned()).collect();
        let outlet_types: Vec<OutletType> = by_group.values().copied().collect();
        let camp_correlation_rho = self.camp_correlation(&parent_groups);

        Ok(CollapsedCoverage {
            parent_groups,
            outlet_types,
            camp_correlation_rho,
            collapsed_sister_count,
        })
    }

    fn camp_correlation(&self, parent_groups: &[String]) -> f32 {
        let n = parent_groups.len();
        if n <= 1 {
            return 0.0;
        }
        let mut camp_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for group in parent_groups {
            if let Some(info) = self.parent_groups.get(group) {
                *camp_counts.entry(info.camp_cluster.as_str()).or_insert(0) += 1;
            }
        }
        let same_pairs: usize = camp_counts.values().map(|&count| count * (count - 1) / 2).sum();
        let total_pairs = n * (n - 1) / 2;
        if total_pairs == 0 {
            0.0
        } else {
            same_pairs as f32 / total_pairs as f32
        }
    }

    /// Looks up vetted outlet density for `region_id`, walking hierarchical parent regions
    /// (`IN-KA-MYS` -> `IN-KA` -> `IN`), then falling back to `WORLD` (or `3`).
    pub fn region_vetted_count(&self, region_id: &str) -> u32 {
        let mut current = region_id;
        loop {
            if let Some(&count) = self.region_vetted_counts.get(current) {
                return count;
            }
            match current.rsplit_once('-') {
                Some((parent, _)) => current = parent,
                None => break,
            }
        }
        self.region_vetted_counts.get("WORLD").copied().unwrap_or(3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCES_YAML: &str = include_str!("../../../registries/sources.yaml");
    const OWNERSHIP_JSON: &str = include_str!("../../../registries/ownership_graph.json");

    fn registry() -> SourceRegistry {
        SourceRegistry::from_yaml_str(SOURCES_YAML).expect("public source registry must load")
    }

    fn graph() -> OwnershipGraph {
        OwnershipGraph::from_json_str(OWNERSHIP_JSON).expect("public ownership graph must load")
    }

    #[test]
    fn loads_and_cross_validates_public_registries() {
        let reg = registry();
        let graph = graph();

        assert_eq!(reg.version(), 1);
        assert_eq!(reg.sources().len(), 10);
        assert_eq!(graph.version, 1);
        assert_eq!(graph.parent_groups.len(), 9);
        assert_eq!(graph.region_vetted_counts.len(), 9);
        assert_eq!(graph.outlet_type_bonus.len(), 8);
        graph.validate_sources(&reg).expect("public registries must agree");

        let hindu = reg.get("the_hindu_national").expect("source exists");
        assert_eq!(hindu.outlet_type, OutletType::NationalDaily);
        assert_eq!(hindu.parent_group, "grp_hindu");
        assert!(reg.get("missing_source").is_none());

        let blr = reg.sources_in_region("IN-KA-BLR");
        assert_eq!(blr.len(), 2);
        assert_eq!(blr[0].id, "deccan_herald_blr");
        assert_eq!(blr[1].id, "the_hindu_blr");

        let hindu_group = reg.sources_in_parent_group("grp_hindu");
        assert_eq!(hindu_group.len(), 2);
        assert_eq!(hindu_group[0].id, "the_hindu_national");
        assert_eq!(hindu_group[1].id, "the_hindu_blr");
    }

    #[test]
    fn collapses_sister_outlets_and_prefers_highest_bonus_type() {
        let reg = registry();
        let graph = graph();

        let collapsed = graph
            .collapse_sources(&["the_hindu_national", "the_hindu_blr"], &reg)
            .expect("collapse succeeds");
        assert_eq!(collapsed.parent_groups, vec!["grp_hindu"]);
        assert_eq!(collapsed.outlet_types, vec![OutletType::RegionalLocal]);
        assert_eq!(collapsed.collapsed_sister_count, 1);
        assert_eq!(collapsed.camp_correlation_rho, 0.0);

        // Input order must not affect the deterministic collapsed result.
        let reversed = graph
            .collapse_sources(&["the_hindu_blr", "the_hindu_national"], &reg)
            .expect("collapse succeeds");
        assert_eq!(reversed, collapsed);
    }

    #[test]
    fn computes_camp_correlation_pairs_exactly() {
        let reg = registry();
        let graph = graph();

        // Two distinct camp clusters -> rho = 0.0.
        let distinct = graph
            .collapse_sources(&["the_hindu_national", "indian_express_india"], &reg)
            .expect("collapse succeeds");
        assert_eq!(distinct.parent_groups.len(), 2);
        assert_eq!(distinct.camp_correlation_rho, 0.0);

        // Two parent groups in the same camp cluster -> rho = 1.0.
        let same_camp = graph
            .collapse_sources(&["rbi_press", "pib_india"], &reg)
            .expect("collapse succeeds");
        assert_eq!(same_camp.parent_groups, vec!["official_pib", "official_rbi"]);
        assert_eq!(same_camp.camp_correlation_rho, 1.0);

        // Three groups with one same-camp pair -> 1/3.
        let mixed = graph
            .collapse_sources(
                &["rbi_press", "pib_india", "the_hindu_national"],
                &reg,
            )
            .expect("collapse succeeds");
        assert_eq!(mixed.parent_groups.len(), 3);
        assert!((mixed.camp_correlation_rho - (1.0 / 3.0)).abs() < 1e-6);
        assert_eq!(mixed.collapsed_sister_count, 0);

        // Empty input yields an empty deterministic coverage.
        let empty = graph.collapse_sources(&[], &reg).expect("empty collapse");
        assert!(empty.parent_groups.is_empty());
        assert!(empty.outlet_types.is_empty());
        assert_eq!(empty.camp_correlation_rho, 0.0);
        assert_eq!(empty.collapsed_sister_count, 0);
    }

    #[test]
    fn hierarchical_region_density_falls_back_through_parents_to_world() {
        let graph = graph();

        assert_eq!(graph.region_vetted_count("IN-KA-BLR"), 8);
        assert_eq!(graph.region_vetted_count("IN-KA-MYS"), 24);
        assert_eq!(graph.region_vetted_count("SEA-MY-SBH"), 3);
        assert_eq!(graph.region_vetted_count("SEA-MY-JB"), 18);
        assert_eq!(graph.region_vetted_count("UNKNOWN"), 30);

        // Without a WORLD fallback, the hard minimum is 3.
        let minimal = OwnershipGraph::from_json_str(
            r#"{
                "version": 1,
                "description": "minimal",
                "region_vetted_counts": { "IN": 24 },
                "outlet_type_bonus": { "national_daily": 1.0 },
                "parent_groups": {
                    "grp_x": { "camp_cluster": "camp_x", "independent_org": true }
                }
            }"#,
        )
        .expect("minimal graph loads");
        assert_eq!(minimal.region_vetted_count("ZZ"), 3);
    }

    #[test]
    fn rejects_invalid_source_registry_inputs() {
        let valid = r#"
version: 1
sources:
  - id: a
    name: Source A
    parent_group: grp_a
    outlet_type: national_daily
    region_id: IN
    lang: en
    rss_url: https://example.com/rss
"#;
        assert_eq!(
            SourceRegistry::from_yaml_str(valid).expect("valid yaml").sources().len(),
            1
        );

        let version_zero = valid.replace("version: 1", "version: 0");
        assert_eq!(
            SourceRegistry::from_yaml_str(&version_zero).unwrap_err(),
            RegistryError::VersionZero
        );

        let duplicate = format!(
            "{valid}{}",
            "  - id: a\n    name: Source B\n    parent_group: grp_a\n    outlet_type: wire\n    region_id: IN\n    lang: en\n    rss_url: https://example.com/b\n"
        );
        assert_eq!(
            SourceRegistry::from_yaml_str(&duplicate).unwrap_err(),
            RegistryError::DuplicateSourceId("a".to_string())
        );

        let blank_id = valid.replace("id: a", "id: \"   \"");
        assert!(matches!(
            SourceRegistry::from_yaml_str(&blank_id).unwrap_err(),
            RegistryError::BlankField { field: "id", .. }
        ));

        let blank_name = valid.replace("name: Source A", "name: \"\"");
        assert!(matches!(
            SourceRegistry::from_yaml_str(&blank_name).unwrap_err(),
            RegistryError::BlankField { field: "name", .. }
        ));

        let bad_url = valid.replace("https://example.com/rss", "ftp://example.com/rss");
        assert!(matches!(
            SourceRegistry::from_yaml_str(&bad_url).unwrap_err(),
            RegistryError::InvalidRssUrl { .. }
        ));

        let empty_host_url = valid.replace("https://example.com/rss", "https://");
        assert!(matches!(
            SourceRegistry::from_yaml_str(&empty_host_url).unwrap_err(),
            RegistryError::InvalidRssUrl { .. }
        ));

        assert!(matches!(
            SourceRegistry::from_yaml_str("not: [valid").unwrap_err(),
            RegistryError::InvalidYaml(_)
        ));
    }

    #[test]
    fn rejects_invalid_ownership_graphs_and_cross_validation_errors() {
        let version_zero =
            OWNERSHIP_JSON.replacen("\"version\": 1", "\"version\": 0", 1);
        assert_eq!(
            OwnershipGraph::from_json_str(&version_zero).unwrap_err(),
            RegistryError::VersionZero
        );

        let zero_region = OWNERSHIP_JSON.replacen("\"IN\": 24", "\"IN\": 0", 1);
        assert_eq!(
            OwnershipGraph::from_json_str(&zero_region).unwrap_err(),
            RegistryError::ZeroRegionVettedCount("IN".to_string())
        );

        let blank_camp = OWNERSHIP_JSON.replacen("\"camp_cluster\": \"broadsheet_a\"", "\"camp_cluster\": \" \"", 1);
        assert_eq!(
            OwnershipGraph::from_json_str(&blank_camp).unwrap_err(),
            RegistryError::BlankCampCluster("grp_hindu".to_string())
        );

        let zero_bonus = OWNERSHIP_JSON.replacen("\"national_daily\": 1.00", "\"national_daily\": 0.0", 1);
        assert!(matches!(
            OwnershipGraph::from_json_str(&zero_bonus).unwrap_err(),
            RegistryError::InvalidOutletBonus(_)
        ));

        let negative_bonus = OWNERSHIP_JSON.replacen("\"national_tv\": 0.90", "\"national_tv\": -0.5", 1);
        assert!(matches!(
            OwnershipGraph::from_json_str(&negative_bonus).unwrap_err(),
            RegistryError::InvalidOutletBonus(_)
        ));

        let graph = graph();
        let missing_group = SourceRegistry::from_yaml_str(
            r#"
version: 1
sources:
  - id: a
    name: Source A
    parent_group: grp_missing
    outlet_type: national_daily
    region_id: IN
    lang: en
    rss_url: https://example.com/rss
"#,
        )
        .expect("source registry loads");
        assert_eq!(
            graph.validate_sources(&missing_group).unwrap_err(),
            RegistryError::UnknownParentGroup("grp_missing".to_string())
        );

        let missing_region = SourceRegistry::from_yaml_str(
            r#"
version: 1
sources:
  - id: a
    name: Source A
    parent_group: grp_hindu
    outlet_type: national_daily
    region_id: IN-ZZ
    lang: en
    rss_url: https://example.com/rss
"#,
        )
        .expect("source registry loads");
        assert_eq!(
            graph.validate_sources(&missing_region).unwrap_err(),
            RegistryError::UnknownRegion("IN-ZZ".to_string())
        );

        let registry = registry();
        assert_eq!(
            graph.collapse_sources(&["does_not_exist"], &registry).unwrap_err(),
            RegistryError::UnknownSource("does_not_exist".to_string())
        );
    }

    #[test]
    fn registry_errors_render_readable_messages() {
        assert_eq!(
            RegistryError::VersionZero.to_string(),
            "registry version must be greater than zero"
        );
        assert_eq!(
            RegistryError::DuplicateSourceId("dup".to_string()).to_string(),
            "duplicate source id: dup"
        );
        let err = RegistryError::UnknownSource("x".to_string());
        let boxed: Box<dyn std::error::Error> = Box::new(err);
        assert_eq!(boxed.to_string(), "unknown source id: x");
    }
}
