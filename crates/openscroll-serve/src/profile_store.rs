//! Milestone 3 Lane 2: Durable 128-byte `UserProfileBin` stores.
//!
//! `LmdbProfileStore` uses `heed` (LMDB) for zero-copy `mmap` page-cache reads with
//! lock-free MVCC concurrent readers across every Axum worker thread:
//! `10,000,000 users × 128 bytes = 1.28 GB`.
//!
//! All mutations stay strictly inside a single user's private record (`∇_global = 0`).

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::RwLock;

use heed::byteorder::BigEndian;
use heed::types::{Bytes, U64};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions};
use openscroll_core::ranking::{USER_PROFILE_BIN_BYTES, UserProfileBin};

/// Default LMDB map size for dev/CLI runs (256 MiB; configurable up to multi-GB).
pub const DEFAULT_LMDB_MAP_SIZE_BYTES: usize = 256 * 1024 * 1024;
/// Default LMDB maximum concurrent reader slots.
pub const DEFAULT_LMDB_MAX_READERS: u32 = 1024;

type ProfilesDb = Database<'static, U64<BigEndian>, Bytes>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileStoreError {
    Io(String),
    EnvOpen(String),
    Transaction(String),
    CorruptRecord { user_id: u64, actual_len: usize },
}

impl fmt::Display for ProfileStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "profile store I/O failed: {msg}"),
            Self::EnvOpen(msg) => write!(f, "profile store open failed: {msg}"),
            Self::Transaction(msg) => write!(f, "profile store transaction failed: {msg}"),
            Self::CorruptRecord {
                user_id,
                actual_len,
            } => write!(
                f,
                "profile record for user {user_id} has {actual_len} bytes (expected {USER_PROFILE_BIN_BYTES})"
            ),
        }
    }
}

impl std::error::Error for ProfileStoreError {}

impl From<std::io::Error> for ProfileStoreError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Private per-user 128-byte profile storage (`∇_global = 0` enforced by key isolation).
pub trait UserProfileStore: Send + Sync {
    fn get(&self, user_id: u64) -> Result<Option<UserProfileBin>, ProfileStoreError>;

    fn put(&self, profile: &UserProfileBin) -> Result<(), ProfileStoreError>;

    /// Atomic read-modify-write inside one write transaction so concurrent feedback calls
    /// for the same user never lose updates.
    fn update_or_create(
        &self,
        user_id: u64,
        f: &mut dyn FnMut(&mut UserProfileBin),
    ) -> Result<UserProfileBin, ProfileStoreError>;

    fn delete(&self, user_id: u64) -> Result<bool, ProfileStoreError>;

    fn count(&self) -> Result<u64, ProfileStoreError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmdbProfileConfig {
    pub map_size_bytes: usize,
    pub max_readers: u32,
}

impl Default for LmdbProfileConfig {
    fn default() -> Self {
        Self {
            map_size_bytes: DEFAULT_LMDB_MAP_SIZE_BYTES,
            max_readers: DEFAULT_LMDB_MAX_READERS,
        }
    }
}

/// LMDB-backed profile store: zero-copy `mmap` reads, single-writer MVCC transactions.
pub struct LmdbProfileStore {
    env: Env,
    db: ProfilesDb,
}

impl LmdbProfileStore {
    pub fn open(
        dir: impl AsRef<Path>,
        config: LmdbProfileConfig,
    ) -> Result<Self, ProfileStoreError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;

        // SAFETY: LMDB memory-maps the data file, so callers must never modify the file
        // outside LMDB and must keep the environment alive while any transaction/borrowed
        // value exists. `heed` additionally serializes environment opens per canonical path
        // within this process, and our `LmdbProfileStore` exclusively owns this `Env` and
        // drops all transactions before returning. All reads/writes below go through this
        // store's LMDB API (no external file mutations), and LMDB's own lock file coordinates
        // any cross-process access. The configured directory must live on a local filesystem
        // (never a network share), per LMDB's requirements.
        let env = unsafe {
            EnvOpenOptions::new()
                .map_size(config.map_size_bytes)
                .max_readers(config.max_readers)
                .open(dir)
        }
        .map_err(|err| ProfileStoreError::EnvOpen(err.to_string()))?;

        let wtxn = env
            .write_txn()
            .map_err(|err| ProfileStoreError::Transaction(err.to_string()))?;
        let committed: Result<CommitOrAbort<ProfilesDb, ()>, heed::Error> = env
            .create_databases_and_commit(wtxn, |dbo, wtxn| {
                let db = dbo.create_database::<U64<BigEndian>, Bytes>(wtxn, None)?;
                Ok(CommitOrAbort::Commit(db))
            });
        let db = committed
            .map_err(|err| ProfileStoreError::Transaction(err.to_string()))?
            .unwrap_commit();

        Ok(Self { env, db })
    }

    #[inline]
    fn tx_err(err: heed::Error) -> ProfileStoreError {
        ProfileStoreError::Transaction(err.to_string())
    }
}

impl UserProfileStore for LmdbProfileStore {
    fn get(&self, user_id: u64) -> Result<Option<UserProfileBin>, ProfileStoreError> {
        let rtxn = self.env.read_txn().map_err(Self::tx_err)?;
        let Some(raw) = self.db.get(&rtxn, &user_id).map_err(Self::tx_err)? else {
            return Ok(None);
        };
        let profile = UserProfileBin::from_slice(raw).ok_or(ProfileStoreError::CorruptRecord {
            user_id,
            actual_len: raw.len(),
        })?;
        Ok(Some(profile))
    }

    fn put(&self, profile: &UserProfileBin) -> Result<(), ProfileStoreError> {
        let mut wtxn = self.env.write_txn().map_err(Self::tx_err)?;
        let bytes = profile.to_le_bytes();
        self.db
            .put(&mut wtxn, &profile.user_id, &bytes[..])
            .map_err(Self::tx_err)?;
        wtxn.commit().map_err(Self::tx_err)?;
        Ok(())
    }

    fn update_or_create(
        &self,
        user_id: u64,
        f: &mut dyn FnMut(&mut UserProfileBin),
    ) -> Result<UserProfileBin, ProfileStoreError> {
        let mut wtxn = self.env.write_txn().map_err(Self::tx_err)?;
        let mut profile = match self.db.get(&wtxn, &user_id).map_err(Self::tx_err)? {
            Some(raw) => {
                UserProfileBin::from_slice(raw).ok_or(ProfileStoreError::CorruptRecord {
                    user_id,
                    actual_len: raw.len(),
                })?
            }
            None => UserProfileBin {
                user_id,
                ..UserProfileBin::default()
            },
        };
        f(&mut profile);
        profile.user_id = user_id;
        let bytes = profile.to_le_bytes();
        self.db
            .put(&mut wtxn, &user_id, &bytes[..])
            .map_err(Self::tx_err)?;
        wtxn.commit().map_err(Self::tx_err)?;
        Ok(profile)
    }

    fn delete(&self, user_id: u64) -> Result<bool, ProfileStoreError> {
        let mut wtxn = self.env.write_txn().map_err(Self::tx_err)?;
        let removed = self
            .db
            .delete(&mut wtxn, &user_id)
            .map_err(Self::tx_err)?;
        wtxn.commit().map_err(Self::tx_err)?;
        Ok(removed)
    }

    fn count(&self) -> Result<u64, ProfileStoreError> {
        let rtxn = self.env.read_txn().map_err(Self::tx_err)?;
        self.db.len(&rtxn).map_err(Self::tx_err)
    }
}

/// Lock-guarded in-memory store for ephemeral/demo mode when `--profile-db` is not set.
#[derive(Default)]
pub struct InMemoryProfileStore {
    profiles: RwLock<HashMap<u64, UserProfileBin>>,
}

impl InMemoryProfileStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_err() -> ProfileStoreError {
        ProfileStoreError::Transaction("in-memory profile lock poisoned".to_string())
    }
}

impl UserProfileStore for InMemoryProfileStore {
    fn get(&self, user_id: u64) -> Result<Option<UserProfileBin>, ProfileStoreError> {
        let map = self.profiles.read().map_err(|_| Self::lock_err())?;
        Ok(map.get(&user_id).copied())
    }

    fn put(&self, profile: &UserProfileBin) -> Result<(), ProfileStoreError> {
        let mut map = self.profiles.write().map_err(|_| Self::lock_err())?;
        map.insert(profile.user_id, *profile);
        Ok(())
    }

    fn update_or_create(
        &self,
        user_id: u64,
        f: &mut dyn FnMut(&mut UserProfileBin),
    ) -> Result<UserProfileBin, ProfileStoreError> {
        let mut map = self.profiles.write().map_err(|_| Self::lock_err())?;
        let entry = map.entry(user_id).or_insert(UserProfileBin {
            user_id,
            ..UserProfileBin::default()
        });
        f(entry);
        entry.user_id = user_id;
        Ok(*entry)
    }

    fn delete(&self, user_id: u64) -> Result<bool, ProfileStoreError> {
        let mut map = self.profiles.write().map_err(|_| Self::lock_err())?;
        Ok(map.remove(&user_id).is_some())
    }

    fn count(&self) -> Result<u64, ProfileStoreError> {
        let map = self.profiles.read().map_err(|_| Self::lock_err())?;
        Ok(map.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_profile_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "openscroll-profile-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn test_config() -> LmdbProfileConfig {
        LmdbProfileConfig {
            map_size_bytes: 4 * 1024 * 1024,
            max_readers: 64,
        }
    }

    fn sample_profile(user_id: u64) -> UserProfileBin {
        let mut profile = UserProfileBin {
            user_id,
            zoom_masks: [1, 2, 3, 4, 5],
            persona_id: 7,
            lang_id: 11,
            ..UserProfileBin::default()
        };
        profile.apply_private_feedback(2, 45, true);
        profile.apply_private_feedback(9, -150, false);
        profile.apply_source_nudge(3, 35);
        profile
    }

    fn assert_store_semantics(store: &dyn UserProfileStore) {
        assert_eq!(store.count().expect("empty count"), 0);
        assert_eq!(store.get(42).expect("missing get"), None);

        let updated = store
            .update_or_create(42, &mut |profile| {
                profile.apply_private_feedback(1, 20, true);
                profile.apply_source_nudge(0, -15);
            })
            .expect("create update");
        assert_eq!(updated.user_id, 42);
        assert_eq!(updated.topic_mults_q100[1], 120);
        assert_eq!(updated.source_nudges_q100[0], -15);
        assert_eq!(store.get(42).expect("get after create"), Some(updated));
        assert_eq!(store.count().expect("count one"), 1);

        let second = store
            .update_or_create(42, &mut |profile| {
                profile.apply_private_feedback(1, 30, true);
            })
            .expect("update existing");
        assert_eq!(second.topic_mults_q100[1], 150);
        assert_eq!(store.count().expect("count still one"), 1);

        let explicit = sample_profile(77);
        store.put(&explicit).expect("put");
        assert_eq!(store.get(77).expect("get explicit"), Some(explicit));
        assert_eq!(store.count().expect("count two"), 2);

        assert!(store.delete(42).expect("delete existing"));
        assert!(!store.delete(42).expect("delete missing"));
        assert_eq!(store.get(42).expect("get deleted"), None);
        assert_eq!(store.count().expect("count one after delete"), 1);
    }

    #[test]
    fn lmdb_persists_across_close_and_reopen() {
        let dir = temp_profile_dir("persist");
        {
            let store = LmdbProfileStore::open(&dir, test_config()).expect("open store");
            assert_store_semantics(&store);
        }
        {
            let store = LmdbProfileStore::open(&dir, test_config()).expect("reopen store");
            let persisted = store.get(77).expect("get after reopen").expect("record exists");
            assert_eq!(persisted, sample_profile(77));
            assert_eq!(store.count().expect("count after reopen"), 1);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lmdb_get_is_zero_copy_and_rejects_corrupt_lengths() {
        let dir = temp_profile_dir("corrupt");
        let store = LmdbProfileStore::open(&dir, test_config()).expect("open store");
        let profile = sample_profile(9);
        store.put(&profile).expect("put");
        let fetched = store.get(9).expect("get").expect("present");
        assert_eq!(fetched.to_le_bytes(), profile.to_le_bytes());

        // Insert a malformed 7-byte record directly through the store's private LMDB handle.
        let mut wtxn = store.env.write_txn().expect("write txn");
        store
            .db
            .put(&mut wtxn, &123u64, &[0xAA; 7][..])
            .expect("raw put");
        wtxn.commit().expect("commit raw");

        assert_eq!(
            store.get(123),
            Err(ProfileStoreError::CorruptRecord {
                user_id: 123,
                actual_len: 7,
            })
        );
        assert_eq!(
            store.update_or_create(123, &mut |_| {}),
            Err(ProfileStoreError::CorruptRecord {
                user_id: 123,
                actual_len: 7,
            })
        );
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lmdb_update_or_create_is_atomic_under_concurrent_writers() {
        let dir = temp_profile_dir("concurrent");
        let store = Arc::new(LmdbProfileStore::open(&dir, test_config()).expect("open store"));
        let threads = 8usize;
        let increments = 10i16;
        let barrier = Arc::new(Barrier::new(threads));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..increments {
                    store
                        .update_or_create(555, &mut |profile| {
                            profile.apply_private_feedback(5, 1, true);
                        })
                        .expect("concurrent update");
                }
            }));
        }
        for handle in handles {
            handle.join().expect("thread join");
        }

        let final_profile = store.get(555).expect("get").expect("exists");
        let expected = u8::try_from(100 + threads * usize::from(increments as u16))
            .expect("expected mult fits u8");
        assert_eq!(final_profile.topic_mults_q100[5], expected);
        assert_eq!(store.count().expect("count"), 1);
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_memory_store_matches_lmdb_semantics() {
        let memory = InMemoryProfileStore::new();
        assert_store_semantics(&memory);

        let dir = temp_profile_dir("parity");
        let lmdb = LmdbProfileStore::open(&dir, test_config()).expect("open store");
        assert_store_semantics(&lmdb);

        let mem_updated = memory
            .update_or_create(7, &mut |profile| {
                profile.apply_source_nudge(11, 95);
                profile.apply_private_feedback(63, -500, true);
            })
            .expect("mem update");
        let lmdb_updated = lmdb
            .update_or_create(7, &mut |profile| {
                profile.apply_source_nudge(11, 95);
                profile.apply_private_feedback(63, -500, true);
            })
            .expect("lmdb update");
        assert_eq!(mem_updated, lmdb_updated);
        assert_eq!(mem_updated.source_nudges_q100[11], 80);
        assert_eq!(mem_updated.topic_mults_q100[63], 30);
        drop(lmdb);
        let _ = fs::remove_dir_all(&dir);
    }
}
