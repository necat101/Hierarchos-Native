//! A one-slot, content-keyed session cache.
//!
//! The Android application runs many jobs in one process, and each job used to
//! parse the same tokenizer again. This cache keeps at most one parsed value,
//! keyed by the exact bytes that produced it. It is deliberately not a general
//! map: the capacity is one entry, so retention cannot grow with the number of
//! distinct assets a process has seen.
//!
//! Lifecycle contract:
//!
//! * A hit returns the same `Arc<T>` that is held by the cache; a caller that
//!   outlives an eviction keeps that value alive until its own `Arc` drops.
//! * A miss replaces the entry only after a successful build. A failed build
//!   clears the slot, so a damaged asset cannot leave an older value serving
//!   under its key.
//! * `invalidate` releases the retained value immediately. The caller decides
//!   when a session, model unload or application teardown means "forget this".
//! * Synchronization is one mutex, held across the build. The Android job layer
//!   already serializes jobs, so this adds no contention to ordinary inference
//!   and guarantees one build for concurrent requests with the same key.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct Entry<T> {
    key: [u8; 32],
    value: Arc<T>,
    metric: u32,
}

/// The result of a cache lookup.
#[derive(Debug)]
pub struct CacheLookup<T> {
    pub value: Arc<T>,
    pub metric: u32,
    pub hit: bool,
}

/// One parsed value per process, keyed by the digest of its source bytes.
pub struct SessionCache<T> {
    slot: Mutex<Option<Entry<T>>>,
    builds: AtomicU64,
    hits: AtomicU64,
}

impl<T> SessionCache<T> {
    pub const fn new() -> Self {
        Self {
            slot: Mutex::new(None),
            builds: AtomicU64::new(0),
            hits: AtomicU64::new(0),
        }
    }

    /// Fixed capacity. Exposed so callers and tests can state the bound.
    pub const fn capacity(&self) -> usize {
        1
    }

    /// Return the cached value for `key`, or build it once.
    ///
    /// `metric` is computed only on a build. It is the model-independent value
    /// the caller wants beside the cached object (for the tokenizer, the largest
    /// vocabulary ID).
    pub fn lookup_or_build<E>(
        &self,
        key: [u8; 32],
        metric: impl FnOnce(&T) -> u32,
        build: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<CacheLookup<T>, E> {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = slot.as_ref() {
            if entry.key == key {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(CacheLookup {
                    value: Arc::clone(&entry.value),
                    metric: entry.metric,
                    hit: true,
                });
            }
        }
        match build() {
            Ok(value) => {
                let metric = metric(&value);
                let shared = Arc::new(value);
                *slot = Some(Entry {
                    key,
                    value: Arc::clone(&shared),
                    metric,
                });
                self.builds.fetch_add(1, Ordering::Relaxed);
                Ok(CacheLookup {
                    value: shared,
                    metric,
                    hit: false,
                })
            }
            Err(error) => {
                // A failed build must not leave an older value serving.
                *slot = None;
                Err(error)
            }
        }
    }

    /// Drop the retained value. Returns whether an entry was present.
    pub fn invalidate(&self) -> bool {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .is_some()
    }

    pub fn is_populated(&self) -> bool {
        self.slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// `(builds, hits)` since process start.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.builds.load(Ordering::Relaxed),
            self.hits.load(Ordering::Relaxed),
        )
    }
}

impl<T> Default for SessionCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn key(byte: u8) -> [u8; 32] {
        [byte; 32]
    }

    #[test]
    fn capacity_is_one() {
        let cache = SessionCache::<u32>::new();
        assert_eq!(cache.capacity(), 1);
        assert!(!cache.is_populated());
    }

    #[test]
    fn same_key_builds_once_and_returns_the_same_allocation() {
        let cache = SessionCache::<u32>::new();
        let builds = AtomicUsize::new(0);
        let build = || {
            builds.fetch_add(1, AtomicOrdering::SeqCst);
            Ok::<u32, ()>(7)
        };
        let first = cache.lookup_or_build(key(1), |_| 9, build).unwrap();
        let second = cache.lookup_or_build(key(1), |_| 9, build).unwrap();
        assert_eq!(builds.load(AtomicOrdering::SeqCst), 1);
        assert!(!first.hit && second.hit);
        assert!(Arc::ptr_eq(&first.value, &second.value));
        assert_eq!(second.metric, 9);
        assert_eq!(cache.stats(), (1, 1));
    }

    #[test]
    fn a_different_key_replaces_the_only_entry() {
        let cache = SessionCache::<String>::new();
        let first = cache
            .lookup_or_build(key(1), |_| 0, || Ok::<_, ()>("one".into()))
            .unwrap();
        let second = cache
            .lookup_or_build(key(2), |_| 0, || Ok::<_, ()>("two".into()))
            .unwrap();
        assert!(!second.hit);
        assert_eq!(&*second.value, "two");
        // The caller's Arc still owns the old value; the cache dropped its own.
        assert_eq!(&*first.value, "one");
        assert_eq!(Arc::strong_count(&first.value), 1);
        assert_eq!(cache.stats(), (2, 0));
    }

    #[test]
    fn a_failed_build_clears_the_slot() {
        let cache = SessionCache::<u32>::new();
        cache
            .lookup_or_build(key(1), |_| 3, || Ok::<_, &'static str>(5))
            .unwrap();
        let failed = cache.lookup_or_build(key(2), |_| 0, || Err::<u32, _>("bad"));
        assert_eq!(failed.unwrap_err(), "bad");
        assert!(!cache.is_populated());
        // The old key must not be served after the failure either.
        let rebuilt = cache
            .lookup_or_build(key(1), |_| 3, || Ok::<_, &'static str>(6))
            .unwrap();
        assert!(!rebuilt.hit);
        assert_eq!(*rebuilt.value, 6);
    }

    #[test]
    fn invalidate_forces_a_rebuild() {
        let cache = SessionCache::<u32>::new();
        cache
            .lookup_or_build(key(1), |_| 0, || Ok::<_, ()>(1))
            .unwrap();
        assert!(cache.invalidate());
        assert!(!cache.invalidate());
        assert!(!cache.is_populated());
        let rebuilt = cache
            .lookup_or_build(key(1), |_| 0, || Ok::<_, ()>(2))
            .unwrap();
        assert!(!rebuilt.hit);
        assert_eq!(*rebuilt.value, 2);
    }

    #[test]
    fn concurrent_requests_with_one_key_build_once() {
        let cache = SessionCache::<u32>::new();
        let builds = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        cache
                            .lookup_or_build(key(9), |_| 0, || {
                                builds.fetch_add(1, AtomicOrdering::SeqCst);
                                Ok::<u32, ()>(42)
                            })
                            .unwrap()
                            .value
                    })
                })
                .collect();
            let values: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            for value in &values[1..] {
                assert!(Arc::ptr_eq(&values[0], value));
            }
        });
        assert_eq!(builds.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(cache.stats(), (1, 7));
    }
}
