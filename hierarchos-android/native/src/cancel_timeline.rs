//! Narrow monotonic cancellation-timeline instrumentation for native jobs.
//!
//! All timestamps use `std::time::Instant` in the native clock domain. Java
//! records its own request-to-dispatch and request-to-terminal intervals with
//! `SystemClock.elapsedRealtime`; the two clock domains are reported separately
//! and are never subtracted from each other.
//!
//! Completion waits and resource retirement come from the shared Vulkan
//! completion-lifecycle observer (`hierarchos_vulkan::CompletionLifecycleEvent`),
//! which is delivered only while an observer is explicitly enabled. The
//! production build leaves it disabled, so the timeline reports the wait
//! attribution as `unavailable` instead of fabricating zeros. Every wait is
//! attributed to the actual route (`timeline`, `deferred` or `fence`) with its
//! submission/completion identity, start/end offsets, result and overlap with
//! the cancellation window. Overlapping intervals are merged before any wall
//! time total is reported.

use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::Instant;

const MAX_WAIT_EVENTS: usize = 16_384;
const MAX_RETIRE_EVENTS: usize = 2_048;
const RECENT_WAITS: usize = 24;
const RECENT_RETIRES: usize = 16;

#[derive(Clone, Copy)]
struct ObservedWait {
    route: &'static str,
    context: &'static str,
    submission: u64,
    semaphore: u64,
    started: Instant,
    finished: Instant,
    ok: bool,
}

#[derive(Clone, Copy)]
struct ObservedRetire {
    route: &'static str,
    items: usize,
    started: Instant,
    finished: Instant,
}

#[derive(Default)]
struct State {
    job: u64,
    job_start: Option<Instant>,
    observer_enabled_at_start: bool,
    cancel_request: Option<Instant>,
    native_observed: Option<Instant>,
    optimizer_boundary: Option<Instant>,
    publication_start: Option<Instant>,
    serialize_start: Option<Instant>,
    serialize_end: Option<Instant>,
    verify_start: Option<Instant>,
    verify_end: Option<Instant>,
    publication_end: Option<Instant>,
    terminal: Option<Instant>,
    waits: Vec<ObservedWait>,
    retires: Vec<ObservedRetire>,
    waits_dropped: u64,
    retires_dropped: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<R>(op: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(State::default);
    op(state)
}

pub(crate) fn begin_job(job: u64) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(State {
        job,
        job_start: Some(Instant::now()),
        observer_enabled_at_start: hierarchos_vulkan::completion_lifecycle_observer_enabled(),
        ..State::default()
    });
}

/// Shared completion-lifecycle observer. Events are associated with the job
/// that is active when they are delivered; the observer payload carries the
/// route, submission identity and monotonic timestamps.
pub(crate) fn completion_event(event: hierarchos_vulkan::CompletionLifecycleEvent) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return;
    };
    if state.job_start.is_none() {
        return;
    }
    match event {
        hierarchos_vulkan::CompletionLifecycleEvent::Wait(wait) => {
            if state.waits.len() >= MAX_WAIT_EVENTS {
                state.waits_dropped = state.waits_dropped.saturating_add(1);
                return;
            }
            state.waits.push(ObservedWait {
                route: wait.route,
                context: wait.context,
                submission: wait.submission,
                semaphore: wait.semaphore,
                started: wait.started,
                finished: wait.finished,
                ok: wait.ok,
            });
        }
        hierarchos_vulkan::CompletionLifecycleEvent::Retire(retire) => {
            if state.retires.len() >= MAX_RETIRE_EVENTS {
                state.retires_dropped = state.retires_dropped.saturating_add(1);
                return;
            }
            state.retires.push(ObservedRetire {
                route: retire.route,
                items: retire.items,
                started: retire.started,
                finished: retire.finished,
            });
        }
    }
}

/// Record the Java-originated stop dispatch reaching the native cancel entry
/// point. This is the first instant in the native clock domain.
pub(crate) fn request(job: u64) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return;
    };
    if state.job == job && state.cancel_request.is_none() {
        state.cancel_request = Some(Instant::now());
    }
}

pub(crate) fn observe() {
    with_state(|state| {
        if state.cancel_request.is_some() && state.native_observed.is_none() {
            state.native_observed = Some(Instant::now());
        }
    });
}

/// Publication and job-boundary stages reported by shared production code.
pub(crate) fn stage(name: &'static str) {
    with_state(|state| {
        if state.job_start.is_none() {
            return;
        }
        let now = Instant::now();
        let slot = match name {
            "optimizer.boundary" => &mut state.optimizer_boundary,
            "publication.start" => &mut state.publication_start,
            "publication.serialize_start" => &mut state.serialize_start,
            "publication.serialize_end" => &mut state.serialize_end,
            "publication.verify_start" => &mut state.verify_start,
            "publication.verify_end" => &mut state.verify_end,
            "publication.end" => &mut state.publication_end,
            _ => return,
        };
        if slot.is_none() {
            *slot = Some(now);
        }
    });
}

pub(crate) fn terminal() {
    with_state(|state| {
        if state.job_start.is_some() && state.terminal.is_none() {
            state.terminal = Some(Instant::now());
        }
    });
}

fn offset_ms(state: &State, at: Option<Instant>) -> Value {
    match (state.job_start, at) {
        (Some(start), Some(at)) => json!(at.saturating_duration_since(start).as_secs_f64() * 1000.0),
        _ => Value::Null,
    }
}

fn span_ms(from: Option<Instant>, to: Option<Instant>) -> Value {
    match (from, to) {
        (Some(from), Some(to)) if to >= from => {
            json!(to.duration_since(from).as_secs_f64() * 1000.0)
        }
        _ => Value::Null,
    }
}

fn span_between(a: Option<Instant>, b: Option<Instant>) -> Value {
    match (a, b) {
        (Some(first), Some(second)) if second >= first => {
            json!(second.duration_since(first).as_secs_f64() * 1000.0)
        }
        (Some(first), Some(second)) if first >= second => {
            json!(first.duration_since(second).as_secs_f64() * 1000.0)
        }
        _ => Value::Null,
    }
}

fn duration_ms(started: Instant, finished: Instant) -> f64 {
    finished.saturating_duration_since(started).as_secs_f64() * 1000.0
}

/// Union length in milliseconds of a set of intervals. Overlapping waits or
/// retirement passes are merged so their total is never reported as exclusive
/// wall time when it is not.
fn union_ms(intervals: &[(Instant, Instant)]) -> f64 {
    let mut sorted: Vec<(Instant, Instant)> = intervals
        .iter()
        .copied()
        .filter(|(start, end)| end > start)
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by_key(|(start, _)| *start);
    let mut total = 0.0;
    let (mut open_start, mut open_end) = sorted[0];
    for (start, end) in sorted.into_iter().skip(1) {
        if start <= open_end {
            if end > open_end {
                open_end = end;
            }
        } else {
            total += duration_ms(open_start, open_end);
            open_start = start;
            open_end = end;
        }
    }
    total += duration_ms(open_start, open_end);
    total
}

fn clipped(wait: &ObservedWait, start: Instant, end: Instant) -> Option<(Instant, Instant)> {
    let clipped_start = if wait.started > start {
        wait.started
    } else {
        start
    };
    let clipped_end = if wait.finished < end {
        wait.finished
    } else {
        end
    };
    (clipped_end > clipped_start).then_some((clipped_start, clipped_end))
}

fn route_summary(state: &State, route: &str, window: Option<(Instant, Instant)>) -> Value {
    let mut waits = 0usize;
    let mut failures = 0usize;
    let mut full = Vec::new();
    let mut clipped_intervals = Vec::new();
    for wait in &state.waits {
        if wait.route != route {
            continue;
        }
        waits += 1;
        if !wait.ok {
            failures += 1;
        }
        if wait.finished > wait.started {
            full.push((wait.started, wait.finished));
        }
        if let Some((start, end)) = window {
            if let Some(interval) = clipped(wait, start, end) {
                clipped_intervals.push(interval);
            }
        }
    }
    json!({
        "waits": waits,
        "failures": failures,
        "totalMs": union_ms(&full),
        "overlapCancellationWindowMs": union_ms(&clipped_intervals),
    })
}

fn wait_row(state: &State, wait: &ObservedWait, window: Option<(Instant, Instant)>) -> Value {
    let start = state.job_start.unwrap_or(wait.started);
    let overlap = window.and_then(|(start, end)| clipped(wait, start, end));
    json!({
        "job": state.job,
        "route": wait.route,
        "context": wait.context,
        "submission": wait.submission,
        "semaphore": wait.semaphore,
        "startOffsetMs": wait.started.saturating_duration_since(start).as_secs_f64() * 1000.0,
        "endOffsetMs": wait.finished.saturating_duration_since(start).as_secs_f64() * 1000.0,
        "durationMs": duration_ms(wait.started, wait.finished),
        "result": if wait.ok { "ok" } else { "failed" },
        "overlapsCancellation": overlap.is_some(),
        "overlapMs": overlap.map(|(s, e)| duration_ms(s, e)),
    })
}

fn classify(
    instrumentation_status: &'static str,
    window: Option<(Instant, Instant)>,
    waits_in_job: usize,
    subset_waits_in_job: usize,
    overlap_ms: f64,
    any_failed_overlap: bool,
    subset: bool,
) -> &'static str {
    if instrumentation_status == "unavailable" {
        return "unavailable";
    }
    if instrumentation_status == "failed" {
        return "failed";
    }
    if subset && subset_waits_in_job == 0 {
        return "not_applicable";
    }
    if window.is_none() {
        return "not_applicable";
    }
    if waits_in_job == 0 {
        return "failed";
    }
    if any_failed_overlap {
        return "failed";
    }
    if overlap_ms > 0.0 {
        "measured"
    } else {
        "measured_zero"
    }
}

/// Machine-readable timeline for the most recent job. Returns null before any
/// native job has started in this process.
pub(crate) fn report() -> Value {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref() else {
        return Value::Null;
    };
    let Some(start) = state.job_start else {
        return Value::Null;
    };
    let publication_started = state.publication_start.is_some();
    let window = match (
        state.cancel_request,
        state.optimizer_boundary.or(state.terminal),
    ) {
        (Some(start), Some(end)) if end >= start => Some((start, end)),
        _ => None,
    };
    let instrumentation_active =
        state.observer_enabled_at_start || !state.waits.is_empty() || hierarchos_vulkan::completion_lifecycle_observer_enabled();
    let instrumentation_status: &'static str = if !instrumentation_active {
        "unavailable"
    } else if state.waits.is_empty() || state.waits_dropped > 0 {
        "failed"
    } else {
        "measured"
    };

    let mut all_intervals = Vec::new();
    let mut df_intervals = Vec::new();
    let mut df_waits_in_job = 0usize;
    let mut any_failed_overlap = false;
    let mut df_failed_overlap = false;
    for wait in &state.waits {
        if wait.finished > wait.started {
            all_intervals.push((wait.started, wait.finished));
        }
        if wait.route == "deferred" || wait.route == "fence" {
            df_waits_in_job += 1;
            if wait.finished > wait.started {
                df_intervals.push((wait.started, wait.finished));
            }
        }
        if let Some((start, end)) = window {
            if clipped(wait, start, end).is_some() {
                if !wait.ok {
                    any_failed_overlap = true;
                    if wait.route == "deferred" || wait.route == "fence" {
                        df_failed_overlap = true;
                    }
                }
            }
        }
    }
    let gpu_overlap_ms = window
        .map(|(start, end)| {
            let clipped: Vec<(Instant, Instant)> = state
                .waits
                .iter()
                .filter_map(|wait| clipped(wait, start, end))
                .collect();
            union_ms(&clipped)
        })
        .unwrap_or(0.0);
    let df_overlap_ms = window
        .map(|(start, end)| {
            let clipped: Vec<(Instant, Instant)> = state
                .waits
                .iter()
                .filter(|wait| wait.route == "deferred" || wait.route == "fence")
                .filter_map(|wait| clipped(wait, start, end))
                .collect();
            union_ms(&clipped)
        })
        .unwrap_or(0.0);

    let gpu_status = classify(
        instrumentation_status,
        window,
        state.waits.len(),
        state.waits.len(),
        gpu_overlap_ms,
        any_failed_overlap,
        false,
    );
    let df_status = classify(
        instrumentation_status,
        window,
        state.waits.len(),
        df_waits_in_job,
        df_overlap_ms,
        df_failed_overlap,
        true,
    );
    let numeric = |status: &'static str, value: f64| -> Value {
        match status {
            "measured" | "measured_zero" => json!(value),
            "failed" if instrumentation_status == "measured" && window.is_some() => json!(value),
            _ => Value::Null,
        }
    };
    let gpu_value = numeric(gpu_status, gpu_overlap_ms);
    let df_value = numeric(df_status, df_overlap_ms);

    let mut unavailable = vec![];
    if matches!(gpu_status, "unavailable" | "failed") {
        unavailable.push("gpu_completion_wait");
    }
    if matches!(df_status, "unavailable" | "failed") {
        unavailable.push("deferred_or_fence_wait");
    }
    let mut not_applicable = vec![];
    if gpu_status == "not_applicable" {
        not_applicable.push("gpu_completion_wait");
    }
    if df_status == "not_applicable" {
        not_applicable.push("deferred_or_fence_wait");
    }
    if !publication_started {
        unavailable.push("publication_stages");
    }
    if state.cancel_request.is_none() {
        unavailable.push("cancellation_request");
    }

    let recent_from = state.waits.len().saturating_sub(RECENT_WAITS);
    let recent: Vec<Value> = state.waits[recent_from..]
        .iter()
        .map(|wait| wait_row(state, wait, window))
        .collect();
    let overlapping: Vec<Value> = state
        .waits
        .iter()
        .filter(|wait| window.is_some_and(|(start, end)| clipped(wait, start, end).is_some()))
        .map(|wait| wait_row(state, wait, window))
        .collect();
    let retire_from = state.retires.len().saturating_sub(RECENT_RETIRES);
    let retire_recent: Vec<Value> = state.retires[retire_from..]
        .iter()
        .map(|retire| {
            json!({
                "job": state.job,
                "route": retire.route,
                "items": retire.items,
                "startOffsetMs": retire.started.saturating_duration_since(start).as_secs_f64() * 1000.0,
                "endOffsetMs": retire.finished.saturating_duration_since(start).as_secs_f64() * 1000.0,
                "durationMs": duration_ms(retire.started, retire.finished),
            })
        })
        .collect();
    let retire_intervals: Vec<(Instant, Instant)> = state
        .retires
        .iter()
        .filter(|retire| retire.finished > retire.started)
        .map(|retire| (retire.started, retire.finished))
        .collect();
    let retire_items: usize = state.retires.iter().map(|retire| retire.items).sum();

    json!({
        "job": state.job,
        "clock": "std::time::Instant monotonic (native domain)",
        "jobStartedMs": 0.0,
        "stagesMs": {
            "cancelRequest": offset_ms(state, state.cancel_request),
            "nativeObserved": offset_ms(state, state.native_observed),
            "optimizerBoundary": offset_ms(state, state.optimizer_boundary),
            "publicationStart": offset_ms(state, state.publication_start),
            "serializationStart": offset_ms(state, state.serialize_start),
            "serializationEnd": offset_ms(state, state.serialize_end),
            "verificationStart": offset_ms(state, state.verify_start),
            "verificationEnd": offset_ms(state, state.verify_end),
            "publicationEnd": offset_ms(state, state.publication_end),
            "terminalOutcome": offset_ms(state, state.terminal),
        },
        "durationsMs": {
            "completeRequestToTerminal": span_ms(state.cancel_request, state.terminal),
            "requestToNativeObservation": span_ms(state.cancel_request, state.native_observed),
            "nativeObservationToOptimizerBoundary": span_between(state.native_observed, state.optimizer_boundary),
            "requestToOptimizerBoundary": span_ms(state.cancel_request, state.optimizer_boundary),
            "optimizerBoundaryToPublicationStart": span_between(state.optimizer_boundary, state.publication_start),
            "serialization": span_ms(state.serialize_start, state.serialize_end),
            "verification": span_ms(state.verify_start, state.verify_end),
            "publicationToTerminal": span_between(state.publication_end, state.terminal),
            "jobStartToTerminal": span_ms(Some(start), state.terminal),
            "gpuCompletionWait": gpu_value,
            "deferredOrFenceWait": df_value,
        },
        "waitAttribution": {
            "instrumentation": {
                "status": instrumentation_status,
                "enabledAtJobStart": state.observer_enabled_at_start,
                "enabledNow": hierarchos_vulkan::completion_lifecycle_observer_enabled(),
                "clock": "std::time::Instant monotonic (native domain)",
                "events": state.waits.len(),
                "eventsDropped": state.waits_dropped,
            },
            "job": state.job,
            "cancellationWindow": match window {
                Some((window_start, window_end)) => json!({
                    "startOffsetMs": window_start.saturating_duration_since(start).as_secs_f64() * 1000.0,
                    "endOffsetMs": window_end.saturating_duration_since(start).as_secs_f64() * 1000.0,
                    "durationMs": duration_ms(window_start, window_end),
                }),
                None => Value::Null,
            },
            "routes": {
                "timeline": route_summary(state, "timeline", window),
                "deferred": route_summary(state, "deferred", window),
                "fence": route_summary(state, "fence", window),
            },
            "gpuCompletionWait": {
                "status": gpu_status,
                "ms": gpu_value,
                "overlapCancellationWindowMs": gpu_overlap_ms,
            },
            "deferredOrFenceWait": {
                "status": df_status,
                "ms": df_value,
                "overlapCancellationWindowMs": df_overlap_ms,
            },
            "overlappingWaits": overlapping,
            "recentWaits": recent,
            "retirement": {
                "passes": state.retires.len(),
                "passesDropped": state.retires_dropped,
                "items": retire_items,
                "totalMs": union_ms(&retire_intervals),
                "recent": retire_recent,
            },
        },
        "unavailableStages": unavailable,
        "notApplicableStages": not_applicable,
    })
}
