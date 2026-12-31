use crate::data::*;
use anyhow::{anyhow, bail, ensure, Context, Result};
use hierarchos_vulkan::{
    AdamWHyperParams,
    VulkanDevice as Device, VulkanTransformer as Graph,
    VulkanTransformerGenerationConfig as Gen,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, SyncSender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct Sampling {
    pub tokens: usize,
    pub sample: bool,
    pub temperature: f32,
    pub k: usize,
    pub p: f32,
    pub repetition: f32,
    pub seed: u64,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            tokens: 32,
            sample: false,
            temperature: 0.8,
            k: 40,
            p: 0.95,
            repetition: 1.0,
            seed: 42,
        }
    }
}
impl Sampling {
    fn build(&self, meta: &Package) -> Result<Gen> {
        ensure!(
            self.tokens >= 1
                && self.tokens <= meta.context
                && (0.1..=4.).contains(&self.repetition),
            "Check output length (1 to the model context of {}) and repetition penalty",
            meta.context
        );
        let mut g = Gen::default();
        g.max_new_tokens = Some(self.tokens);
        g.use_cache = true;
        g.do_sample = self.sample;
        g.seed = self.seed;
        g.eos_token_ids = meta.eos.clone();
        g.repetition_penalty = self.repetition;
        if self.sample {
            ensure!(
                self.temperature > 0.
                    && self.temperature <= 5.
                    && self.k <= meta.vocab
                    && self.p > 0.
                    && self.p <= 1.,
                "Check temperature, top-k and top-p"
            );
            g.temperature = self.temperature;
            g.top_k = self.k;
            g.top_p = self.p;
        }
        g.validate()?;
        Ok(g)
    }
}
#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct Settings {
    pub light: bool,
    pub models: Vec<PathBuf>,
    pub device: usize,
    pub limit: u64,
    pub context: usize,
    pub streamed: bool,
    pub automatic: bool,
    pub sampling: Sampling,
    pub recipe: Recipe,
    pub dataset: PathBuf,
    pub storage: PathBuf,
    /// Optional exported LoRA inference adapter folder.
    pub adapter: PathBuf,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            light: false,
            models: vec![],
            device: 0,
            limit: 0,
            context: 128,
            streamed: false,
            automatic: false,
            sampling: Sampling::default(),
            recipe: Recipe::default(),
            dataset: PathBuf::new(),
            storage: PathBuf::new(),
            adapter: PathBuf::new(),
        }
    }
}
impl Settings {
    pub fn restore(root: &Path) -> Result<Self> {
        let path = root.join("settings.json");
        if !path.try_exists()? {
            return Ok(Self::default());
        }
        let mut s: Self = serde_json::from_slice(&read(&path, MIB)?)?;
        s.models.truncate(24);
        ensure!(
            (2..=1_048_576).contains(&s.context),
            "Invalid memory or context setting"
        );
        Ok(s)
    }
    pub fn checkpoints(&self, root: &Path) -> PathBuf {
        if self.storage.is_absolute() {
            self.storage.clone()
        } else {
            root.join("checkpoints")
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Phase {
    #[default]
    Idle,
    Queued,
    Preparing,
    Loading,
    Running,
    Stopping,
    Checkpointing,
    Completed,
    Failed,
    Cancelled,
}
impl Phase {
    pub fn busy(&self) -> bool {
        !matches!(
            self,
            Self::Idle | Self::Completed | Self::Failed | Self::Cancelled
        )
    }
}
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub load_ms: f64,
    pub first_ms: f64,
    pub generation_ms: f64,
    pub count: usize,
    pub prompt: usize,
    pub step_ms: f64,
    /// Valid dataset records used by the current training job (0 when unknown).
    pub records: u64,
    /// Wall-clock time spent in optimizer steps of the current training job.
    pub elapsed_ms: f64,
    pub save_ms: f64,
    pub step: u32,
    pub done: u32,
    pub total: u32,
    pub loss: VecDeque<f32>,
    pub live: usize,
    pub peak: usize,
    pub teardown: Option<(usize, usize, usize)>,
    pub estimate: u64,
    pub available: Option<u64>,
    pub cancel_ms: Option<f64>,
}
#[derive(Clone, Debug, Default)]
pub struct HfView {
    pub active: bool,
    pub checked: bool,
    pub compatible: bool,
    pub failed: bool,
    pub imported: bool,
    pub cached: bool,
    pub repository: String,
    pub requested_revision: String,
    pub resolved_revision: Option<String>,
    pub architecture: Option<String>,
    pub compatibility: Option<String>,
    pub objectives: String,
    pub full_training: bool,
    pub lora: bool,
    pub weights: String,
    pub sharded: bool,
    pub warnings: String,
    pub file: Option<String>,
    pub files_done: usize,
    pub files_total: usize,
    pub file_done: u64,
    pub file_total: Option<u64>,
    pub downloaded: u64,
    pub total_bytes: Option<u64>,
    pub retries: u32,
    pub phase: String,
    pub message: String,
    pub directory: Option<PathBuf>,
    pub elapsed_ms: f64,
}
#[derive(Clone, Debug, Default)]
pub struct View {
    pub phase: Phase,
    pub status: String,
    pub devices: Vec<(usize, String, String)>,
    pub model: Option<Package>,
    pub loaded: bool,
    pub mode: String,
    pub training: bool,
    pub text: String,
    /// Token IDs produced by the last generation, for deterministic replay checks.
    pub tokens: Vec<u32>,
    pub summary: Option<Summary>,
    pub stats: Stats,
    pub host: u64,
    pub space: Option<u64>,
    pub checkpoints: Vec<(PathBuf, Record, u64)>,
    pub history: VecDeque<String>,
    /// Integrated Hugging Face repository check and acquisition state.
    pub hf: HfView,
}
#[derive(Debug)]
pub enum Job {
    Discover,
    Import(PathBuf),
    HfPlan { repo: String, revision: String },
    HfAcquire { repo: String, revision: String },
    Load,
    Unload,
    Generate { prompt: String, template: bool },
    /// Render the package chat template on the worker thread, then generate.
    GenerateChat { messages: Vec<crate::chat_template::ChatMessage>, raw: String, use_template: bool },
    Predict(String),
    Validate,
    Train(Option<PathBuf>),
    Export(PathBuf, PathBuf),
    Portable(PathBuf,PathBuf,bool),
    Archive(PathBuf),
    Clear,
    Save,
    Write(PathBuf, String),
}
impl Job {
    fn label(&self) -> &'static str {
        match self {
            Self::Discover => "Device discovery",
            Self::Import(_) => "Model import",
            Self::HfPlan { .. } => "Repository check",
            Self::HfAcquire { .. } => "Model download",
            Self::Load => "Model load",
            Self::Unload => "Unload",
            Self::Generate { .. } | Self::GenerateChat { .. } => "Generation",
            Self::Predict(_) => "Model prediction",
            Self::Validate => "Dataset validation",
            Self::Train(Some(_)) => "Training resume",
            Self::Train(None) => "Training",
            Self::Portable(..) => "Export artifact ZIP",
            Self::Export(..) => "Adapter export",
            Self::Archive(_) => "Move to trash",
            Self::Clear => "Clear output",
            Self::Save => "Save settings",
            Self::Write(..) => "Conversation export",
        }
    }
}
#[derive(Default)]
struct Signal {
    stop: AtomicBool,
    view: Mutex<View>,
    stopped: Mutex<Option<Instant>>,
}
impl Signal {
    fn update(&self, f: impl FnOnce(&mut View)) {
        f(&mut self.view.lock().unwrap_or_else(|p| p.into_inner()))
    }
    fn snapshot(&self) -> View {
        self.view.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
    fn cancelled(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
    fn check(&self) -> Result<()> {
        if self.cancelled() {
            return Err(crate::studio_training::user_cancellation());
        }
        Ok(())
    }
    fn phase(&self, p: Phase, status: &str) {
        self.update(|v| {
            if self.cancelled() && p != Phase::Checkpointing {
                return;
            }
            v.phase = p;
            v.status = status.into()
        })
    }
    fn teardown(&self, d: Device) {
        // Reap timeline completions before sampling. Device-owned free slabs
        // and reusable allocations outlive the graph and die with the device.
        let arena = d.submission_arena_stats().ok();
        let usage = d.memory_stats().ok();
        let sample = arena.zip(usage).map(|(a, m)| {
            (
                m.live_buffer_bytes,
                a.reusable_buffer_bytes,
                a.scratch_slab_free_bytes,
            )
        });
        drop(d);
        self.update(|v| v.stats.teardown = sample);
    }
    fn memory(&self, d: &Device) {
        if let Ok(m) = d.memory_stats() {
            self.update(|v| {
                v.stats.live = m.live_buffer_bytes;
                v.stats.peak = m.peak_live_buffer_bytes;
            })
        }
    }
}
pub struct Worker {
    tx: Option<SyncSender<(Job, Settings)>>,
    signal: Arc<Signal>,
    handle: Option<thread::JoinHandle<()>>,
    pub root: PathBuf,
}
impl Worker {
    pub fn start(root: PathBuf) -> Result<Self> {
        let (tx, rx) = sync_channel::<(Job, Settings)>(1);
        let shared = Arc::new(Signal::default());
        let signal = shared.clone();
        let base = root.clone();
        let handle = thread::Builder::new()
            .name("studio-vulkan".into())
            .stack_size(16 << 20)
            .spawn(move || {
                let mut engine = Engine {
                    root: base,
                    model: None,
                    resident: None,
                };
                while let Ok((job, s)) = rx.recv() {
                    let label = job.label();
                    let start = Instant::now();
                    signal.phase(Phase::Preparing, label);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        engine.execute(job, &s, &signal)
                    }))
                    .unwrap_or_else(|_| {
                        engine.resident = None;
                        engine.model = None;
                        signal.update(|v| {
                            v.loaded = false;
                            v.model = None
                        });
                        Err(anyhow!(
                            "Runtime stopped unexpectedly. Reimport the package."
                        ))
                    });
                    signal.update(|v| {
                        let stop = signal.stopped.lock().unwrap().take();
                        if let Some(at) = stop {
                            v.stats.cancel_ms = Some(ms(at))
                        }
                        let (phase, msg) = match result {
                            Ok(s) => (Phase::Completed, s),
                            Err(e) if controlled_cancellation(signal.cancelled(), &e) => {
                                (Phase::Cancelled, format!("{e:#}"))
                            }
                            Err(e) => {
                                (Phase::Failed, format!("{e:#}").chars().take(1500).collect())
                            }
                        };
                        v.history
                            .push_front(format!("{label}  ·  {phase:?}  ·  {:.0} ms", ms(start)));
                        v.history.truncate(20);
                        v.training = false;
                        v.hf.active = false;
                        v.phase = phase;
                        v.status = msg;
                    });
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            signal: shared,
            root,
        })
    }
    pub fn view(&self) -> View {
        self.signal.snapshot()
    }
    pub fn submit(&self, j: Job, s: &Settings) -> bool {
        let mut v = self.signal.view.lock().unwrap();
        if v.phase.busy() {
            return false;
        }
        self.signal.stop.store(false, Ordering::Release);
        v.training = matches!(j, Job::Train(_));
        v.phase = Phase::Queued;
        v.status = j.label().into();
        if matches!(j, Job::Generate { .. } | Job::GenerateChat { .. }) {
            v.text.clear();
            v.tokens.clear()
        }
        if let Job::HfPlan { repo, revision } | Job::HfAcquire { repo, revision } = &j {
            v.hf = HfView {
                active: true,
                repository: repo.clone(),
                requested_revision: revision.clone(),
                phase: "Queued".into(),
                ..Default::default()
            };
        }
        if self.tx.as_ref().unwrap().try_send((j, s.clone())).is_err() {
            v.phase = Phase::Failed;
            v.status = "Worker disconnected".into();
            return false;
        }
        true
    }
    pub fn cancel(&self) {
        self.signal.update(|v| {
            if v.phase.busy() && !self.signal.stop.swap(true, Ordering::AcqRel) {
                *self.signal.stopped.lock().unwrap() = Some(Instant::now());
                v.phase = Phase::Stopping;
                v.status = "Stopping at the next safe boundary…".into();
            }
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel();
        drop(self.tx.take());
        if let Some(t) = self.handle.take() {
            let _ = t.join();
        }
    }
}
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

/// True when a job returned an error because a controlled stop interrupted it,
/// not because of an execution failure. Every controlled stop carries one typed
/// marker from `studio_training::stop_reason`: user cancellation, a safe-boundary
/// stop after a verified checkpoint, a publication cancellation (before publish
/// or after the rename and before the verified commit, where the unverified
/// destination is rolled back and the previous checkpoint kept), a thermal
/// pause or a thermal hard stop. Error text is never inspected, so a genuine
/// execution failure cannot be misclassified as a cancellation.
pub(crate) fn controlled_cancellation(cancelled: bool, error: &anyhow::Error) -> bool {
    cancelled && crate::studio_training::is_controlled_stop(error)
}

fn apply_hf_event(v: &mut View, e: crate::hf::HfEvent) {
    use crate::hf::HfEvent;
    match e {
        HfEvent::Stage { stage, detail } => {
            v.hf.phase = stage;
            v.hf.message = detail;
        }
        HfEvent::Plan { plan } => {
            let c = &plan["compatibility"];
            v.hf.repository = plan["repository"].as_str().unwrap_or("").to_owned();
            v.hf.requested_revision = plan["requested_revision"].as_str().unwrap_or("").to_owned();
            v.hf.resolved_revision = plan["resolved_revision"].as_str().map(str::to_owned);
            v.hf.architecture = c["model_type"].as_str().map(str::to_owned);
            v.hf.compatibility = c["summary"].as_str().map(str::to_owned);
            v.hf.objectives = c["objectives"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            v.hf.full_training = c["full_training"].as_bool().unwrap_or(false);
            v.hf.lora = c["lora"].as_bool().unwrap_or(false);
            v.hf.checked = true;
            v.hf.compatible = true;
            v.hf.failed = false;
            v.hf.imported = false;
            v.hf.cached = false;
            v.hf.file = None;
            v.hf.files_done = 0;
            v.hf.files_total = plan["file_count"].as_u64().unwrap_or(0) as usize;
            v.hf.downloaded = 0;
            v.hf.total_bytes = plan["total_bytes"].as_u64();
            v.hf.weights = plan["weights"].as_str().unwrap_or("model.safetensors").to_owned();
            v.hf.sharded = plan["sharded"].as_bool().unwrap_or(false);
            v.hf.warnings = plan["warnings"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join(" · ")
                })
                .unwrap_or_default();
        }
        HfEvent::File {
            index,
            count,
            path,
            file_done,
            file_total,
            done,
            total,
            reused,
        } => {
            v.hf.files_total = count;
            v.hf.file = Some(path);
            v.hf.file_done = file_done;
            v.hf.file_total = file_total;
            v.hf.downloaded = done;
            if total.is_some() {
                v.hf.total_bytes = total;
            }
            let finished = reused || file_total.is_some_and(|t| file_done >= t);
            if finished {
                v.hf.files_done = (index + 1).min(count);
            }
            if !v.hf.active {
                v.hf.phase = if reused {
                    "Reusing cached files".into()
                } else {
                    "Downloading".into()
                };
            }
        }
        HfEvent::Retry {
            path,
            attempt,
            detail,
        } => {
            v.hf.file = Some(path);
            v.hf.retries = v.hf.retries.saturating_add(1);
            v.hf.message = format!("{detail} (attempt {attempt})");
        }
    }
}

fn hf_sink(signal: &Signal) -> impl Fn(crate::hf::HfEvent) + '_ {
    let last = Mutex::new(Instant::now() - Duration::from_secs(1));
    move |event| {
        let file = match &event {
            crate::hf::HfEvent::File {
                reused,
                file_done,
                file_total,
                ..
            } => Some((*reused, *file_done, *file_total)),
            _ => None,
        };
        let apply = match file {
            Some((reused, done, Some(total))) if reused || done >= total => true,
            Some(_) => last.lock().unwrap().elapsed() >= Duration::from_millis(80),
            None => true,
        };
        if apply {
            *last.lock().unwrap() = Instant::now();
            signal.update(|v| apply_hf_event(v, event.clone()));
        }
    }
}
struct Engine {
    root: PathBuf,
    model: Option<Model>,
    resident: Option<(Graph, Device)>,
}
impl Engine {
    fn unload(&mut self, signal: &Signal) {
        crate::studio_training::invalidate_training_session_with_reason("model unload");
        if let Some((g, d)) = self.resident.take() {
            drop(g);
            signal.teardown(d)
        }
        signal.update(|v| {
            v.loaded = false;
        });
    }
    fn execute(&mut self, j: Job, s: &Settings, signal: &Signal) -> Result<String> {
        signal.check()?;
        let root = s.checkpoints(&self.root);
        if matches!(
            j,
            Job::Discover | Job::Save | Job::Train(_) | Job::Archive(_)
        ) {
            fs::create_dir_all(&root)?;
            let checkpoints = library(&root)?;
            let space = disk(&root);
            let host = ram();
            signal.update(|v| {
                v.checkpoints = checkpoints;
                v.space = space;
                v.host = host
            });
        }
        match j {
            Job::Discover => {
                let devices = Device::enumerate_compute_devices()?;
                ensure!(
                    !devices.is_empty(),
                    "No Vulkan compute device. Check your graphics driver."
                );
                signal.update(|v| {
                    v.devices = devices
                        .into_iter()
                        .map(|d| {
                            (
                                d.index,
                                d.name,
                                format!(
                                    "{} · compute queue {} · {}",
                                    d.device_type, d.compute_queue_family_index, d.device_uuid
                                ),
                            )
                        })
                        .collect()
                });
                Ok("Vulkan ready".into())
            }
            Job::Save => {
                atomic_file(
                    &self.root.join("settings.json"),
                    &serde_json::to_vec_pretty(&s)?,
                )?;
                Ok("Preferences saved".into())
            }
            Job::Write(path, content) => {
                atomic_file(&path, content.as_bytes())?;
                Ok("Conversation saved".into())
            }
            Job::Unload => {
                self.unload(signal);
                Ok("Model unloaded · GPU resources released".into())
            }
            Job::Clear => {
                signal.update(|v| {
                    v.text.clear();
                    v.tokens.clear();
                    v.stats.count = 0;
                    v.stats.first_ms = 0.;
                    v.stats.generation_ms = 0.;
                });
                Ok("Output cleared".into())
            }
            Job::Import(path) => {
                ensure!(self.resident.is_none(), "Unload the current model first");
                let m = inspect(&path)
                    .with_context(|| format!("Model import failed for {}", path.display()))?;
                signal.check()?;
                signal.update(|v| {
                    v.model = Some(m.meta.clone());
                    v.summary = None;
                    v.stats = Stats::default();
                    v.text.clear()
                });
                self.model = Some(m);
                Ok("Model and tokenizer inspected · load to check the full graph".into())
            }
            Job::HfPlan { repo, revision } => {
                ensure!(self.resident.is_none(), "Unload the current model first");
                let result = (|| -> Result<String> {
                    let sink = hf_sink(signal);
                    let plan = crate::hf::check(&repo, &revision, &sink)?;
                    signal.check()?;
                    let summary = plan["compatibility"]["summary"]
                        .as_str()
                        .unwrap_or("Compatible")
                        .to_owned();
                    let files = plan["file_count"].as_u64().unwrap_or(0);
                    signal.update(|v| {
                        v.hf.active = false;
                        v.hf.checked = true;
                        v.hf.compatible = true;
                        v.hf.phase = "Compatible".into();
                        v.hf.message = format!("Compatible · {files} files · {summary}");
                    });
                    Ok(format!(
                        "Repository resolved at commit {} · {summary}",
                        plan["resolved_revision"]
                            .as_str()
                            .unwrap_or("")
                            .chars()
                            .take(12)
                            .collect::<String>()
                    ))
                })();
                if let Err(e) = &result {
                    let msg = format!("{e:#}");
                    let cancelled = signal.cancelled() && crate::studio_training::is_controlled_stop(e);
                    signal.update(|v| {
                        v.hf.active = false;
                        v.hf.checked = false;
                        v.hf.compatible = false;
                        v.hf.failed = !cancelled;
                        v.hf.phase = if cancelled {
                            "Cancelled".into()
                        } else {
                            "Not compatible".into()
                        };
                        v.hf.message = msg.chars().take(600).collect();
                    });
                }
                result
            }
            Job::HfAcquire { repo, revision } => {
                ensure!(self.resident.is_none(), "Unload the current model first");
                let result = (|| -> Result<String> {
                    let sink = hf_sink(signal);
                    let acquired =
                        crate::hf::acquire(&self.root, &repo, &revision, &sink, &|| signal.cancelled())?;
                    signal.check()?;
                    signal.update(|v| {
                        v.hf.phase = "Importing".into();
                        v.hf.message =
                            "Files verified · inspecting the acquired model package".into();
                    });
                    let m = inspect(&acquired.dir).with_context(|| {
                        format!("Model import failed for {}", acquired.dir.display())
                    })?;
                    let outcome = format!(
                        "{}{} · {:.0} ms",
                        if acquired.cached {
                            "Verified cached copy"
                        } else {
                            "Downloaded and verified"
                        },
                        if acquired.resumed_bytes > 0 {
                            format!(" · resumed {} bytes", acquired.resumed_bytes)
                        } else {
                            String::new()
                        },
                        acquired.elapsed_ms
                    );
                    signal.update(|v| {
                        v.model = Some(m.meta.clone());
                        v.summary = None;
                        v.stats = Stats::default();
                        v.text.clear();
                        v.hf.active = false;
                        v.hf.checked = true;
                        v.hf.compatible = true;
                        v.hf.failed = false;
                        v.hf.imported = true;
                        v.hf.cached = acquired.cached;
                        v.hf.directory = Some(acquired.dir.clone());
                        v.hf.resolved_revision = Some(acquired.resolved_revision.clone());
                        v.hf.architecture = Some(m.meta.architecture.clone());
                        v.hf.compatibility = Some(format!(
                            "{} · {} · {}{}",
                            m.meta.architecture,
                            crate::params(m.meta.params),
                            crate::size(m.meta.bytes),
                            if m.meta.sharded { " · sharded" } else { "" }
                        ));
                        v.hf.weights = acquired.weight_path.clone();
                        v.hf.sharded = acquired.sharded;
                        v.hf.total_bytes = Some(acquired.total_bytes);
                        v.hf.elapsed_ms = acquired.elapsed_ms;
                        v.hf.retries = acquired.retries;
                        v.hf.files_done = if v.hf.files_total == 0 {
                            v.hf.files_done
                        } else {
                            v.hf.files_total
                        };
                        v.hf.phase = if acquired.cached {
                            "Cached copy imported".into()
                        } else {
                            "Acquired and imported".into()
                        };
                        v.hf.message = format!(
                            "{outcome} · load the model to check the full graph"
                        );
                    });
                    self.model = Some(m);
                    Ok(format!(
                        "Model acquired from {} @ {} · inspected · load to check the full graph",
                        acquired.repo,
                        &acquired.resolved_revision[..12]
                    ))
                })();
                if let Err(e) = &result {
                    let msg = format!("{e:#}");
                    let cancelled =
                        signal.cancelled() && crate::studio_training::is_controlled_stop(e);
                    signal.update(|v| {
                        v.hf.active = false;
                        v.hf.imported = false;
                        v.hf.failed = !cancelled;
                        v.hf.phase = if cancelled {
                            "Download cancelled".into()
                        } else {
                            "Acquisition failed".into()
                        };
                        v.hf.message = if cancelled {
                            format!("{msg} · completed files and partial downloads stay in Studio's cache for resume")
                        } else {
                            msg.chars().take(600).collect()
                        };
                    });
                }
                result
            }
            Job::Load => {
                ensure!(self.resident.is_none(), "Unload the current model first");
                let m = self.model.as_ref().context("Import a model first")?;
                crate::studio_training::invalidate_training_session_with_reason("resident inference load");
                let (graph, d, streamed, adapter) = load(m, s, None, signal)?;
                signal.check()?;
                signal.update(|v| v.loaded = true);
                self.resident = Some((graph, d));
                Ok(format!(
                    "Model ready · {}{} weights · KV cache requested on supported graphs",
                    if streamed { "streamed" } else { "resident" },
                    adapter.map_or(String::new(), |n| format!(" · adapter loaded ({n} tensors)"))
                ))
            }
            Job::Generate { prompt, template } => {
                let (g, d) = self.resident.as_ref().context("Load a model first")?;
                let result = generate(
                    g,
                    self.model.as_ref().unwrap(),
                    &prompt,
                    template,
                    &s.sampling,
                    signal,
                );
                signal.memory(d);
                result
            }
            Job::GenerateChat { messages, raw, use_template } => {
                let (g, d) = self.resident.as_ref().context("Load a model first")?;
                let m = self.model.as_ref().context("Import a model first")?;
                // Template parsing and rendering run here, on the worker, so a
                // costly conversation never blocks the egui UI thread.
                let (prompt, template) = if use_template && m.meta.chat_template.is_some() {
                    (
                        m.meta.render_chat(&messages, true)
                            .context("Chat template could not format this conversation")?,
                        true,
                    )
                } else {
                    (raw, false)
                };
                let result = generate(g, m, &prompt, template, &s.sampling, signal);
                signal.memory(d);
                result
            }
            Job::Predict(text)=>{
                ensure!(self.resident.is_none(),"Unload the current inference model first");
                crate::studio_training::invalidate_training_session_with_reason("prediction");
                let m=self.model.as_ref().context("Select a model")?;
                let device=Device::new_with_index(s.device)?;
                let budget=if s.limit==0 {ram()}else{ram().min(s.limit.saturating_mul(MIB))};
                signal.phase(Phase::Running,"Predicting on Vulkan…");
                let archive;
                let adapter=if !s.adapter.as_os_str().is_empty(){
                    let path=if s.adapter.is_file(){
                        archive=crate::portable::unpack(&s.adapter,true,||signal.check())?;
                        &archive.0
                    }else{&s.adapter};
                    crate::adapter_identity::verify(path,&m.meta.base_identity(||signal.check())?)?;
                    Some(path.as_path())
                }else{None};
                crate::studio_training::predict(device.clone(),&m.meta.path,&m.tokenizer,&text,s.sampling.tokens,budget,adapter,|ids,text|{
                    signal.check()?;
                    signal.update(|v|{v.text=text.into();v.tokens=ids.to_vec();});
                    Ok(())
                })?;
                signal.teardown(device);
                Ok("Prediction complete".into())
            }
            Job::Validate | Job::Train(_) => {
                let training = matches!(j, Job::Train(_));
                ensure!(
                    !training || self.resident.is_none(),
                    "Unload inference before training to release memory"
                );
                let m = self.model.as_ref().context("Import a model first")?;
                signal.update(|v| v.summary = None);
                let ds = dataset(&s.dataset, m, &s.recipe, || signal.check())?;
                signal.update(|v| v.summary = Some(ds.info.clone()));
                ensure!(
                    ds.info.invalid == 0,
                    "{} invalid records. Fix the listed lines before training.",
                    ds.info.invalid
                );
                if let Job::Train(resume) = j {
                    ds.info.ensure_ready()?;
                    let result = train(m, s, ds, &root, resume, signal);
                    let list = library(&root)?;
                    let space = disk(&root);
                    signal.update(|v| {
                        v.checkpoints = list;
                        v.space = space
                    });
                    result
                } else {
                    Ok(format!("{} usable records · no truncation", ds.records()))
                }
            }
            Job::Archive(path) => {
                ensure!(
                    path.parent() == Some(root.as_path())
                        && path
                            .file_name()
                            .unwrap()
                            .to_string_lossy()
                            .starts_with("step-")
                        && path.symlink_metadata()?.is_dir(),
                    "Choose a managed checkpoint"
                );
                record(&path)?;
                let trash = root.join("Trash");
                fs::create_dir_all(&trash)?;
                let target = trash.join(path.file_name().unwrap());
                ensure!(!target.exists(), "Trash already holds a folder with this name");
                fs::rename(&path, target)
                    .with_context(|| format!("Move checkpoint {} to Trash", path.display()))?;
                let list = library(&root)?;
                signal.update(|v| v.checkpoints = list);
                Ok("Moved to Trash · restore by moving the folder back".into())
            }
            Job::Portable(path,to,adapter)=>{
                let out=crate::portable::export(&path,&to,adapter,||signal.check())?;
                Ok(format!("Exported {}",out.display()))
            }
            Job::Export(path, to) => {
                let rec = record(&path)?;
                ensure!(
                    !rec.recipe.full,
                    "Use the full model folder directly"
                );
                let identity = rec
                    .identity
                    .as_ref()
                    .context("This checkpoint has no portable base identity. Train a new adapter to export it.")?;
                let base = crate::adapter_identity::BaseIdentity::from_package(identity)?;
                ensure!(
                    to.is_dir(),
                    "Export folder does not exist: {}",
                    to.display()
                );
                let stage = to.join(format!(".export-{}", stamp()));
                fs::create_dir(&stage)?;
                let result = (|| -> Result<()> {
                    let mut total = 0u64;
                    for name in ["adapter_config.json", "adapter_model.safetensors"] {
                        let src = path.join(name);
                        let meta = src.symlink_metadata()?;
                        ensure!(meta.file_type().is_file(), "Missing adapter member {name}");
                        total = total.saturating_add(meta.len());
                        let mut input = fs::File::open(&src)?;
                        let mut output = fs::File::create_new(stage.join(name))?;
                        std::io::copy(&mut input, &mut output)?;
                        output.sync_all()?;
                    }
                    if let Some(free) = disk(&to) {
                        ensure!(
                            free > total.saturating_add(32 * MIB),
                            "Insufficient storage for the adapter export: need about {} MiB, {} MiB free",
                            total.saturating_add(32 * MIB) / MIB,
                            free / MIB
                        );
                    }
                    crate::adapter_identity::write(&stage, &base)?;
                    let dest = to.join(format!("adapter-{}", stamp()));
                    ensure!(!dest.exists(), "Export destination already exists: {}", dest.display());
                    fs::rename(&stage, &dest)?;
                    Ok(())
                })();
                if result.is_err() {
                    let _ = fs::remove_dir_all(&stage);
                }
                result.with_context(|| format!("Export adapter to {}", to.display()))?;
                Ok("Exported inference adapter with portable identity and without optimizer state".into())
            }
        }
    }
}
pub(super) fn choose_streamed(
    explicit: bool,
    automatic: bool,
    full: bool,
    resident: u64,
    streamed: u64,
    cap: u64,
) -> Result<bool> {
    // Automatic mode ignores the stored streamed flag, so full training stays
    // resident there; only an explicit streamed request conflicts with it.
    ensure!(
        !(explicit && !automatic && full),
        "Full training requires resident parameters"
    );
    if full {
        return Ok(false);
    }
    if automatic {
        Ok(resident > cap && streamed <= cap)
    } else {
        Ok(explicit)
    }
}
fn admit(
    m: &Model,
    s: &Settings,
    recipe: Option<&Recipe>,
    signal: &Signal,
) -> Result<(Device, bool)> {
    let (seq, batch) = recipe.map(|r| (r.seq, r.batch)).unwrap_or((s.context, 1));
    ensure!(
        (2..=m.meta.context).contains(&seq),
        "Choose a context between 2 and {} tokens",
        m.meta.context
    );
    let full = recipe.is_some_and(|r| r.full);
    ensure!(
        !(s.streamed && !s.automatic) || !full,
        "Full training requires resident parameters"
    );
    let host = ram();
    let d = Device::new_with_index(s.device)?;
    let integrated = d.is_integrated_gpu();
    let available = d
        .memory_budget()
        .ok()
        .filter(|b| b.budget_extension_supported)
        .map(|b| b.device_local_available_bytes);
    // Device-local VRAM and host RAM are separate budgets. The driver budget
    // limits Vulkan storage buffers; host RAM limits weight staging during
    // load (largest FP32 tensor plus a 64 MiB reserve). Integrated GPUs draw
    // their Vulkan allocations from host memory, so there the graph estimate
    // must fit host RAM as well.
    let cap = available
        .unwrap_or(host)
        .min(if s.limit == 0 {
            u64::MAX
        } else {
            s.limit.saturating_mul(MIB)
        });
    let largest_tensor = (m.meta.vocab as u64)
        .saturating_mul(m.meta.shapes.hidden as u64)
        .saturating_mul(4);
    let host_staging = largest_tensor.saturating_add(64 * MIB);
    let resident = m.estimate(seq, batch, recipe, false);
    let streamed_memory = m.estimate(seq, batch, recipe, true);
    let streamed = choose_streamed(s.streamed, s.automatic, full, resident, streamed_memory, cap)?;
    let estimate = if streamed { streamed_memory } else { resident };
    signal.update(|v| {
        v.host = host;
        v.mode = if streamed { "streamed" } else { "resident" }.into();
        v.stats.estimate = estimate;
        v.stats.available = available;
        v.stats.teardown = None;
        v.stats.live = 0;
        v.stats.peak = 0;
    });
    ensure!(
        estimate <= cap,
        "Estimated {} MiB in {} mode exceeds {} MiB available for Vulkan storage. The fixed graph preallocates layer forward and gradient tape for the full context; reduce context or batch size, choose a smaller model, use LoRA, or enable automatic or streamed weights.",
        estimate / MIB,
        if streamed { "streamed" } else { "resident" },
        cap / MIB
    );
    if integrated {
        ensure!(
            estimate <= host,
            "Estimated {} MiB in {} mode exceeds {} MiB available host RAM; this integrated GPU shares host memory for Vulkan storage. Reduce context or batch size, choose a smaller model or use streamed weights.",
            estimate / MIB,
            if streamed { "streamed" } else { "resident" },
            host / MIB
        );
    } else {
        ensure!(
            host >= host_staging,
            "Loading needs about {} MiB of host RAM for weight staging (largest tensor plus reserve); only {} MiB is available. Close other applications or choose a smaller model.",
            host_staging / MIB,
            host / MIB
        );
    }
    signal.check()?;
    signal.phase(Phase::Loading, "Loading Vulkan graph…");
    Ok((d, streamed))
}
fn load(m:&Model,s:&Settings,recipe:Option<&Recipe>,signal:&Signal)
    -> Result<(Graph, Device, bool, Option<usize>)> {
    ensure!(m.meta.objective=="causal_lm","Chat requires a causal decoder. Open Training to use this model.");
    let start=Instant::now();
    let (d,streamed)=admit(m,s,recipe,signal)?;
    // Chat inference never records backward or optimizer work; the
    // inference-only handle omits gradient and AdamW moment buffers.
    let d=d.into_forward_only();
    let (seq,batch)=(s.context,1);
    let mode = if streamed { "streamed" } else { "resident" };
    let mut graph = if streamed {
        Graph::from_hf_package_with_streamed_parameters(
            d.clone(),
            &m.meta.path,
            m.config.clone(),
            batch,
            seq,
        )
    } else {
        Graph::from_hf_package_with_config(d.clone(), &m.meta.path, m.config.clone(), batch, seq)
    }
    .with_context(|| format!("Model load failed ({} weights, context {})", mode, seq))?;
    let mut adapter = None;
    if recipe.is_none() && !s.adapter.as_os_str().is_empty() {
        let archive;
        let dir = if s.adapter.is_file() {
            archive=crate::portable::unpack(&s.adapter,true,||signal.check())?;
            &archive.0
        }else{&s.adapter};
        ensure!(dir.is_dir(), "Choose an adapter folder for inference");
        for name in ["adapter_config.json", "adapter_model.safetensors"] {
            ensure!(
                dir.join(name)
                    .symlink_metadata()
                    .is_ok_and(|meta| meta.is_file() && meta.len() > 0),
                "Adapter folder is missing {name}"
            );
        }
        // Equivalent identity semantics to Android Studio: the adapter must
        // prove the full base-model identity before its tensors are loaded.
        let base = m.meta.base_identity(|| Ok(()))?;
        crate::adapter_identity::verify(dir, &base)?;
        let count = graph
            .load_lora_adapter(dir)
            .with_context(|| format!("Load adapter {} failed", dir.display()))?;
        ensure!(count > 0, "Adapter has no compatible LoRA tensors for this model");
        adapter = Some(count);
    }
    signal.memory(&d);
    signal.update(|v| v.stats.load_ms = ms(start));
    Ok((graph, d, streamed, adapter))
}
/// Direct LoRA resume from an explicit checkpoint path.
///
/// The committed-checkpoint admission gate lives here, on the resume path
/// itself, so a pending-publication marker is rejected before any adapter or
/// optimizer state is read, independent of discovery (`library`) and record
/// parsing. Returns `true` for a verified exact in-memory continuation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resume_lora_direct(
    session: &mut crate::studio_training::ResidentTraining,
    path: &Path,
    signature: &str,
    prior_step: u32,
    learning_rate: f32,
    hyper: &mut AdamWHyperParams,
    graph_reused: &mut bool,
    open_fresh: &mut dyn FnMut(&mut bool) -> Result<crate::studio_training::ResidentTraining>,
) -> Result<bool> {
    crate::studio_training::ensure_committed_checkpoint(path)?;
    let requested_identity = crate::studio_training::training_checkpoint_identity(path).ok();
    let request = hierarchos_vulkan::training_session::ContinuationRequest {
        checkpoint_identity: requested_identity.as_deref().unwrap_or(""),
        state_key: &session.keys().state,
        step: prior_step,
    };
    if *graph_reused && session.exact_continuation(&request) {
        // C3: retained in-memory state was published as this exact on-disk
        // checkpoint and no step ran since.
        crate::studio_training::note_training_exact_state_hit();
        ensure!(
            session.step() == prior_step && learning_rate == hyper.lr,
            "Optimizer metadata mismatch"
        );
        return Ok(true);
    }
    if *graph_reused && !session.can_restore_adapter_state() {
        *session = open_fresh(graph_reused)?;
    }
    let graph = session.trainer_mut().text()?;
    graph.load_lora_adapter_for_training(path)?;
    let cache_slot = graph.lora_base_fingerprint_cache_slot(signature);
    let mut fingerprint_cache = cache_slot
        .as_deref()
        .and_then(crate::studio_training::cached_lora_base_fingerprint);
    *hyper = graph.load_lora_optimizer_state_cached(path, Some(signature), &mut fingerprint_cache)?;
    if let (Some(slot), Some(entry)) = (cache_slot.as_deref(), fingerprint_cache) {
        crate::studio_training::remember_lora_base_fingerprint(slot, entry);
    }
    ensure!(
        graph.step() == prior_step && hyper.lr == learning_rate,
        "Optimizer metadata mismatch"
    );
    crate::studio_training::note_training_restore();
    Ok(false)
}

fn generate(
    graph: &Graph,
    m: &Model,
    prompt: &str,
    template: bool,
    s: &Sampling,
    signal: &Signal,
) -> Result<String> {
    let start = Instant::now();
    let ids = m.encode_with(prompt, !template)?;
    let needed = ids
        .len()
        .checked_add(s.tokens)
        .context("Token count overflow")?;
    ensure!(
        needed <= graph.seq_len(),
        "This request needs {} tokens ({} prompt tokens{} + {} output) but the loaded model context is {}. Shorten the conversation, reduce output, or reload with a larger context.",
        needed,
        ids.len(),
        if template { " including template tokens" } else { "" },
        s.tokens,
        graph.seq_len()
    );
    let config = s.build(&m.meta)?;
    signal.check()?;
    signal.phase(Phase::Running, "Generating…");
    let mut decode = m.tokenizer.decode_stream(true);
    let mut output = String::new();
    let mut emitted: Vec<u32> = Vec::new();
    let mut count = 0;
    let mut first = 0.;
    let mut last = start;
    signal.update(|v| {
        v.stats.count = 0;
        v.stats.first_ms = 0.;
        v.stats.generation_ms = 0.;
        v.stats.prompt = ids.len();
        v.tokens.clear()
    });
    let result = graph.generate_ids_streaming(&ids, &config, |id| {
        signal.check()?;
        emitted.push(id);
        count += 1;
        if count == 1 {
            first = ms(start)
        }
        if let Some(piece) = decode.step(id).map_err(|e| anyhow!("{e}"))? {
            output.push_str(&piece)
        }
        ensure!(output.len() <= 1024 * 1024, "Decoded output exceeded 1 MiB");
        if count == 1 || last.elapsed() >= Duration::from_millis(33) {
            signal.update(|v| {
                v.text.clone_from(&output);
                v.tokens.clone_from(&emitted);
                v.stats.count = count;
                v.stats.first_ms = first;
                v.stats.generation_ms = ms(start)
            });
            last = Instant::now();
        }
        Ok(())
    });
    signal.update(|v| {
        v.text = output;
        v.tokens = emitted.clone();
        v.stats.count = count;
        v.stats.first_ms = first;
        v.stats.generation_ms = ms(start)
    });
    result?;
    Ok(format!("{count} tokens generated"))
}

fn train(
    m: &Model,
    s: &Settings,
    ds: Dataset,
    root: &Path,
    resume: Option<PathBuf>,
    signal: &Signal,
) -> Result<String> {
    let r = &s.recipe;
    ensure!(
        ds.records() >= r.batch as u64,
        "Choose a batch no larger than the dataset"
    );
    let prior = if r.full { None } else {resume.as_deref().map(record).transpose()?};
    signal.phase(Phase::Preparing, "Verifying base model weights...");
    let identity = m.meta.base_identity(|| signal.check())?;
    let signature = if r.full {
        crate::studio_training::signature(&identity)?
    } else {
        m.meta.training_signature(|| signal.check())?
    };
    ensure!(resume.is_none() || !r.full || m.meta.full_checkpoint,
        "This model supports weights-only export. Exact resume is unavailable.");
    let source=ds.source.as_ref().context("Missing disk index")?;
    if let Some(rec) = &prior {
        let mut orig = rec.recipe.clone();
        orig.steps = r.steps;
        orig.interval = r.interval;
        ensure!(
            rec.recipe.full == r.full
                && rec.digest == ds.info.digest
                && (rec.records == 0 || rec.records == ds.records())
                && rec.signature == signature
                && orig == *r
                && rec.target == m.meta.target,
            "Resume requires the original model, data, parameter mode and training settings"
        );
    }
    if r.full {
        for entry in fs::read_dir(&m.meta.path)? {
            let entry = entry?;
            ensure!(
                !entry.file_type()?.is_symlink(),
                "Full export requires a folder without symbolic links"
            );
            if entry.file_type()?.is_file() {
                ensure!(matches!(entry.file_name().to_str(),Some("model.safetensors"|"config.json"|"tokenizer.json"|"tokenizer_config.json"|"generation_config.json"|"special_tokens_map.json"|"added_tokens.json"|"vocab.json"|"merges.txt"|"studio.json"|"download-receipt.json")),"For full export use a dedicated model folder containing only weights, tokenizer and config files");
            }
        }
    }
    let (d, streamed) = admit(m,s,Some(r),signal)?;
    let mut hyper = AdamWHyperParams {
        lr: r.lr,
        ..Default::default()
    };
    let contract = crate::studio_training::Contract {dataset:source,batch:r.batch,signature:&signature,hyper};
    let lora_config = if r.full {
        None
    } else {
        Some(crate::studio_training::lora_config(&m.config, r.rank, r.alpha)?)
    };
    let mode = crate::studio_training::studio_session_mode();
    let attention_policy = hierarchos_vulkan::resolved_attention_forward_policy();
    let keys = crate::studio_training::session_keys(
        &signature,
        &m.config,
        &d,
        "studio-fp32",
        attention_policy.label(),
        streamed,
        false,
        r.batch,
        source.options().seq,
        source.options().schema.source_len(),
        source.options().schema.objective().as_str(),
        &ds.info.digest,
        ds.records(),
        &source.options().field,
        lora_config.as_ref(),
        hyper,
        mode,
    )?;
    let retained = crate::studio_training::take_resident_training_for_job(&keys, mode);
    let mut graph_reused = retained.is_some();
    let mut open_fresh = |graph_reused: &mut bool| -> Result<crate::studio_training::ResidentTraining> {
        let graph = crate::studio_training::Trainer::open(
            d.clone(),
            &m.meta.path,
            &m.config,
            source,
            r.batch,
            streamed,
            attention_policy,
        )?;
        crate::studio_training::note_training_graph_build();
        *graph_reused = false;
        // Non-text Trainers remain supported on the authoritative nonresident
        // path: the session is created for the shared training loop, never
        // exact-reused, and dropped at the retention boundary.
        Ok(crate::studio_training::ResidentTraining::new(
            graph,
            d.clone(),
            keys.clone(),
        ))
    };
    let mut session = match retained {
        Some(session) => session,
        None => open_fresh(&mut graph_reused)?,
    };
    let mut exact_state_hit = false;
    if let Some(path) = &resume {
        if r.full {
            let archive;
            let checkpoint=if path.is_file(){
                archive=crate::portable::unpack(path,false,||signal.check())?;
                &archive.0
            }else{path};
            crate::studio_training::ensure_committed_checkpoint(checkpoint)?;
            if graph_reused && !session.can_restore_full() {
                drop(session);
                session = open_fresh(&mut graph_reused)?;
            }
            session.trainer_mut().restore(checkpoint,&contract,||signal.check())?;
            crate::studio_training::note_training_restore();
        } else {
            let prior_step = prior.as_ref().context("Missing checkpoint record")?.step;
            exact_state_hit = resume_lora_direct(
                &mut session,
                path,
                &signature,
                prior_step,
                r.lr,
                &mut hyper,
                &mut graph_reused,
                &mut open_fresh,
            )?;
        }
    } else if !r.full {
        ensure!(
            m.lora_unavailable().is_none(),
            "{}",
            m.lora_unavailable().unwrap_or_default()
        );
        if graph_reused && !session.can_attach_fresh_adapter() {
            drop(session);
            session = open_fresh(&mut graph_reused)?;
        }
        session.trainer_mut().enable_lora(r.rank,r.alpha)?;
    } else if graph_reused && !session.can_run_fresh_full() {
        drop(session);
        session = open_fresh(&mut graph_reused)?;
    }
    // Refresh the session keys for this job after a graph-compatible
    // authoritative restore or fresh adapter attach, and clear any committed
    // checkpoint identity from an earlier job.
    session.adopt_job_state(keys.clone())?;
    let start = session.step();
    ensure!(
        start.checked_add(r.steps).is_some(),
        "Training step overflow"
    );
    let count=ds.records();
    signal.update(|v| {
        v.stats.loss.clear();
        v.stats.done = 0;
        v.stats.total = r.steps;
        v.stats.step = start;
        v.stats.step_ms = 0.;
        v.stats.elapsed_ms = 0.;
        v.stats.save_ms = 0.;
        v.stats.records = count;
    });
    let started_run = Instant::now();
    let mut saved = start;
    let mut loss = 0.;
    let mut batches = crate::studio_training::Batches::default();
    let result = (|| -> Result<String> {
        loop {
            let step = session.step();
            let stop = signal.cancelled();
            let end = step - start >= r.steps;
            if step != saved && (end || stop || step % r.interval == 0) {
                let then = Instant::now();
                signal.phase(Phase::Checkpointing, "Writing checkpoint…");
                if let Some(space) = disk(root) {
                    ensure!(
                        space > if r.full { m.meta.params.saturating_mul(24) } else { MIB },
                        "Insufficient space for a new checkpoint"
                    );
                }
                let id = stamp();
                let stage = root.join(format!(".partial-{id}"));
                ensure!(!stage.exists(),"Checkpoint staging directory exists");
                let _cleanup=crate::portable::Scratch(stage.clone());
                let published = root.join(format!("step-{id}-{step}"));
                let rec = Record {
                    recipe: r.clone(),
                    model: m.meta.path.clone(),
                    signature: signature.clone(),
                    dataset: s.dataset.clone(),
                    digest: ds.info.digest.clone(),
                    records: count,
                    step,
                    loss,
                    target: m.meta.target.clone(),
                    objective: m.meta.objective.to_owned(),
                    identity: Some(identity.to_json()),
                };
                let publication = crate::studio_training::publish_checkpoint(
                    &mut session,
                    &stage,
                    &published,
                    || signal.cancelled(),
                    |session, stage| {
                        if r.full {
                            if m.meta.full_checkpoint {
                                session.trainer_mut().save(stage, &contract)?;
                            }
                            // Architectures outside the qualified full-checkpoint
                            // inventory save weights only; the receipt and UI say so
                            // and resume is not offered for them.
                            session.trainer_mut().export(&m.meta.path, stage)?;
                        } else {
                            let graph = session.trainer_mut().text()?;
                            let cache_slot = graph.lora_base_fingerprint_cache_slot(&signature);
                            let mut fingerprint_cache = cache_slot
                                .as_deref()
                                .and_then(crate::studio_training::cached_lora_base_fingerprint);
                            graph.save_lora_training_checkpoint_cached(
                                stage,
                                hyper,
                                Some(&signature),
                                &mut fingerprint_cache,
                            )?;
                            if let (Some(slot), Some(entry)) =
                                (cache_slot.as_deref(), fingerprint_cache)
                            {
                                crate::studio_training::remember_lora_base_fingerprint(
                                    slot, entry,
                                );
                            }
                            crate::adapter_identity::write(stage, &identity)?;
                        }
                        Ok(())
                    },
                    |stage| {
                        atomic_file(
                            &stage.join("studio.json"),
                            &serde_json::to_vec_pretty(&rec)?,
                        )?;
                        record(stage)?;
                        Ok(())
                    },
                    |stage| {
                        let required: &[&str] = if r.full {
                            &["studio.json"]
                        } else {
                            &[
                                "adapter_model.safetensors",
                                "adapter_config.json",
                                "adapter_identity.json",
                                "studio.json",
                            ]
                        };
                        crate::studio_training::verify_staged_checkpoint(stage, required)
                    },
                    |published| {
                        if r.full {
                            if m.meta.full_checkpoint {
                                Ok((
                                    crate::studio_training::training_full_checkpoint_identity(
                                        published,
                                    )?,
                                    false,
                                ))
                            } else {
                                Ok((
                                    crate::studio_training::bytes_identity(
                                        "studio-full-export-v1",
                                        &serde_json::to_vec(&rec)?,
                                    ),
                                    false,
                                ))
                            }
                        } else {
                            // Complete content identity over every published LoRA file.
                            Ok((
                                crate::studio_training::training_checkpoint_identity(published)?,
                                true,
                            ))
                        }
                    },
                );
                if let Err(error) = publication {
                    if crate::studio_training::publication_cancellation(&error).is_some() {
                        // Controlled stop during publication: the unverified
                        // destination was rolled back or removed (or left
                        // quarantined with its pending marker if cleanup
                        // failed) and the previous checkpoint is kept. Report
                        // cancellation, not failure, with the durable state
                        // named.
                        return Err(error.context(
                            "Stopped during checkpoint publication · unverified checkpoint not committed · previous checkpoint kept",
                        ));
                    }
                    return Err(error);
                }
                saved = step;
                signal.update(|v| v.stats.save_ms = ms(then));
            }
            if end {
                break;
            }
            if stop {
                return Err(crate::studio_training::safe_boundary_stop(saved as u64));
            }
            if signal.cancelled() {
                continue;
            }
            signal.phase(Phase::Running, "Training on Vulkan…");
            let row=batches.next(source,step,r.batch,&mut |text|encode_record(m,text))?;
            let then = Instant::now();
            loss=session.update(&row,hyper)?;
            signal.update(|v| {
                v.stats.step_ms = ms(then);
                v.stats.elapsed_ms = ms(started_run);
                v.stats.step = session.step();
                v.stats.done = session.step() - start;
                v.stats.loss.push_back(loss);
                if v.stats.loss.len() > 160 {
                    v.stats.loss.pop_front();
                }
            });
            signal.memory(&d);
        }
        Ok(format!("Step {saved} saved · loss {loss:.5}"))
    })();
    match &result {
        Ok(_) => {
            if signal.cancelled() || !session.eligible_for_job_mode(mode) {
                crate::studio_training::invalidate_training_session_with_reason(
                    "cancelled or ineligible training mode at completion",
                );
                drop(session);
            } else {
                crate::studio_training::retain_resident_training(session);
            }
        }
        Err(_) => {
            // A stop at a safe boundary after a verified commit is not a
            // publication failure; the session is still dropped at the
            // cancelled boundary.
            if !session.publication_is_committed() {
                session.fail_publication();
            }
            drop(session);
        }
    }
    let _ = (graph_reused, exact_state_hit);
    signal.teardown(d);
    result
}

#[cfg(test)]
#[test]
#[ignore="Requires actual transferred SmolLM2 adapter and physical Vulkan"]
fn lxix_phone_adapter() -> Result<()> {
    let m=inspect(&PathBuf::from(std::env::var_os("STUDIO_PRACTICAL_MODEL").unwrap()))?;
    let root=PathBuf::from(std::env::var_os("LXIX_ROOT").unwrap());
    let signal=Signal::default();
    let mut s=Settings{context:4,streamed:true,..Default::default()};
    let logits=|s:&Settings|->Result<Vec<f32>>{
        let (g,d,_,adapter)=load(&m,s,None,&signal)?;
        ensure!(adapter.is_some()==!s.adapter.as_os_str().is_empty(),"adapter participation mismatch");
        let values=g.forward_logits(&[1,2,3,4],&[1.;4])?;
        drop(g);
        signal.teardown(d);
        Ok(values)
    };
    let base=logits(&s)?;
    s.adapter=root.join("phone-smol.zip");
    let adapted=logits(&s)?;
    let different=base.iter().zip(&adapted).filter(|(a,b)|a.to_bits()!=b.to_bits()).count();
    eprintln!("{different} differing adapted logits");
    ensure!(different>0,"No adapter logit differences");
    s.adapter.clear();
    assert_eq!(base,logits(&s)?);
    Ok(())
}
