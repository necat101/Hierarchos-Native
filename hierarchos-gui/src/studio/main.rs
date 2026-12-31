#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
#[path = "../../../shared/chat_template.rs"]
mod chat_template;
#[path = "../../../shared/dataset_stream.rs"]
mod dataset_stream;
#[path = "../../../shared/studio_training.rs"]
mod studio_training;
#[path = "../../../shared/estimate.rs"]
mod estimate;
#[path = "../../../shared/adapter_identity.rs"]
mod adapter_identity;
#[path = "../../../shared/peft_capability.rs"]
mod peft_capability;
#[path = "../../../shared/hf_acquisition.rs"]
mod hf_acquisition;
mod data;
mod engine;
mod hf;
mod portable;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod failure_tests;
#[cfg(test)]
mod shard_contract_tests;
// Authoritative duplicate-aware shard-index reader shared with the Android
// native (`hierarchos-android/native/src/lib.rs`). Desktop local model
// admission (`data::weight_layout`) and HF acquisition planning
// (`shared/hf_acquisition.rs`) both call this production module.
#[path = "../../../shared/shard_index.rs"]
mod shard_index;
use chat_template::ChatMessage;
use data::*;
use eframe::egui::{self, *};
use engine::*;
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

const MINT: Color32 = Color32::from_rgb(111, 225, 197);
const INK: Color32 = Color32::from_rgb(12, 36, 38);
const NAV: [&str; 9] = [
    "Overview",
    "Models",
    "Chat",
    "Datasets",
    "Training",
    "Checkpoints",
    "Devices",
    "Performance",
    "Settings",
];
fn accent(ui: &Ui) -> Color32 {
    if ui.visuals().dark_mode {
        MINT
    } else {
        Color32::from_rgb(0, 107, 92)
    }
}
fn title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(19.).strong());
}
fn note(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).weak().size(14.));
}
/// Shorten long unbroken text (names, paths) to a bounded single-line label.
/// The full value stays available in the hover tooltip and accessible name.
fn elide(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let head = (keep * 3) / 4;
    let tail = keep - head;
    let mut out: String = text.chars().take(head).collect();
    out.push('…');
    if tail > 0 {
        out.extend(text.chars().skip(count - tail));
    }
    out
}
/// Error text uses the theme error colour (WCAG AA, see the visuals override
/// in `update`) and the explicit word "Error" so colour is never the only cue.
fn error_label(ui: &mut Ui, text: impl Into<String>) {
    let text = text.into();
    ui.add(
        Label::new(RichText::new(format!("Error · {text}")).color(ui.visuals().error_fg_color))
            .wrap(),
    );
}
/// Long single-line value (path, name) elided with the full value on hover.
fn elided(ui: &mut Ui, text: &str, max_chars: usize) -> Response {
    let shown = elide(text, max_chars);
    let response = ui.add(
        Label::new(RichText::new(&shown).weak().size(14.)).truncate(),
    );
    if shown != text {
        response.on_hover_text(text)
    } else {
        response
    }
}
fn primary(ui: &mut Ui, text: &str, enabled: bool) -> bool {
    ui.add_enabled(
        enabled,
        Button::new(RichText::new(text).strong().color(INK))
            .fill(MINT)
            .min_size(vec2(118., 37.)),
    )
    .clicked()
}
fn card(ui: &mut Ui, content: impl FnOnce(&mut Ui)) {
    Frame::group(ui.style())
        .fill(ui.visuals().panel_fill)
        .corner_radius(12)
        .inner_margin(18)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            content(ui)
        });
}
fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
fn size(n: u64) -> String {
    if n >= 1024 * MIB {
        format!("{:.2} GiB", n as f64 / (1024 * MIB) as f64)
    } else {
        format!("{:.2} MiB", n as f64 / MIB as f64)
    }
}
fn params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2} B parameters", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2} M parameters", n as f64 / 1e6)
    } else {
        format!("{n} parameters")
    }
}
fn short(value: &str) -> String {
    value.chars().take(12).collect()
}
fn number<T: emath::Numeric>(
    ui: &mut Ui,
    label: &str,
    n: &mut T,
    range: std::ops::RangeInclusive<T>,
) {
    ui.horizontal(|ui| {
        let l = ui.label(label);
        ui.add(DragValue::new(n).range(range).speed(1.))
            .labelled_by(l.id);
    });
}
fn logo(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(35., 36.), Sense::hover());
    for i in (0..3).rev() {
        let c = r.center() + vec2(0., i as f32 * 6. - 6.);
        let points = [vec2(-16., 0.), vec2(0., -8.), vec2(16., 0.), vec2(0., 8.)]
            .map(|p| p + c.to_vec2())
            .map(|v| v.to_pos2());
        ui.painter().add(Shape::convex_polygon(
            points.to_vec(),
            [
                MINT,
                Color32::from_rgb(43, 170, 158),
                Color32::from_rgb(24, 112, 116),
            ][i],
            Stroke::NONE,
        ));
    }
}
#[derive(Default)]
struct Chat {
    id: u64,
    turns: Vec<(String, String)>,
    input: String,
    // Prompt and, for Regenerate, the previous turn kept until the job succeeds.
    pending: Option<(String, Option<(String, String)>)>,
    system: String,
    /// Use the package chat template when the checkpoint provides one.
    use_template: bool,
    /// Raw completion mode only: prefix turns with plain User/Assistant labels.
    format: bool,
}
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct SavedChat {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    title: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    format: bool,
    #[serde(default)]
    use_template: Option<bool>,
    #[serde(default)]
    turns: Vec<(String, String)>,
    #[serde(default)]
    updated: u64,
}
const CHAT_BYTES: usize = 4 * 1024 * 1024;
fn chats_path(root: &Path) -> PathBuf {
    root.join("chats.json")
}
fn load_chats(root: &Path) -> Vec<SavedChat> {
    let Ok(bytes) = read(&chats_path(root), CHAT_BYTES as u64) else {
        return vec![]
    };
    let mut list: Vec<SavedChat> = serde_json::from_slice(&bytes).unwrap_or_default();
    list.retain(|c| c.id != 0 && !c.turns.is_empty() && !c.title.trim().is_empty());
    list.sort_by(|a, b| b.updated.cmp(&a.updated));
    list.truncate(24);
    list
}
fn trim_turns(turns: &mut Vec<(String, String)>) {
    while turns.len() > 40 {
        turns.remove(0);
    }
    while turns.len() > 1
        && turns.iter().map(|(q, a)| q.len() + a.len() + 16).sum::<usize>() > 512 * 1024
    {
        turns.remove(0);
    }
}
fn save_chats(root: &Path, chats: &[SavedChat]) -> anyhow::Result<()> {
    let mut list = chats.to_vec();
    list.sort_by(|a, b| b.updated.cmp(&a.updated));
    list.truncate(24);
    for c in &mut list {
        trim_turns(&mut c.turns);
    }
    loop {
        let bytes = serde_json::to_vec(&list)?;
        if bytes.len() <= CHAT_BYTES || list.len() <= 1 {
            return atomic_file(&chats_path(root), &bytes)
        }
        list.pop();
    }
}
impl Chat {
    fn from_saved(c: SavedChat) -> Self {
        Self {
            id: c.id,
            turns: c.turns,
            input: String::new(),
            pending: None,
            system: c.system,
            use_template: c.use_template.unwrap_or(true),
            format: c.format,
        }
    }
    fn messages(&self, input: &str) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        if !self.system.trim().is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: self.system.clone(),
            });
        }
        for (q, a) in &self.turns {
            messages.push(ChatMessage {
                role: "user".into(),
                content: q.clone(),
            });
            messages.push(ChatMessage {
                role: "assistant".into(),
                content: a.clone(),
            });
        }
        messages.push(ChatMessage {
            role: "user".into(),
            content: input.to_owned(),
        });
        messages
    }
    fn transcript(&self) -> String {
        let mut t = self.system.clone();
        if !t.is_empty() {
            t.push('\n')
        }
        for (q, a) in &self.turns {
            t.push_str(&format!("User: {q}\nAssistant: {a}\n"))
        }
        t
    }
}
struct Studio {
    worker: Worker,
    settings: Settings,
    page: usize,
    chat: Chat,
    chats: Vec<SavedChat>,
    chat_confirm: bool,
    notice: String,
    confirm: Option<PathBuf>,
    resume: Option<PathBuf>,
    importing: bool,
    closing: bool,
    saving: bool,
    edit_path: String,
    adapter_path: String,
    hf_repo: String,
    hf_revision: String,
    hf_acquiring: bool,
}
impl Studio {
    fn new(root: PathBuf) -> anyhow::Result<Self> {
        let (settings, notice) = match Settings::restore(&root) {
            Ok(s) => (s, String::new()),
            Err(e) => (Settings::default(), format!("Settings unavailable · {e}")),
        };
        let worker = Worker::start(root.clone())?;
        let chats = load_chats(&root);
        let chat = chats.first().cloned().map(Chat::from_saved).unwrap_or_default();
        let adapter_path = settings.adapter.display().to_string();
        worker.submit(Job::Discover, &settings);
        Ok(Self {
            worker,
            settings,
            notice,
            page: 0,
            chat,
            chats,
            chat_confirm: false,
            confirm: None,
            resume: None,
            importing: false,
            closing: false,
            saving: false,
            edit_path: String::new(),
            adapter_path,
            hf_repo: String::new(),
            hf_revision: String::new(),
            hf_acquiring: false,
        })
    }
    fn run(&mut self, j: Job) -> bool {
        if !self.worker.submit(j, &self.settings) {
            self.notice = "Wait for the current job to finish.".into();
            return false;
        }
        self.notice.clear();
        true
    }
    fn import(&mut self, path: PathBuf) {
        if self.run(Job::Import(path)) {
            self.importing = true;
            self.resume = None;
        }
    }
    fn hf_acquire(&mut self) {
        let repo = self.hf_repo.trim().to_owned();
        let revision = self.hf_revision.trim().to_owned();
        if repo.is_empty() {
            self.notice = "Enter a Hugging Face repository identifier such as owner/model.".into();
            return;
        }
        if self.run(Job::HfAcquire { repo, revision }) {
            self.hf_acquiring = true;
            self.importing = false;
            self.resume = None;
        }
    }
    fn hf_check(&mut self) {
        let repo = self.hf_repo.trim().to_owned();
        let revision = self.hf_revision.trim().to_owned();
        if repo.is_empty() {
            self.notice = "Enter a Hugging Face repository identifier such as owner/model.".into();
            return;
        }
        self.run(Job::HfPlan { repo, revision });
    }
    fn send(&mut self, retry: bool, v: &View) {
        let old = if retry { self.chat.turns.pop() } else { None };
        let input = old
            .as_ref()
            .map(|(q, _)| q.clone())
            .unwrap_or_else(|| self.chat.input.clone());
        if input.trim().is_empty() {
            if let Some(prev) = old {
                self.chat.turns.push(prev);
            }
            self.notice = "Enter a prompt.".into();
            return;
        }
        let templated = v
            .model
            .as_ref()
            .is_some_and(|m| m.chat_template.is_some() && self.chat.use_template);
        // Template rendering is deferred to the worker thread (Job::GenerateChat)
        // so a costly conversation cannot block the UI; validation errors come
        // back as a failed job and sync() restores the pending turn.
        let submitted = if templated {
            self.run(Job::GenerateChat {
                messages: self.chat.messages(&input),
                raw: String::new(),
                use_template: true,
            })
        } else {
            self.run(Job::Generate {
                prompt: self.raw_prompt(&input),
                template: false,
            })
        };
        if submitted {
            self.chat.pending = Some((input, old));
            if !retry {
                self.chat.input.clear()
            }
        } else if let Some(prev) = old {
            self.chat.turns.push(prev)
        }
    }
    fn raw_prompt(&self, input: &str) -> String {
        let mut prompt = self.chat.transcript();
        if self.chat.format {
            prompt.push_str(&format!("User: {input}\nAssistant:"))
        } else {
            prompt.push_str(input)
        }
        prompt
    }
    fn model_label(&self, v: &View) -> String {
        v.model
            .as_ref()
            .map(|m| name(&m.path))
            .unwrap_or_else(|| "No model selected".into())
    }
    fn persist_chat(&mut self) {
        if self.chat.turns.is_empty() {
            return;
        }
        if self.chat.id == 0 {
            self.chat.id = stamp() as u64;
        }
        trim_turns(&mut self.chat.turns);
        let title: String = self.chat.turns[0].0.trim().chars().take(48).collect();
        if title.is_empty() {
            return;
        }
        let snap = SavedChat {
            id: self.chat.id,
            title,
            system: self.chat.system.clone(),
            format: self.chat.format,
            use_template: Some(self.chat.use_template),
            turns: self.chat.turns.clone(),
            updated: stamp() as u64,
        };
        if let Some(existing) = self.chats.iter_mut().find(|c| c.id == snap.id) {
            *existing = snap;
        } else {
            self.chats.push(snap);
        }
        self.chats.sort_by(|a, b| b.updated.cmp(&a.updated));
        self.chats.truncate(24);
        match save_chats(&self.worker.root, &self.chats) {
            Ok(()) => self.chats = load_chats(&self.worker.root),
            Err(e) => self.notice = format!("Conversation could not be saved · {e}"),
        }
    }
    fn new_chat(&mut self) {
        if self.chat.pending.is_some() {
            return;
        }
        self.persist_chat();
        self.chat = Chat::default();
        self.chat_confirm = false;
    }
    fn open_chat(&mut self, id: u64) {
        if self.chat.pending.is_some() {
            return;
        }
        if id == 0 {
            self.new_chat();
            return;
        }
        if id == self.chat.id {
            return;
        }
        self.persist_chat();
        if let Some(c) = self.chats.iter().find(|c| c.id == id).cloned() {
            self.chat = Chat::from_saved(c);
            self.chat_confirm = false;
        }
    }
    fn delete_chat(&mut self) {
        let id = self.chat.id;
        if id != 0 {
            self.chats.retain(|c| c.id != id);
            if let Err(e) = save_chats(&self.worker.root, &self.chats) {
                self.notice = format!("Conversation could not be deleted · {e}");
            } else {
                self.notice = "Conversation deleted from this computer.".into();
            }
        }
        self.chat = Chat::default();
        self.chat_confirm = false;
    }
    fn home(&mut self, ui: &mut Ui, v: &View) {
        let ready = v.model.is_some();
        card(ui, |ui| {
            ui.colored_label(
                accent(ui),
                RichText::new("LOCAL WORKSPACE").strong().size(12.),
            );
            if ready {
                let home_name = self.model_label(v);
                ui.add(
                    Label::new(RichText::new(elide(&home_name, 48)).size(26.).strong())
                        .truncate(),
                )
                .on_hover_text(&home_name);
            } else {
                ui.label(
                    RichText::new("Start with a Hugging Face model")
                        .size(26.)
                        .strong(),
                );
            }
            note(
                ui,
                if v.loaded {
                    "Your model is in memory. Open Chat to generate a response."
                } else if ready {
                    "Load the selected model for chat, or prepare a dataset for fine-tuning."
                } else {
                    "Download a public model from Hugging Face, or import a local SafeTensors folder with config.json and tokenizer.json. Your files stay on this computer."
                },
            );
            ui.add_space(6.);
            ui.horizontal_wrapped(|ui| {
                if primary(
                    ui,
                    if v.loaded {
                        "Open chat"
                    } else if ready {
                        "Review & load"
                    } else {
                        "Download a model"
                    },
                    !v.phase.busy(),
                ) {
                    self.page = if v.loaded { 2 } else { 1 };
                }
                if !ready && !v.loaded {
                    if ui
                        .add_enabled(!v.phase.busy(), Button::new("Import a local model"))
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.import(path)
                        }
                    }
                }
                if ui.button("Prepare a dataset").clicked() {
                    self.page = 3
                }
            });
        });
        ui.columns(2, |cols| {
            card(&mut cols[0], |ui| {
                note(ui, "Compute device");
                title(
                    ui,
                    v.devices
                        .iter()
                        .find(|d| d.0 == self.settings.device)
                        .map(|d| d.1.as_str())
                        .unwrap_or("Select a device"),
                );
                if ui.link("Vulkan details").clicked() {
                    self.page = 6
                }
            });
            card(&mut cols[1], |ui| {
                note(ui, "Available host memory");
                title(
                    ui,
                    &if v.host > 0 {
                        size(v.host)
                    } else {
                        "Checking…".into()
                    },
                );
                note(
                    ui,
                    format!(
                        "Free storage  ·  {}",
                        v.space.map(size).unwrap_or_else(|| "Unknown".into())
                    ),
                );
            });
        });
        ui.add_space(5.);
        title(ui, "Recent activity");
        if v.history.is_empty() {
            note(ui, "Completed jobs will appear here.")
        }
        for item in v.history.iter().take(5) {
            ui.label(item);
        }
        if let Some((_, r, _)) = v.checkpoints.first() {
            if ui
                .link(format!(
                    "Latest checkpoint  ·  Step {}  ·  {}",
                    r.step,
                    name(&r.model)
                ))
                .clicked()
            {
                self.page = 5
            }
        }
    }
    fn models(&mut self, ui: &mut Ui, v: &View) {
        let free = !v.phase.busy() && !v.loaded;
        card(ui, |ui| {
            title(ui, "Download from Hugging Face");
            note(ui, "Enter a public repository identifier such as owner/model. Studio resolves the revision to an immutable commit, checks compatibility with the backend, downloads only the files the model loaders need over HTTPS, verifies them against that commit, and imports the result.");
            ui.horizontal_wrapped(|ui| {
                let row = ui.available_width();
                let field_label = ui.label("Repository");
                ui.add_enabled(
                    free,
                    TextEdit::singleline(&mut self.hf_repo)
                        .hint_text("owner/model")
                        .desired_width((row - 110.).max(140.)),
                )
                .labelled_by(field_label.id);
            });
            ui.horizontal_wrapped(|ui| {
                let row = ui.available_width();
                let field_label = ui.label("Revision");
                ui.add_enabled(
                    free,
                    TextEdit::singleline(&mut self.hf_revision)
                        .hint_text("main")
                        .desired_width((row - 90.).max(140.)),
                )
                .labelled_by(field_label.id);
            });
            let ready = free && !self.hf_repo.trim().is_empty();
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(ready, Button::new("Check repository"))
                    .clicked()
                {
                    self.hf_check();
                }
                if primary(ui, "Download & import", ready) {
                    self.hf_acquire();
                }
                if v.phase.busy()
                    && v.hf.active
                    && ui.add(Button::new("Cancel download")).clicked()
                {
                    self.worker.cancel();
                }
            });
            note(ui, "Public models need no credentials. Set HF_TOKEN only for gated or private repositories: the token is sent to huggingface.co only and is never saved. Repository Python code is never executed. Completed downloads are cached in Studio's data folder and reused after verification.");
            if v.phase.busy() && v.hf.active {
                match v.hf.total_bytes {
                    Some(total) if total > 0 => {
                        let fraction = (v.hf.downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32;
                        let w = ui.available_width();
                        ui.add(
                            ProgressBar::new(fraction)
                                .desired_width(w)
                                .show_percentage()
                                .animate(true),
                        );
                        ui.label(format!(
                            "{} of {} · {} of {} files · {}",
                            size(v.hf.downloaded),
                            size(total),
                            v.hf.files_done.min(v.hf.files_total),
                            v.hf.files_total.max(1),
                            v.hf.file.as_deref().unwrap_or("checking repository")
                        ));
                    }
                    _ => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(format!(
                                "{} · {} verified · {}",
                                size(v.hf.downloaded),
                                v.hf.files_done,
                                v.hf.file.as_deref().unwrap_or("checking repository")
                            ));
                        });
                    }
                }
                if !v.hf.message.is_empty() {
                    note(ui, format!("{} · {}", v.hf.phase, v.hf.message));
                }
            } else if !v.hf.message.is_empty() {
                let line = format!("{} · {}", v.hf.phase, v.hf.message);
                if v.hf.failed {
                    error_label(ui, line);
                } else {
                    ui.label(line);
                }
            }
            if v.hf.checked {
                if let Some(sha) = &v.hf.resolved_revision {
                    ui.label(format!(
                        "Repository   ·   {} @ {}   ·   requested {}",
                        v.hf.repository, sha, v.hf.requested_revision
                    ));
                }
                if let Some(c) = &v.hf.compatibility {
                    ui.label(format!("Compatibility   ·   {c}"));
                }
                if !v.hf.objectives.is_empty() {
                    ui.label(format!("Objectives   ·   {}", v.hf.objectives));
                }
                ui.label(format!(
                    "Training   ·   full {}   ·   LoRA {}",
                    if v.hf.full_training { "available" } else { "unavailable" },
                    if v.hf.lora { "available" } else { "unavailable" }
                ));
                ui.label(format!(
                    "Files   ·   {}   ·   {}   ·   {}",
                    v.hf.files_total,
                    if v.hf.sharded {
                        "sharded SafeTensors (index + shards)"
                    } else {
                        "single SafeTensors file"
                    },
                    v.hf.total_bytes.map(size).unwrap_or_else(|| "size not reported".into())
                ));
            }
            if !v.hf.warnings.is_empty() {
                note(ui, format!("Notes   ·   {}", v.hf.warnings));
            }
        });
        card(ui, |ui| {
            title(ui, "Local Hugging Face package");
            note(ui,"Use a folder with config.json, tokenizer.json and SafeTensors weights (model.safetensors, or model.safetensors.index.json with its shards). Import adds a reference and leaves the original files in place.");
            let ready = free && !self.edit_path.trim().is_empty();
            let folder_label = ui.label("Model folder");
            ui.horizontal_wrapped(|ui| {
                let row = ui.available_width();
                let entry = ui
                    .add_enabled(
                        free,
                        TextEdit::singleline(&mut self.edit_path)
                            .hint_text("Model folder path")
                            .desired_width((row - 280.).max(140.)),
                    )
                    .labelled_by(folder_label.id);
                if ui.add_enabled(free, Button::new("Browse folder…")).clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.edit_path = p.display().to_string();
                        self.import(p)
                    }
                }
                if primary(ui, "Import", ready)
                    || (ready && entry.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)))
                {
                    self.import(PathBuf::from(self.edit_path.trim()))
                }
            });
        });
        if let Some(m) = &v.model {
            card(ui, |ui| {
                let model_name = name(&m.path);
                let shown_name = elide(&model_name, 44);
                let heading = ui.add(
                    Label::new(RichText::new(&shown_name).size(19.).strong()).truncate(),
                );
                if shown_name != model_name {
                    heading.on_hover_text(&model_name);
                }
                let model_path = m.path.display().to_string();
                elided(ui, &model_path, 64);
                ui.label(format!(
                    "{}   ·   {}   ·   {}   ·   {}",
                    m.architecture,
                    m.precision,
                    params(m.params),
                    size(m.bytes)
                ));
                match (&m.source_repo, &m.source_revision) {
                    (Some(repo), Some(revision)) => ui.label(format!(
                        "Source   ·   Hugging Face {repo} @ {}   ·   requested {}",
                        short(revision),
                        m.source_requested.as_deref().unwrap_or("main")
                    )),
                    _ => ui.label("Source   ·   Local Hugging Face folder"),
                };
                if m.sharded {
                    ui.label("Weights   ·   Sharded SafeTensors (index + shards)");
                }
                ui.label(format!(
                    "Tokenizer ready   ·   {} vocabulary   ·   {} token model context",
                    m.vocab, m.context
                ));
                ui.label(format!("Conversation format   ·   {}", m.template_note));
                ui.label(format!("Training objective   ·   {}", m.objective));
                ui.label(format!(
                    "Full training   ·   {}",
                    if m.full_checkpoint {
                        "available · exact resume with optimizer state"
                    } else {
                        "weights only · warm start, no exact resume"
                    }
                ));
                ui.label(format!(
                    "LoRA training   ·   {}",
                    if m.peft { "available · portable adapter export" } else { "unavailable for this architecture or objective" }
                ));
                if m.peft {
                    ui.label(format!("Default LoRA targets   ·   {}", m.target));
                }
                let adapter_state = if self.settings.adapter.as_os_str().is_empty() {
                    String::new()
                } else {
                    format!(" · adapter {}", name(&self.settings.adapter))
                };
                ui.label(format!(
                    "Loading state   ·   {}",
                    if v.loaded {
                        format!("Loaded · {} weights{adapter_state}", v.mode)
                    } else {
                        "Selected · not loaded".into()
                    }
                ));
                ui.add_enabled_ui(free,|ui|{
                    ui.horizontal_wrapped(|ui|{
                        number(ui,"Context tokens",&mut self.settings.context,2..=m.context);
                        ui.checkbox(&mut self.settings.automatic,"Automatic mode");
                    });
                    ui.label(format!("Context range 2 to {} tokens (model maximum). Larger contexts load only when the memory check passes.",m.context));
                    if self.settings.automatic {
                        note(ui,"Automatic streams frozen weights when the resident estimate does not fit the device budget at load. Full training always loads resident weights.");
                    } else {
                        ui.checkbox(&mut self.settings.streamed,"Stream frozen weights from disk");
                    }
                    let context=self.settings.context.max(2);
                    let resident=m.estimate(context,1,None,false);
                    let streamed=m.estimate(context,1,None,true);
                    if m.objective!="causal_lm" {
                        ui.label(format!("Objective  ·  {}    Full checkpoint  ·  {}",m.objective,m.full_checkpoint));
                        ui.label(format!("Resident estimate at this length  ·  {}",size(resident)));
                        if m.peft {
                            ui.horizontal_wrapped(|ui|{
                                let adapter_label = ui.label("Prediction adapter");
                                ui.text_edit_singleline(&mut self.adapter_path)
                                    .labelled_by(adapter_label.id);
                                if ui.button("Choose ZIP…").clicked(){
                                    if let Some(p)=rfd::FileDialog::new().add_filter("Adapter ZIP",&["zip"]).pick_file(){
                                        self.adapter_path=p.display().to_string();
                                    }
                                }
                                if ui.button("Unload adapter").clicked(){self.adapter_path.clear();}
                            });
                        }
                        note(ui,"Open Datasets to validate records and Training to start a Vulkan job.");
                        return;
                    }
                    ui.label(format!("Chat load estimate at {context} tokens  ·  resident {}  ·  streamed {}",size(resident),size(streamed)));
                    let fits = |estimate: u64| -> &'static str {
                        if v.host == 0 {
                            "host memory not measured yet"
                        } else if estimate <= v.host {
                            "fits host memory"
                        } else {
                            "exceeds host memory"
                        }
                    };
                    ui.label(format!(
                        "Resource admission   ·   resident {} ({})   ·   streamed {} ({})   ·   driver headroom {}",
                        size(resident), fits(resident), size(streamed), fits(streamed),
                        v.stats.available.map(size).unwrap_or_else(|| "not measured".into())
                    ));
                    if v.host>0 && (resident>v.host || streamed>v.host) {
                        ui.colored_label(ui.visuals().warn_fg_color,format!("Host available {}. Reduce context, enable automatic or streamed weights, or choose a smaller model.",size(v.host)));
                    }
                    note(ui,"FP32 compute. Estimates cover known graph components; the device budget is checked when loading. Streaming also applies to LoRA. Some loaders still have a resident peak.");
                    let adapter_label = ui.label("Inference adapter (optional)");
                    ui.horizontal_wrapped(|ui| {
                        let row = ui.available_width();
                        ui.add(TextEdit::singleline(&mut self.adapter_path)
                            .hint_text("Exported LoRA folder for chat inference")
                            .desired_width((row - 170.).max(140.)))
                            .labelled_by(adapter_label.id);
                        if ui.button("Choose folder…").clicked(){
                            if let Some(p)=rfd::FileDialog::new().pick_folder(){
                                self.adapter_path=p.display().to_string();
                            }
                        }
                        if ui.button("Adapter ZIP…").clicked(){
                            if let Some(p)=rfd::FileDialog::new().add_filter("Adapter ZIP",&["zip"]).pick_file(){
                                self.adapter_path=p.display().to_string();
                            }
                        }
                        if ui.add_enabled(!self.adapter_path.trim().is_empty(),Button::new("Clear")).clicked(){
                            self.adapter_path.clear();
                        }
                    });
                    note(ui,"Reload the base model to apply or clear an adapter. Adapter inference uses the same Vulkan weights and the exported adapter tensors only.");
                });
                ui.horizontal_wrapped(|ui| {
                    if v.loaded {
                        if primary(ui, "Open chat", true) {
                            self.page = 2
                        }
                        if ui
                            .add_enabled(!v.phase.busy(), Button::new("Unload model"))
                            .clicked()
                        {
                            self.run(Job::Unload);
                        }
                    } else if m.objective!="causal_lm" {
                        if matches!(m.objective,"masked_lm"|"seq2seq") && primary(ui,"Run prediction",free){self.page=2;}
                        if primary(ui,"Open datasets",free) {self.page=3;}
                    } else if primary(ui, "Load model", free) {
                        self.settings.adapter = PathBuf::from(self.adapter_path.trim());
                        self.run(Job::Load);
                    }
                    if ui
                        .add_enabled(free, Button::new("Prepare dataset"))
                        .on_hover_text("Choose and validate a dataset, then configure training")
                        .clicked()
                    {
                        self.page = 3
                    }
                });
            });
        }
        title(ui, "Library");
        for path in self.settings.models.clone() {
            let full_path = path.display().to_string();
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(free, Button::new(elide(&name(&path), 36)))
                    .on_hover_text(&full_path)
                    .clicked()
                {
                    self.import(path.clone())
                }
                if ui
                    .add_enabled(free, Button::new("Forget"))
                    .on_hover_text("Remove from recent folders only")
                    .clicked()
                {
                    self.settings.models.retain(|p| p != &path)
                }
            });
        }
        if self.settings.models.is_empty() {
            note(ui, "Your most recent model folders will appear here.")
        }
        ui.collapsing("Architecture registry",|ui|{
            note(ui,"The runtime registry includes architectures that require other interfaces. Studio checks causal models during import and graph compatibility during load.");
            ui.label(hierarchos_vulkan::VulkanTransformerArchitecture::supported_hf_model_types().join("  ·  "));
        });
    }
    fn conversation(&mut self, ui: &mut Ui, v: &View) {
        if let Some(m)=v.model.as_ref().filter(|m|m.objective!="causal_lm"){
            if matches!(m.objective,"masked_lm"|"seq2seq"){
                let pair=m.objective=="seq2seq";
                title(ui,if pair {"Generate from source"}else{"Fill masked tokens"});
                note(ui,if pair {"Enter source text or a JSON array of token IDs."}else{"Include the model’s mask token in the text or a JSON array of token IDs."});
                ui.add(TextEdit::multiline(&mut self.chat.input).desired_width(f32::INFINITY));
                if pair {number(ui,"Output tokens",&mut self.settings.sampling.tokens,1..=m.context-1);}
                if primary(ui,if pair {"Generate"}else{"Predict"},!v.phase.busy()){
                    self.settings.adapter=if m.peft {PathBuf::from(self.adapter_path.trim())}else{PathBuf::new()};
                    self.run(Job::Predict(self.chat.input.clone()));
                }
                if v.phase.busy() && ui.button("Stop").clicked() {
                    self.worker.cancel();
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(!v.text.is_empty(), Button::new("Copy output")).clicked() {
                        ui.ctx().copy_text(v.text.clone());
                    }
                    if ui.add_enabled(!v.text.is_empty(), Button::new("Clear output")).clicked() {
                        self.run(Job::Clear);
                    }
                    if !v.text.is_empty() {
                        note(ui, format!("{} output tokens · model context {} tokens", v.tokens.len(), m.context));
                    }
                });
                ui.label(&v.text);
                ui.label(format!("Token IDs  {:?}",v.tokens));
            }else{note(ui,"This package has no Studio text generation workflow.")}
            return;
        }
        if !v.loaded {
            note(ui, "Load a model to start generating.");
            if ui.button("Go to Models").clicked() {
                self.page = 1
            }
        }
        let free = !v.phase.busy();
        ui.horizontal_wrapped(|ui| {
            let current_label = if self.chat.turns.is_empty() {
                "New chat".to_string()
            } else {
                self.chat.turns[0]
                    .0
                    .trim()
                    .chars()
                    .take(32)
                    .collect::<String>()
            };
            let mut switched = None;
            ui.add_enabled_ui(free, |ui| {
                ComboBox::from_id_salt("saved-chats")
                    .selected_text(current_label)
                    .width(220.)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(self.chat.turns.is_empty(), "New chat")
                            .clicked()
                        {
                            switched = Some(0)
                        }
                        for c in &self.chats {
                            let label = format!(
                                "{}  ·  {}",
                                c.title.chars().take(28).collect::<String>(),
                                c.turns.len()
                            );
                            if ui.selectable_label(c.id == self.chat.id, label).clicked() {
                                switched = Some(c.id)
                            }
                        }
                    });
            });
            if let Some(id) = switched {
                self.open_chat(id);
            }
            if ui
                .add_enabled(free && !self.chat.turns.is_empty(), Button::new("New chat"))
                .clicked()
            {
                self.new_chat();
            }
            if ui
                .add_enabled(
                    free && !self.chat.turns.is_empty(),
                    Button::new("Export text…"),
                )
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("conversation.txt")
                    .save_file()
                {
                    self.run(Job::Write(p, self.chat.transcript()));
                }
            }
            let can_delete = free
                && !self.chat.turns.is_empty()
                && (self.chat.id != 0 || self.chats.iter().any(|c| c.id == self.chat.id));
            if self.chat_confirm {
                if ui.button("Confirm delete").clicked() {
                    self.delete_chat();
                }
                if ui.button("Keep").clicked() {
                    self.chat_confirm = false;
                }
            } else if ui
                .add_enabled(can_delete, Button::new("Delete chat…"))
                .on_hover_text("Delete the selected conversation from this computer")
                .clicked()
            {
                self.chat_confirm = true;
            }
        });
        // Keep the token budget on its own wrapped row: inside the chat
        // header row it overflowed at enlarged application zoom in the
        // minimum 1100x790 test window (F3).
        ui.horizontal_wrapped(|ui| {
            number(
                ui,
                "New tokens",
                &mut self.settings.sampling.tokens,
                1..=v.model.as_ref().map_or(1_048_576, |m| m.context),
            );
        });
        let template_available = v.model.as_ref().is_some_and(|m| m.chat_template.is_some());
        ui.collapsing("Generation & prompt settings", |ui| {
            let s = &mut self.settings.sampling;
            ui.checkbox(&mut s.sample, "Sample tokens (off uses greedy decoding)");
            if s.sample {
                ui.add(Slider::new(&mut s.temperature, 0.01..=3.).text("Temperature"));
                ui.add(Slider::new(&mut s.p, 0.01..=1.).text("Top-p"));
                number(
                    ui,
                    "Top-k",
                    &mut s.k,
                    0..=v.model.as_ref().map_or(100000, |m| m.vocab),
                );
                number(ui, "Seed", &mut s.seed, 0..=u64::MAX);
            }
            ui.add(Slider::new(&mut s.repetition, 0.1..=3.).text("Repetition penalty"));
            if template_available {
                ui.checkbox(
                    &mut self.chat.use_template,
                    "Use model chat template from tokenizer_config.json",
                );
                if self.chat.use_template {
                    note(
                        ui,
                        "System, user and assistant turns are rendered with the package template. Generated text is stored as message content, never fed back with extra role tokens.",
                    );
                } else {
                    ui.colored_label(ui.visuals().warn_fg_color, "Raw completion mode · chat template disabled for this conversation");
                    ui.checkbox(
                        &mut self.chat.format,
                        "Prefix this turn with User and Assistant labels",
                    );
                }
            } else {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "Raw completion mode · this package has no supported chat template",
                );
                ui.checkbox(
                    &mut self.chat.format,
                    "Prefix this turn with User and Assistant labels",
                );
            }
            if let Some(m) = &v.model {
                note(ui, m.template_note.clone());
            }
            let system_label = ui.label("System message (optional)");
            ui.add(
                TextEdit::multiline(&mut self.chat.system)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .hint_text(if template_available && self.chat.use_template {
                        "Sent as the system message; leave empty to let the template choose"
                    } else {
                        "Optional instruction prepended to the prompt"
                    }),
            )
            .labelled_by(system_label.id);
        });
        card(ui, |ui| {
            ScrollArea::vertical()
                .id_salt("history")
                .stick_to_bottom(true)
                .max_height((ui.available_height() - 200.).clamp(170., 650.))
                .show(ui, |ui| {
                    if self.chat.turns.is_empty() && self.chat.pending.is_none() {
                        ui.add_space(28.);
                        title(ui, "What would you like to try?");
                        note(
                            ui,
                            "Conversations stay on this computer. Export copies the visible text.",
                        );
                        ui.add_space(28.);
                    }
                    for (q, a) in &self.chat.turns {
                        ui.strong("You");
                        ui.label(q);
                        ui.colored_label(accent(ui), "Assistant");
                        ui.label(a);
                        if ui.small_button("Copy answer").clicked() {
                            ui.ctx().copy_text(a.clone())
                        }
                        ui.separator();
                    }
                    if let Some((q, _)) = &self.chat.pending {
                        ui.strong("You");
                        ui.label(q);
                        ui.colored_label(accent(ui), "Assistant");
                        ui.label(&v.text);
                    }
                });
        });
        let message_label = ui.add(Label::new(RichText::new("Message").weak().size(13.)));
        let input = ui
            .add(
                TextEdit::multiline(&mut self.chat.input)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("Write a message…   Ctrl+Enter to send"),
            )
            .labelled_by(message_label.id);
        ui.horizontal_wrapped(|ui| {
            if primary(ui, "Generate", v.loaded && free)
                || (input.has_focus()
                    && free
                    && v.loaded
                    && ui.input(|i| i.modifiers.command && i.key_pressed(Key::Enter)))
            {
                self.send(false, v)
            }
            if ui
                .add_enabled(
                    v.loaded && free && !self.chat.turns.is_empty(),
                    Button::new("Regenerate"),
                )
                .clicked()
            {
                self.send(true, v)
            }
            if v.loaded && !free && !v.training && ui.button("Stop generating").clicked() {
                self.worker.cancel();
            }
            if v.stats.count > 0 {
                note(
                    ui,
                    format!(
                        "{} tokens   ·   {:.0} ms to first token",
                        v.stats.count, v.stats.first_ms
                    ),
                )
            }
        });
    }
    fn datasets(&mut self, ui: &mut Ui, v: &View) {
        let free = !v.phase.busy();
        card(ui, |ui| {
            title(ui, "JSON Lines");
            let objective=v.model.as_ref().map_or("",|m|m.objective);
            note(ui,match objective {
                "image_text"=>"One image per line. Supply normalized flat CHW pixel_values with text or input_ids. Image features are prepended unless placeholders are explicit. Optional image_mask, attention_mask and loss_mask.",
                "masked_lm"=>"Use input_ids and labels of equal length. Set ignored labels to -100. Optional attention_mask. Text requires a declared mask token.",
                "seq2seq"=>"Use source and target text or source_ids and target_ids. Optional source_attention_mask, decoder_attention_mask and loss_mask. Decoder inputs shift automatically.",
                _=>"One object per line. Map a field containing text or token IDs. Short rows are padded and masked."
            });
            if ui.add_enabled(free, Button::new("Choose JSONL…")).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("JSON Lines", &["jsonl", "ndjson"])
                    .pick_file()
                {
                    self.settings.dataset = path;
                    self.resume = None
                }
            }

            ui.horizontal_wrapped(|ui| {
                if objective=="seq2seq" {number(ui,"Source length",&mut self.settings.recipe.source_seq,1..=2048);}
                let field_label = ui.label("Field");
                ui.add(TextEdit::singleline(&mut self.settings.recipe.field).desired_width(110.))
                    .labelled_by(field_label.id);
                number(
                    ui,
                    "Sequence length",
                    &mut self.settings.recipe.seq,
                    2..=2048,
                );
            });
            if !self.settings.dataset.as_os_str().is_empty() {
                let dataset_path = self.settings.dataset.display().to_string();
                elided(ui, &dataset_path, 64);
            }
            if v.model.is_none() {
                note(ui, "Import a model to validate against its tokenizer.")
            }
            if primary(ui, "Validate file", free && v.model.is_some()) {
                self.run(Job::Validate);
            }
        });
        if let Some(ds) = &v.summary {
            card(ui, |ui| {
                title(
                    ui,
                    &format!(
                        "Last scan   ·   {} records   ·   {} invalid",
                        ds.records, ds.invalid
                    ),
                );
                ui.label(format!(
                    "{} tokens  ·  {}–{} per valid example",
                    ds.tokens, ds.min, ds.max
                ));
                for e in &ds.issues {
                    error_label(ui, e);
                }
                if !ds.preview.is_empty() {
                    note(ui, "First valid example");
                    ui.add(Label::new(&ds.preview).wrap());
                }
                if ds.invalid == 0 && ui.button("Configure training").clicked() {
                    self.page = 4
                }
            });
        }
    }
    fn training(&mut self, ui: &mut Ui, v: &View) {
        if v.model.is_none() {
            card(ui, |ui| {
                title(ui, "Select a model to train");
                note(ui, "Training fine-tunes the model selected on the Models page. Import or download a model, then choose a JSONL dataset.");
                if primary(ui, "Go to Models", !v.phase.busy()) {
                    self.page = 1;
                }
            });
        }
        if v.loaded {
            if ui
                .add_enabled(!v.phase.busy(), Button::new("Unload model to train"))
                .clicked()
            {
                self.run(Job::Unload);
            }
        }
        let free = !v.phase.busy() && !v.loaded;
        if v.training
            && v.phase.busy()
            && ui
                .button("Stop & save")
                .on_hover_text("Stop after the current step and save the last complete step")
                .clicked()
        {
            self.worker.cancel();
        }
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let title_text = self.model_label(v);
                let shown_title = elide(&title_text, 40);
                let heading = ui.add(
                    Label::new(RichText::new(&shown_title).size(19.).strong()).truncate(),
                );
                if shown_title != title_text {
                    heading.on_hover_text(&title_text);
                }
                if ui.button("Choose dataset").clicked() {
                    self.page = 3
                }
                let dataset_name = name(&self.settings.dataset);
                if !dataset_name.is_empty() {
                    ui.add(
                        Label::new(RichText::new(elide(&dataset_name, 32))).truncate(),
                    )
                    .on_hover_text(self.settings.dataset.display().to_string());
                }
            });
            if v.model.as_ref().is_some_and(|m|m.full_checkpoint)
                && ui.add_enabled(free,Button::new("Resume from checkpoint ZIP…")).clicked(){
                if let Some(p)=rfd::FileDialog::new().add_filter("Full checkpoint",&["zip"]).pick_file(){
                    self.settings.recipe.full=true;
                    self.resume=Some(p);
                }
            }
            if let Some(path) = &self.resume {
                ui.label(format!("Resuming {}", name(path)));
                if ui.button("Start fresh instead").clicked() {
                    self.resume = None
                }
            }
            ui.add_enabled_ui(free,|ui|{
                let r=&mut self.settings.recipe;
                let objective=v.model.as_ref().map_or("",|m|m.objective);
                ui.label(format!(
                    "Training objective  ·  {}",
                    if objective.is_empty() { "not selected" } else { objective }
                ));
                if objective=="seq2seq" {number(ui,"Source length",&mut r.source_seq,1..=2048);}
                let lora_block=v.model.as_ref().and_then(|m|m.lora_unavailable());
                if lora_block.is_some(){r.full=true;}
                ui.horizontal_wrapped(|ui|{
                    ui.add_enabled_ui(lora_block.is_none(),|ui|{ui.selectable_value(&mut r.full,false,"LoRA");});
                    ui.selectable_value(&mut r.full,true,"Full training");
                });
                if let Some(reason)=lora_block{note(ui,reason);}
                else if r.full{
                    note(ui,"Full training updates the model weights and generally needs more memory and time than LoRA. Supported architectures also save AdamW state for exact resume. Turn off streaming in Models.");
                    note(ui,"Export: a full checkpoint is a standalone model folder; a LoRA adapter is a smaller adapter folder that runs with the original base model.");
                }
                else{
                    note(ui,"LoRA trains a smaller adapter; the original base model is still required to use it. Full training updates the model weights and generally needs more memory and time.");
                    note(ui,"Export: a LoRA adapter is a portable folder that runs with the original base model on Desktop and Android; a full checkpoint is a standalone model folder.");
                    ui.horizontal_wrapped(|ui| {
                        number(ui,"Rank",&mut r.rank,1..=64);number(ui,"Alpha",&mut r.alpha,1..=256);
                        if let Some(m)=&v.model{ui.label(format!("Target  ·  {}",m.target));}
                    });
                }
                ui.horizontal_wrapped(|ui|{
                    number(ui,if objective=="seq2seq" {"Target length"}else{"Sequence length"},&mut r.seq,2..=2048);
                    number(ui,"Batch",&mut r.batch,1..=8);
                });
                ui.collapsing("Advanced settings", |ui| {
                    ui.horizontal_wrapped(|ui|{
                        number(ui,"Additional steps",&mut r.steps,1..=100000);
                        number(ui,"Save every",&mut r.interval,1..=100000);
                    });
                    ui.horizontal_wrapped(|ui|{
                        ui.label("AdamW learning rate");
                        ui.add(DragValue::new(&mut r.lr).speed(0.00001).fixed_decimals(6).range(0.000001..=0.01));
                    });
                    note(ui,"FP32 · file order repeats. Resume restores state exactly. Arithmetic can differ across GPUs.");
                });
                note(ui,"Stopping saves the last complete step.");
            });
            let recipe_error = v
                .model
                .as_ref()
                .and_then(|m| self.settings.recipe.validate(m).err().map(|e| format!("{e}")));
            if let (Some(m), None) = (&v.model, &recipe_error) {
                let r = &self.settings.recipe;
                let stream_train = self.settings.streamed && !self.settings.automatic && !r.full;
                let estimate = m.estimate(r.seq, r.batch, Some(r), stream_train);
                let lora_block = if r.full { None } else { m.lora_unavailable() };
                ui.label(format!(
                    "Resource check   ·   estimated working memory {} in {} mode   ·   host available {}",
                    size(estimate),
                    if stream_train { "streamed" } else { "resident" },
                    if v.host > 0 { size(v.host) } else { "checking…".into() }
                ));
                if lora_block.is_some() {
                    ui.colored_label(ui.visuals().warn_fg_color, format!("Capability restriction · {}", lora_block.unwrap()));
                }
                if v.host > 0 && estimate > v.host {
                    ui.colored_label(ui.visuals().warn_fg_color, "Resource restriction · the estimate exceeds host memory. Reduce batch or sequence length, use LoRA, or choose a smaller model. The worker checks the device budget before allocation.");
                }
                if r.full && self.settings.streamed && !self.settings.automatic {
                    ui.colored_label(ui.visuals().warn_fg_color, "Capability restriction · full training requires resident weights. Turn off explicit streaming in Models.");
                }
            }
            if let Some(error) = &recipe_error {
                error_label(ui, format!("Training settings: {error}"));
            }
            let can_start = free
                && v.model.is_some()
                && !self.settings.dataset.as_os_str().is_empty()
                && recipe_error.is_none();
            if primary(
                ui,
                if self.resume.is_some() {
                    "Resume training"
                } else {
                    "Start training"
                },
                can_start,
            ) {
                self.run(Job::Train(self.resume.clone()));
            }
            if !can_start && !v.phase.busy() {
                note(ui, "Start training needs a selected model, inference unloaded, and a dataset chosen on the Datasets page (Choose dataset).");
            }
            if v.model.is_some() && self.settings.dataset.as_os_str().is_empty() {
                note(ui, "Next step: use Choose dataset to select and validate a JSONL dataset.");
            }
            if !self.settings.dataset.as_os_str().is_empty() {
                let dataset_path = self.settings.dataset.display().to_string();
                ui.add(
                    Label::new(
                        RichText::new(format!("Dataset  ·  {}", elide(&dataset_path, 72)))
                            .weak()
                            .size(14.),
                    )
                    .truncate(),
                )
                .on_hover_text(&dataset_path);
            }
            let checkpoint_dir = self.settings.checkpoints(&self.worker.root).display().to_string();
            ui.add(
                Label::new(
                    RichText::new(format!(
                        "Checkpoints save to  ·  {}",
                        elide(&checkpoint_dir, 64)
                    ))
                    .weak()
                    .size(14.),
                )
                .truncate(),
            )
            .on_hover_text(&checkpoint_dir);
            note(ui, "After training: open Checkpoints to export the adapter or full model, prepare a resume, or import a checkpoint as a model in Models.");
        });
        if v.stats.total > 0 {
            let t = &v.stats;
            ui.add(
                ProgressBar::new(t.done as f32 / t.total as f32)
                    .text(format!("{} / {} steps", t.done, t.total)),
            );
            if let Some(last) = t.loss.back() {
                let r = &self.settings.recipe;
                let epoch = if t.records > 0 {
                    (t.step as u64 * r.batch as u64) / t.records
                } else {
                    0
                };
                let throughput = if t.step_ms > 0. {
                    (r.batch * r.seq) as f64 * 1000. / t.step_ms
                } else {
                    0.
                };
                title(
                    ui,
                    &format!(
                        "Loss  {last:.5}    ·    Step {}    ·    Epoch {}    ·    {:.1} tokens/s    ·    {:.1} ms/step",
                        t.step, epoch, throughput, t.step_ms
                    ),
                );
                let mut runtime = format!("Elapsed {:.1} s", t.elapsed_ms / 1000.);
                if v.phase.busy() && t.done > 0 && t.done < t.total && t.step_ms > 0. {
                    runtime.push_str(&format!(
                        "   ·   about {:.1} s remaining",
                        t.step_ms * (t.total - t.done) as f64 / 1000.
                    ));
                }
                if v.phase == Phase::Stopping {
                    runtime.push_str("   ·   Stop requested · saving the last complete step");
                }
                ui.label(runtime);
                if t.loss.len() > 1 {
                    let (rect, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 94.), Sense::hover());
                    let lo = t.loss.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = t.loss.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let points = t
                        .loss
                        .iter()
                        .enumerate()
                        .map(|(i, l)| {
                            pos2(
                                rect.left() + i as f32 * rect.width() / (t.loss.len() - 1) as f32,
                                rect.bottom() - ((l - lo) / (hi - lo).max(1e-8)) * rect.height(),
                            )
                        })
                        .collect();
                    ui.painter()
                        .add(Shape::line(points, Stroke::new(2., accent(ui))));
                    note(ui, format!("Recent loss range   {lo:.5} – {hi:.5}"));
                }
            }
        }
    }

    fn checkpoints(&mut self, ui: &mut Ui, v: &View) {
        note(ui,"Three artifact kinds: full optimizer-state checkpoints save weights plus AdamW moments and dataset position for exact resume; weights-only full checkpoints save model weights for warm start only; LoRA adapters save adapter tensors and optimizer state, can resume LoRA training exactly, and can run adapted inference. Studio ignores partial or incomplete folders.");
        if v.checkpoints.is_empty() {
            card(ui, |ui| {
                title(ui, "No complete checkpoints yet");
                note(ui, "Checkpoints appear here when a training run saves a step. Open Training to configure and start a run.");
                if primary(ui, "Open Training", !v.phase.busy()) {
                    self.page = 4;
                }
            });
        }
        for (path, r, bytes) in &v.checkpoints {
            let has_full_checkpoint = r.recipe.full
                && path
                    .join(hierarchos_vulkan::FULL_TRAINING_CHECKPOINT_MANIFEST_FILE)
                    .is_file();
            card(ui, |ui| {
                let model_name = name(&r.model);
                let card_title = format!(
                    "{}  ·  Step {}  ·  {}",
                    elide(&model_name, 32),
                    r.step,
                    if has_full_checkpoint {
                        "Weights + optimizer"
                    } else if r.recipe.full {
                        "Weights"
                    } else {
                        "LoRA + optimizer"
                    }
                );
                let heading = ui.add(
                    Label::new(RichText::new(elide(&card_title, 64)).size(19.).strong()).truncate(),
                );
                if card_title.chars().count() > 63 {
                    heading.on_hover_text(&card_title);
                }
                let dataset_name = name(&r.dataset);
                note(
                    ui,
                    format!(
                        "Loss {:.5}   ·   {}   ·   {}",
                        r.loss,
                        size(*bytes),
                        elide(&dataset_name, 36)
                    ),
                );
                let checkpoint_path = path.display().to_string();
                let details = ui.collapsing(elide(&checkpoint_path, 44), |ui| {
                    elided(ui, &checkpoint_path, 72);
                    ui.label(format!(
                        "Batch {}   ·   Length {}   ·   AdamW {}",
                        r.recipe.batch, r.recipe.seq, r.recipe.lr
                    ));
                    ui.label(format!(
                        "Objective {}   ·   Step {}   ·   Base model {}",
                        if r.objective.is_empty() { "not recorded" } else { &r.objective },
                        r.step,
                        elide(&model_name, 40)
                    ));
                    if !r.recipe.full {
                        ui.label(format!(
                            "LoRA rank {}   ·   Alpha {}   ·   Targets {}",
                            r.recipe.rank, r.recipe.alpha, r.target
                        ));
                    }
                    if let Some(weights) = r
                        .identity
                        .as_ref()
                        .and_then(|identity| identity.get("weights"))
                        .and_then(|weights| weights.as_str())
                    {
                        ui.label(format!("Base weights SHA-256  {}…", short(weights)));
                    }
                    ui.label(format!("Dataset SHA-256  {}", r.digest));
                    ui.label(if r.recipe.full {
                        if has_full_checkpoint { "Resume class · exact optimizer-state resume" } else { "Resume class · weights-only warm start" }
                    } else {
                        "Resume class · exact LoRA resume; attach to inference as an adapter"
                    });
                });
                details.header_response.on_hover_text(&checkpoint_path);
                ui.add_enabled_ui(!v.phase.busy(), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if (!r.recipe.full || has_full_checkpoint) && ui.button("Export portable ZIP to folder…").clicked(){
                            if let Some(dest)=rfd::FileDialog::new().pick_folder(){
                                self.run(Job::Portable(path.clone(),dest,!r.recipe.full));
                            }
                        }
                        if !r.recipe.full || has_full_checkpoint {
                            if ui
                                .add_enabled(!v.loaded, Button::new("Prepare resume"))
                                .clicked()
                            {
                                self.settings.recipe = r.recipe.clone();
                                self.settings.dataset = r.dataset.clone();
                                self.import(r.model.clone());
                                self.resume = Some(path.clone());
                                self.page = 4
                            }
                        }
                        if !r.recipe.full {
                            if ui.button("Export adapter to folder…").clicked() {
                                if let Some(dest) = rfd::FileDialog::new().pick_folder() {
                                    self.run(Job::Export(path.clone(), dest));
                                }
                            }
                        } else if ui
                            .add_enabled(!v.loaded, Button::new("Import as model"))
                            .on_hover_text("Add this checkpoint to Models as a model folder")
                            .clicked()
                        {
                            self.import(path.clone());
                            self.page = 1
                        }
                        if self.confirm.as_ref() == Some(path) {
                            if ui.button("Confirm move to Trash").clicked() {
                                self.run(Job::Archive(path.clone()));
                                self.confirm = None
                            }
                            if ui.button("Keep").clicked() {
                                self.confirm = None
                            }
                        } else if ui
                            .add_enabled(!v.loaded, Button::new("Move to Trash"))
                            .clicked()
                        {
                            self.confirm = Some(path.clone())
                        }
                    });
                });
            });
        }
    }
    fn devices(&mut self, ui: &mut Ui, v: &View) {
        note(
            ui,
            "Local Vulkan compute devices. Unload before changing devices.",
        );
        for (index, label, detail) in &v.devices {
            card(ui, |ui| {
                ui.add_enabled_ui(!v.loaded && !v.phase.busy(), |ui| {
                    ui.radio_value(
                        &mut self.settings.device,
                        *index,
                        RichText::new(label).size(18.).strong(),
                    );
                });
                ui.collapsing("Technical details", |ui| {
                    note(ui, detail);
                });
            });
        }
        if ui
            .add_enabled(
                !v.phase.busy() && !v.loaded,
                Button::new("Refresh inventory"),
            )
            .clicked()
        {
            self.run(Job::Discover);
        }
        self.memory(ui, v)
    }
    fn memory(&self, ui: &mut Ui, v: &View) {
        card(ui, |ui| {
            title(ui, "Memory at last check");
            if v.host > 0 {
                ui.label(format!("Host available   {}", size(v.host)));
            }
            ui.label(format!(
                "Driver-reported headroom   {}",
                v.stats
                    .available
                    .map(size)
                    .unwrap_or_else(|| "Unknown".into())
            ));
            if v.stats.estimate > 0 {
                ui.label(format!("Estimated components   {}", size(v.stats.estimate)));
                ui.label(format!(
                    "Vulkan buffers   {} at last sample   ·   {} peak",
                    size(v.stats.live as u64),
                    size(v.stats.peak as u64)
                ));
            }
            if let Some((live, pool, scratch)) = v.stats.teardown {
                ui.label(format!(
                    "After graph drop   {} buffers   ·   {} reusable   ·   {} free scratch",
                    size(live as u64),
                    size(pool as u64),
                    size(scratch as u64)
                ));
            }
            note(ui,"The estimate covers known components only. Device pools, staging and architecture-specific allocations can raise the peak.");
        })
    }
    fn performance(&self, ui: &mut Ui, v: &View) {
        let t = &v.stats;
        card(ui, |ui| {
            title(ui, "Latest measurements");
            if t.load_ms == 0. {
                note(ui, "Load a model to start measuring.")
            } else {
                ui.label(format!("Graph load   {:.1} ms", t.load_ms));
            }
            if t.count > 0 {
                ui.label(format!(
                    "{} input   ·   {} output   ·   {:.1} ms to first token",
                    t.prompt, t.count, t.first_ms
                ));
                if t.first_ms > 0. {
                    ui.label(format!(
                        "Prefill   {} tokens   ·   {:.2} tokens/s including graph entry",
                        t.prompt,
                        t.prompt as f64 * 1000. / t.first_ms
                    ));
                }
                let dt = t.generation_ms - t.first_ms;
                if t.count > 1 && dt > 0. {
                    ui.label(format!(
                        "Decode   {:.1} ms   ·   {:.2} tokens/s",
                        dt,
                        (t.count - 1) as f64 * 1000. / dt
                    ));
                }
                ui.label(format!("End-to-end   {:.1} ms", t.generation_ms));
            }
            if t.step_ms > 0. {
                ui.label(format!(
                    "Optimizer step   {:.2} ms   ·   Last save   {:.1} ms",
                    t.step_ms, t.save_ms
                ));
            }
            if let Some(ms) = t.cancel_ms {
                ui.label(format!("Last stop   {ms:.2} ms"));
            }
        });
        self.memory(ui, v);
        for job in &v.history {
            ui.label(job);
        }
    }
    fn preferences(&mut self, ui: &mut Ui, v: &View) {
        card(ui, |ui| {
            title(ui, "Appearance & privacy");
            ui.checkbox(&mut self.settings.light, "Light appearance");
            note(ui,"Only local paths, preferences and conversation text are saved on this computer. No usage reports are sent.");
            if ui.button("Forget recent models").clicked() {
                self.settings.models.clear()
            }
        });
        card(ui, |ui| {
            title(ui, "Resources");
            number(
                ui,
                "Optional budget (MiB)",
                &mut self.settings.limit,
                0..=u64::MAX,
            );
            note(ui,"Zero uses available host and driver memory. A nonzero budget further limits estimated use.");
            ui.label("Checkpoint folder");
            let settings_dir = self
                .settings
                .checkpoints(&self.worker.root)
                .display()
                .to_string();
            elided(ui, &settings_dir, 64);
            if ui
                .add_enabled(!v.phase.busy(), Button::new("Choose folder…"))
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new().pick_folder() {
                    self.settings.storage = p;
                    self.run(Job::Save);
                }
            }
            let prefs_dir = self.worker.root.display().to_string();
            ui.add(
                Label::new(
                    RichText::new(format!("Preferences   {}", elide(&prefs_dir, 56)))
                        .weak()
                        .size(14.),
                )
                .truncate(),
            )
            .on_hover_text(&prefs_dir);
        });
        if primary(ui, "Save preferences", !v.phase.busy()) {
            self.run(Job::Save);
        }
    }
    fn sync(&mut self, v: &View) {
        if v.phase.busy() {
            return;
        }
        if self.importing || self.hf_acquiring {
            self.importing = false;
            let acquired = self.hf_acquiring;
            self.hf_acquiring = false;
            if v.phase == Phase::Completed {
                if let Some(m) = &v.model {
                    self.chat = Chat::default();
                    self.chat_confirm = false;
                    self.adapter_path.clear();
                    self.settings.adapter.clear();
                    self.edit_path = m.path.display().to_string();
                    self.settings.models.retain(|p| p != &m.path);
                    self.settings.models.insert(0, m.path.clone());
                    self.settings.models.truncate(24);
                    self.settings.context = self.settings.context.min(m.context);
                    self.settings.sampling.tokens = self
                        .settings
                        .sampling
                        .tokens
                        .min((self.settings.context / 2).max(1));
                    self.settings.sampling.k = self.settings.sampling.k.min(m.vocab);
                    self.settings.recipe.seq = self.settings.recipe.seq.min(m.context);
                    self.settings.recipe.source_seq = self.settings.recipe.source_seq.min(m.context);
                    if !m.peft {self.settings.recipe.full=true;}
                    if acquired {
                        self.notice.clear();
                    }
                }
            } else {
                self.resume = None
            }
        }
        if let Some((q, old)) = self.chat.pending.take() {
            if v.phase == Phase::Failed || (v.phase == Phase::Cancelled && v.text.is_empty()) {
                self.chat.input = q;
                if let Some(prev) = old {
                    self.chat.turns.push(prev);
                }
            } else {
                self.chat.turns.push((q, v.text.clone()));
                if self.chat.turns.len() > 128 {
                    self.chat.turns.remove(0);
                    self.notice = "Keeping the latest 128 turns in this chat.".into();
                }
                self.persist_chat();
            }
        }
    }
}
impl eframe::App for Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let v = self.worker.view();
        self.sync(&v);
        if ctx.input(|i| i.viewport().close_requested()) && !self.closing {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.closing = true;
            if v.phase.busy() {
                self.worker.cancel()
            }
        }
        if self.closing && !v.phase.busy() {
            if self.saving {
                ctx.send_viewport_cmd(ViewportCommand::Close)
            } else {
                self.saving = self.run(Job::Save);
            }
        }
        if v.phase.busy() || self.closing || self.importing || self.chat.pending.is_some() {
            ctx.request_repaint_after(Duration::from_millis(33))
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) && v.phase.busy() {
            self.worker.cancel()
        }
        if ctx.style().visuals.dark_mode == self.settings.light {
            let mut visuals = if self.settings.light {
                Visuals::light()
            } else {
                Visuals::dark()
            };
            if !self.settings.light {
                visuals.panel_fill = Color32::from_rgb(29, 34, 42);
                visuals.window_fill = Color32::from_rgb(19, 23, 29);
                visuals.extreme_bg_color = Color32::from_rgb(14, 18, 23);
                visuals.widgets.inactive.bg_fill = Color32::from_rgb(45, 53, 63);
                visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(44, 53, 63);
                visuals.widgets.noninteractive.fg_stroke.color = Color32::from_rgb(222, 229, 236);
                visuals.selection.bg_fill = Color32::from_rgb(30, 82, 77);
                // WCAG AA error text: pure red on this panel measures 4.0:1;
                // this red measures 6.3:1. Warn text is 9.9:1 on the panel.
                visuals.error_fg_color = Color32::from_rgb(255, 122, 122);
                visuals.warn_fg_color = Color32::from_rgb(255, 204, 102);
            } else {
                // WCAG AA error text on light panels (7.3:1 on white) and
                // warn text (6.4:1 on white).
                visuals.error_fg_color = Color32::from_rgb(176, 0, 32);
                visuals.warn_fg_color = Color32::from_rgb(122, 74, 0);
            }
            ctx.set_visuals(visuals);
        }
        let status_text = if self.notice.is_empty() {
            v.status.clone()
        } else {
            self.notice.clone()
        };
        let error_status = v.phase == Phase::Failed || !self.notice.is_empty();
        TopBottomPanel::bottom("status")
            .frame(
                Frame::NONE
                    .fill(ctx.style().visuals.panel_fill)
                    .inner_margin(14),
            )
            .show(ctx, |ui| {
                let mut inline = false;
                ui.horizontal(|ui| {
                    if v.phase.busy() {
                        ui.spinner();
                        let stop = ui.button(if v.training { "Stop & save" } else { "Stop" });
                        let stop = if v.training {
                            stop.on_hover_text("Stop after the current step and save the last complete step")
                        } else {
                            stop
                        };
                        if stop.clicked() {
                            self.worker.cancel();
                        }
                    }
                    let color = if error_status {
                        ui.visuals().error_fg_color
                    } else {
                        accent(ui)
                    };
                    ui.colored_label(color, format!("{:?}", v.phase));
                    ui.separator();
                    // Keep short messages on the phase row. A longer message
                    // (for example an error naming a long path) moves to its
                    // own full-width wrapped row so it never clips at the left
                    // or right window edge at the 800x640 minimum size (F1/F5).
                    let font = TextStyle::Body.resolve(ui.style());
                    let text_width = ui
                        .painter()
                        .layout_no_wrap(
                            status_text.clone(),
                            font,
                            ui.visuals().text_color(),
                        )
                        .size()
                        .x;
                    if text_width <= ui.available_width() {
                        ui.label(status_text.clone());
                        inline = true;
                    }
                });
                if !inline {
                    let width = ui.available_width();
                    ui.allocate_ui_with_layout(
                        vec2(width, 0.0),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            ui.set_max_width(width);
                            ui.add(Label::new(status_text.clone()).wrap());
                        },
                    );
                }
            });
        SidePanel::left("nav")
            .exact_width(205.)
            .resizable(false)
            .frame(
                Frame::NONE
                    .fill(ctx.style().visuals.panel_fill)
                    .inner_margin(14),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    logo(ui);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.;
                        ui.label(RichText::new("Hierarchos").size(20.).strong());
                        ui.colored_label(
                            accent(ui),
                            RichText::new("S T U D I O").size(11.).strong(),
                        );
                    });
                });
                ui.add_space(8.);
                // Scroll the navigation list when the window is short, so it
                // never overlaps the model and runtime footer at the bottom.
                // Reserve the height the footer really needs (separator plus
                // two lines, or three with an adapter) so the last entry is
                // not clipped at the minimum window size.
                let footer_reserve =
                    if self.settings.adapter.as_os_str().is_empty() { 84. } else { 108. };
                ScrollArea::vertical()
                    .id_salt("nav")
                    .auto_shrink([false, false])
                    .max_height((ui.available_height() - footer_reserve).max(96.))
                    .show(ui, |ui| {
                        for (i, &name) in NAV.iter().enumerate() {
                            if let Some(group) = match i {
                                0 => Some("WORKSPACE"),
                                3 => Some("FINE-TUNING"),
                                6 => Some("SYSTEM"),
                                _ => None,
                            } {
                                ui.add_space(5.);
                                ui.label(RichText::new(group).weak().strong().size(11.));
                            }
                            let current = i == self.page;
                            let text = RichText::new(name).size(15.);
                            let text = if current {
                                text.color(accent(ui)).strong()
                            } else {
                                text
                            };
                            if ui
                                .add_sized(
                                    [ui.available_width(), 34.],
                                    Button::selectable(current, text),
                                )
                                .clicked()
                            {
                                self.page = i
                            }
                        }
                    });
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    // One bounded line per footer entry: long model or adapter
                    // names must never grow the footer into the navigation
                    // list. The full value stays on hover and to screen readers.
                    let model_full = self.model_label(&v);
                    ui.add(
                        Label::new(RichText::new(elide(&model_full, 24)).size(14.).strong())
                            .truncate(),
                    )
                    .on_hover_text(&model_full);
                    ui.colored_label(
                        accent(ui),
                        if v.loaded {
                            if v.mode == "streamed" {
                                "Loaded  ·  streamed weights"
                            } else {
                                "Loaded  ·  resident weights"
                            }
                        } else if v.model.is_some() {
                            "Selected  ·  not loaded"
                        } else {
                            "Local  ·  Vulkan"
                        },
                    );
                    if !self.settings.adapter.as_os_str().is_empty() {
                        let adapter_name = name(&self.settings.adapter);
                        let adapter_full = self.settings.adapter.display().to_string();
                        ui.add(
                            Label::new(RichText::new(format!(
                                "Adapter  ·  {}",
                                elide(&adapter_name, 18)
                            )))
                            .truncate(),
                        )
                        .on_hover_text(&adapter_full);
                    }
                    ui.separator();
                });
            });
        CentralPanel::default()
            .frame(
                Frame::NONE
                    .fill(ctx.style().visuals.window_fill)
                    .inner_margin(26),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 12.;
                ScrollArea::vertical()
                    .id_salt(self.page)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(RichText::new(NAV[self.page]).size(30.).strong());
                        ui.add_enabled_ui(!self.closing, |ui| match self.page {
                            0 => self.home(ui, &v),
                            1 => self.models(ui, &v),
                            2 => self.conversation(ui, &v),
                            3 => self.datasets(ui, &v),
                            4 => self.training(ui, &v),
                            5 => self.checkpoints(ui, &v),
                            6 => self.devices(ui, &v),
                            7 => self.performance(ui, &v),
                            _ => self.preferences(ui, &v),
                        });
                    });
            });
        if self.worker.view().phase != v.phase || self.importing || self.chat.pending.is_some() {
            ctx.request_repaint_after(Duration::from_millis(33))
        }
    }
}
fn style(ctx: &egui::Context) {
    ctx.set_visuals(Visuals::light());
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = vec2(10., 6.);
        s.spacing.button_padding = vec2(13., 8.);
        s.spacing.interact_size.y = 31.;
        s.text_styles
            .insert(TextStyle::Body, FontId::proportional(15.));
        s.text_styles
            .insert(TextStyle::Button, FontId::proportional(15.));
    });
}
fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1100., 790.])
            .with_min_inner_size([800., 640.]),
        ..Default::default()
    };
    eframe::run_native(
        "Hierarchos Studio",
        options,
        Box::new(|cc| {
            style(&cc.egui_ctx);
            let root = dirs::data_local_dir()
                .ok_or("No local application storage")?
                .join("Hierarchos/Studio");
            Ok(Box::new(Studio::new(root)?))
        }),
    )
}
