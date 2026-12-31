//! Android qualification adapter. No desktop selector or shader substitutions.
use super::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const LIMIT: usize = 8192;

#[cfg(feature = "diagnostics")]
thread_local! {
    static LIVE: std::cell::RefCell<Option<Vec<(std::sync::Weak<GpuBufferAllocation>,
        &'static std::panic::Location<'static>)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "diagnostics")]
pub fn begin_inventory() {
    LIVE.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
}

#[cfg(feature = "diagnostics")]
pub(super) fn track(buffer: &GpuBuffer, site: &'static std::panic::Location<'static>) {
    LIVE.with(|slot| {
        if let Some(rows) = slot.borrow_mut().as_mut() {
            rows.push((Arc::downgrade(&buffer.allocation), site));
        }
    });
}

#[cfg(feature = "diagnostics")]
pub fn take_inventory() -> Value {
    LIVE.with(|slot| Value::Array(slot.take().unwrap_or_default().into_iter()
        .filter_map(|(weak, site)| {
            let b = GpuBuffer { allocation: weak.upgrade()? };
            let r = b.buffer_region_key();
            Some(json!({"file":site.file().rsplit(['/', '\\']).next()?,
                "line":site.line(), "region":[r.buffer,r.offset,r.size]}))
        }).collect()))
}

// Diagnostic-only bounded copies in the producer command buffer, before any alias
// can be reused. The synchronous Android worker reads them after completion.
//
// A window is opened only by an explicit admitted request. It copies the
// bindings of a bounded run of completed dispatches, so one narrow backward
// region can be observed without dumping the whole model. Nothing here selects
// a kernel, changes a pipeline or alters arithmetic: the copies are recorded
// after the dispatch in the same command buffer, so they read the state that
// dispatch produced and cannot be seen by it.
#[cfg(feature = "diagnostics")]
mod operands {
    use super::*;
    use std::cell::RefCell;
    use anyhow::ensure;

    /// Admission string a request must carry to open a window. Ordinary
    /// execution never records operands, so there is no implicit default.
    pub const ADMISSION: &str = "backward-operand-window";
    const MAX_DISPATCHES: usize = 256;
    const MAX_WORDS: usize = 1_048_576;
    const MAX_BINDING_WORDS: usize = 65_536;

    /// Which bindings a window copies, taken from the pipeline's own access
    /// declaration and never from a source filename.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Roles {
        All,
        Read,
        Write,
    }

    impl Roles {
        pub fn parse(name: &str) -> Result<Self> {
            match name {
                "all" => Ok(Self::All),
                "read" => Ok(Self::Read),
                "write" => Ok(Self::Write),
                _ => bail!("Unknown operand role filter"),
            }
        }

        fn admits(self, access: &BindingAccess) -> bool {
            match self {
                Self::All => true,
                Self::Read => matches!(access, BindingAccess::ReadOnly | BindingAccess::ReadWrite),
                Self::Write => matches!(access, BindingAccess::WriteOnly | BindingAccess::ReadWrite),
            }
        }
    }

    fn role(access: &BindingAccess) -> &'static str {
        match access {
            BindingAccess::ReadOnly => "read",
            BindingAccess::WriteOnly => "write",
            BindingAccess::ReadWrite => "both",
            BindingAccess::MayWrite => "maybe",
        }
    }

    /// One logical tensor declared for this window. Declarations are supplied by
    /// the request and are never guessed from a buffer size. Each declaration
    /// names the dispatch, operation or binding it describes. The label
    /// `source = request-declared` in every row keeps that trust boundary
    /// explicit: this is caller metadata, validated against the physical
    /// region, not metadata re-derived from SPIR-V.
    #[derive(Clone, Default)]
    pub struct Declaration {
        pub dispatch: Option<u64>,
        pub operation: Option<String>,
        pub occurrence: Option<usize>,
        pub binding: Option<usize>,
        pub architecture: Option<String>,
        pub layer: Option<usize>,
        pub tensor: Option<String>,
        pub parameter: Option<String>,
        pub operand_role: Option<String>,
        pub producer: Option<String>,
        pub consumer: Option<String>,
        pub step: Option<u64>,
        pub microbatch: Option<u64>,
        pub shape: Option<Vec<usize>>,
        pub stride: Option<Vec<usize>>,
        pub element_bytes: usize,
        pub packing: Option<String>,
    }

    impl Declaration {
        pub fn parse(value: &Value) -> Result<Self> {
            let object = value
                .as_object()
                .context("an operand declaration must be an object")?;
            const KEYS: [&str; 17] = [
                "dispatch", "operation", "occurrence", "binding", "architecture", "layer",
                "tensor", "parameter", "role", "producer", "consumer", "step", "microbatch",
                "shape", "stride", "elementBytes", "packing",
            ];
            if let Some(key) = object.keys().find(|key| !KEYS.contains(&key.as_str())) {
                bail!("unknown operand declaration key {key}");
            }
            let uint = |key: &str| -> Result<Option<u64>> {
                match object.get(key) {
                    None | Some(Value::Null) => Ok(None),
                    Some(value) => value
                        .as_u64()
                        .map(Some)
                        .with_context(|| format!("operand declaration {key} must be an unsigned integer")),
                }
            };
            let text = |key: &str| -> Result<Option<String>> {
                match object.get(key) {
                    None | Some(Value::Null) => Ok(None),
                    Some(value) => {
                        let text = value
                            .as_str()
                            .with_context(|| format!("operand declaration {key} must be a string"))?;
                        ensure!(!text.is_empty() && text.len() <= 160,
                            "operand declaration {key} is empty or too long");
                        Ok(Some(text.to_owned()))
                    }
                }
            };
            let dispatch = uint("dispatch")?;
            let operation = text("operation")?;
            let occurrence = uint("occurrence")?.map(|value| value as usize);
            let binding = uint("binding")?.map(|value| value as usize);
            ensure!(dispatch.is_some() || operation.is_some() || binding.is_some(),
                "an operand declaration needs a dispatch, operation or binding selector");
            ensure!(!(dispatch.is_some() && operation.is_some()),
                "an operand declaration cannot use both dispatch and operation");
            ensure!(occurrence.is_none() || operation.is_some(),
                "an occurrence declaration needs an operation");
            ensure!(occurrence.is_none_or(|value| (1..=4096).contains(&value)),
                "operand declaration occurrence out of range");
            ensure!(binding.is_none_or(|value| value < 64),
                "operand declaration binding out of range");
            let shape = match object.get("shape") {
                None | Some(Value::Null) => None,
                Some(value) => {
                    let rows = value.as_array().context("operand declaration shape must be an array")?;
                    ensure!(!rows.is_empty() && rows.len() <= 8,
                        "operand declaration shape rank out of range");
                    let mut dims = Vec::with_capacity(rows.len());
                    let mut elements = 1usize;
                    for row in rows {
                        let dim = row.as_u64().context("operand declaration shape dimension")? as usize;
                        ensure!(dim > 0, "operand declaration shape has a zero dimension");
                        elements = elements.checked_mul(dim)
                            .context("operand declaration shape overflows")?;
                        dims.push(dim);
                    }
                    ensure!(elements <= MAX_WORDS, "operand declaration shape exceeds the word budget");
                    Some(dims)
                }
            };
            let stride = match object.get("stride") {
                None | Some(Value::Null) => None,
                Some(value) => {
                    let rows = value.as_array().context("operand declaration stride must be an array")?;
                    let dims = shape.as_ref().context("an operand declaration stride needs a shape")?;
                    ensure!(rows.len() == dims.len(), "operand declaration stride rank differs from its shape");
                    let mut strides = Vec::with_capacity(rows.len());
                    for row in rows {
                        let step = row.as_u64().context("operand declaration stride dimension")? as usize;
                        ensure!(step > 0 && step <= MAX_WORDS, "operand declaration stride out of range");
                        strides.push(step);
                    }
                    let elements: usize = dims.iter().product();
                    let span = dims.iter().zip(&strides)
                        .try_fold(1usize, |sum, (&dim, &step)| {
                            sum.checked_add((dim - 1).checked_mul(step)?)
                        })
                        .context("operand declaration stride overflows")?;
                    ensure!(span <= elements, "operand declaration stride exceeds its tensor");
                    Some(strides)
                }
            };
            let element_bytes = match object.get("elementBytes") {
                None | Some(Value::Null) => 4,
                Some(value) => value.as_u64().context("operand declaration elementBytes")? as usize,
            };
            ensure!(matches!(element_bytes, 1 | 2 | 4), "operand declaration elementBytes out of range");
            Ok(Self {
                dispatch,
                operation,
                occurrence,
                binding,
                architecture: text("architecture")?,
                layer: uint("layer")?.map(|value| value as usize),
                tensor: text("tensor")?,
                parameter: text("parameter")?,
                operand_role: text("role")?,
                producer: text("producer")?,
                consumer: text("consumer")?,
                step: uint("step")?,
                microbatch: uint("microbatch")?,
                shape,
                stride,
                element_bytes,
                packing: text("packing")?,
            })
        }

        fn matches_dispatch(&self, dispatch: u64, shader: &str, ordinal: usize) -> bool {
            if let Some(value) = self.dispatch {
                return value == dispatch;
            }
            if let Some(value) = self.operation.as_deref() {
                return value == shader && self.occurrence.unwrap_or(1) == ordinal;
            }
            true
        }

        fn matches_filter(&self, layer: Option<usize>, tensor: Option<&str>) -> bool {
            layer.is_none_or(|value| self.layer == Some(value))
                && tensor.is_none_or(|value| self.tensor.as_deref() == Some(value))
        }
    }

    /// A bounded window over completed backward dispatches. The selector uses
    /// identifiers the trace already carries: the operation (shader debug
    /// name), the dispatch ordinal of that operation, an absolute dispatch id,
    /// the pipeline that ran and the buffer regions it bound. Logical layer and
    /// tensor selectors filter the rows that carry a matching declaration.
    pub struct OperandWindow {
        pub trigger: Option<String>,
        pub occurrence: usize,
        pub dispatch: Option<u64>,
        pub dispatches: usize,
        pub words: usize,
        pub binding_words: usize,
        pub roles: Roles,
        pub layer: Option<usize>,
        pub tensor: Option<String>,
        pub declarations: Vec<Declaration>,
    }

    impl OperandWindow {
        /// The next `dispatches` completed dispatches, with no trigger.
        pub fn bounded(dispatches: usize) -> Result<Self> {
            Self::checked(None, 1, None, dispatches, MAX_WORDS, MAX_BINDING_WORDS, Roles::All)
        }

        /// Open at the `occurrence`-th completed dispatch of `trigger`.
        pub fn named(trigger: impl Into<String>, occurrence: usize, dispatches: usize) -> Result<Self> {
            Self::checked(
                Some(trigger.into()),
                occurrence,
                None,
                dispatches,
                MAX_WORDS,
                MAX_BINDING_WORDS,
                Roles::All,
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub fn checked(
            trigger: Option<String>,
            occurrence: usize,
            dispatch: Option<u64>,
            dispatches: usize,
            words: usize,
            binding_words: usize,
            roles: Roles,
        ) -> Result<Self> {
            ensure!(
                dispatches > 0 && dispatches <= MAX_DISPATCHES,
                "Operand window dispatch budget exceeded"
            );
            ensure!(words > 0 && words <= MAX_WORDS, "Operand window word budget exceeded");
            ensure!(
                binding_words > 0 && binding_words <= MAX_BINDING_WORDS,
                "Operand window binding budget exceeded"
            );
            ensure!(
                occurrence > 0 && occurrence <= 4096,
                "Operand window occurrence out of range"
            );
            ensure!(trigger.is_some() || dispatch.is_some() || occurrence == 1,
                "An occurrence selector needs a trigger");
            ensure!(!(trigger.is_some() && dispatch.is_some()),
                "An operand window cannot use both trigger and dispatch");
            ensure!(occurrence == 1 || trigger.is_some(),
                "An occurrence selector needs a trigger");
            Ok(Self {
                trigger,
                occurrence,
                dispatch,
                dispatches,
                words,
                binding_words,
                roles,
                layer: None,
                tensor: None,
                declarations: Vec::new(),
            })
        }

        /// Attach caller-declared logical metadata. Shape, stride and tensor
        /// names are never inferred from a buffer size.
        pub fn with_logical(
            mut self,
            layer: Option<usize>,
            tensor: Option<String>,
            declarations: Vec<Declaration>,
        ) -> Result<Self> {
            ensure!(declarations.len() <= 256, "too many operand declarations");
            ensure!(layer.is_none_or(|value| value <= 4096), "operand layer selector out of range");
            ensure!(tensor.as_ref().is_none_or(|value| !value.is_empty() && value.len() <= 160),
                "operand tensor selector is empty or too long");
            ensure!((layer.is_none() && tensor.is_none()) || !declarations.is_empty(),
                "a layer or tensor selector needs declared logical metadata");
            for (index, declaration) in declarations.iter().enumerate() {
                let duplicate = declarations[..index].iter().any(|prior| {
                    prior.dispatch == declaration.dispatch
                        && prior.operation == declaration.operation
                        && prior.occurrence == declaration.occurrence
                        && prior.binding == declaration.binding
                });
                ensure!(!duplicate, "duplicate operand declaration selector");
            }
            self.layer = layer;
            self.tensor = tensor;
            self.declarations = declarations;
            Ok(self)
        }
    }

    struct Row {
        dispatch: u64,
        binding: usize,
        access: &'static str,
        region: [u64; 3],
        pipeline: Value,
        logical: Option<Declaration>,
        copy: GpuBuffer,
    }

    #[derive(Default)]
    struct State {
        window: Option<OperandWindow>,
        seen: usize,
        open: bool,
        closed: bool,
        left: usize,
        words: usize,
        rows: Vec<Row>,
        counts: std::collections::BTreeMap<String, usize>,
        hits: Vec<usize>,
    }
    thread_local! { static STATE: RefCell<State> = RefCell::new(State::default()); }
    thread_local! { static LAST: RefCell<Option<Value>> = RefCell::new(None); }

    fn closes_window(shader: &str) -> bool {
        // The scatter is the last backward consumer of the residual stream on
        // every maintained Transformer. AdamW must never be copied even when a
        // graph lacks that scatter, so optimizer dispatch names close too. A
        // missing boundary still stops at the finite dispatch budget.
        shader.contains("embedding_grad")
            || shader == "adamw"
            || shader.starts_with("adamw_")
    }

    pub fn capture_operands(window: OperandWindow) -> Result<()> {
        STATE.with(|slot| {
            let mut state = slot.borrow_mut();
            ensure!(
                state.window.is_none() && state.rows.is_empty() && !state.open,
                "Operand window already armed"
            );
            let hits = vec![0usize; window.declarations.len()];
            *state = State { window: Some(window), hits, ..Default::default() };
            LAST.with(|last| *last.borrow_mut() = None);
            Ok(())
        })
    }

    pub fn reset_operands() {
        STATE.with(|slot| *slot.borrow_mut() = State::default());
        LAST.with(|last| *last.borrow_mut() = None);
    }

    pub(crate) fn snapshot(
        batch: &mut ComputeBatch,
        buffers: &[&GpuBuffer],
        access: &[BindingAccess],
    ) -> Result<()> {
        STATE.with(|slot| {
            let mut state = slot.borrow_mut();
            if state.window.is_none() {
                return Ok(());
            }
            ensure!(
                buffers.len() == access.len(),
                "Operand window binding and access counts disagree"
            );
            let (id, shader, pipeline) = match batch.android_dispatches.last() {
                Some(record) => {
                    let shader = record["shader"].as_str().unwrap_or("unnamed").to_owned();
                    let pipeline = json!({
                        "moduleSha256":record.get("moduleSha256").cloned().unwrap_or(Value::Null),
                        "pipeline":record.get("pipeline").cloned().unwrap_or(Value::Null),
                        "pipelineLayout":record.get("pipelineLayout").cloned().unwrap_or(Value::Null),
                        "descriptorLayout":record.get("descriptorLayout").cloned().unwrap_or(Value::Null),
                    });
                    (record["dispatch"].as_u64().context("missing producer")?, shader, pipeline)
                }
                None => return Ok(()),
            };
            if state.open && state.left == 0 {
                return Ok(());
            }
            let ordinal = {
                let count = state.counts.entry(shader.clone()).or_insert(0);
                *count += 1;
                *count
            };
            if !state.open {
                let (start, occurrence, dispatches, is_match, layer, tensor) = {
                    let window = state.window.as_ref().expect("armed");
                    let is_match = window.trigger.as_deref() == Some(shader.as_str());
                    (
                        window.dispatch,
                        window.occurrence,
                        window.dispatches,
                        is_match,
                        window.layer,
                        window.tensor.clone(),
                    )
                };
                if let Some(start_id) = start {
                    if id < start_id {
                        return Ok(());
                    }
                } else {
                    if !is_match {
                        return Ok(());
                    }
                    state.seen += 1;
                    if state.seen < occurrence {
                        return Ok(());
                    }
                }
                if layer.is_some() || tensor.is_some() {
                    let declared = state.window.as_ref().expect("armed").declarations.iter().any(|row| {
                        row.matches_dispatch(id, &shader, ordinal)
                            && row.matches_filter(layer, tensor.as_deref())
                    });
                    if !declared {
                        return Ok(());
                    }
                }
                state.open = true;
                state.left = dispatches;
            }
            // Close before copying the scatter or any optimizer dispatch. The
            // embedding gradient and AdamW state must not enter a diagnostic.
            if closes_window(&shader) {
                state.closed = true;
                state.left = 0;
                return Ok(());
            }
            state.left -= 1;
            let (roles, binding_cap, word_cap, layer, tensor) = {
                let window = state.window.as_ref().expect("armed");
                (
                    window.roles,
                    window.binding_words,
                    window.words,
                    window.layer,
                    window.tensor.clone(),
                )
            };
            for (index, (src, access)) in buffers.iter().zip(access).enumerate() {
                if !roles.admits(access) {
                    continue;
                }
                let bytes = src.capacity_bytes();
                ensure!(bytes % 4 == 0, "operand region is not whole FP32 words");
                let len = bytes / 4;
                let region = src.buffer_region_key();
                ensure!(region.size == bytes as u64, "operand region size disagrees with its allocation");
                // Skip tables larger than the binding cap. Never take a partial binding.
                if len == 0 || len > binding_cap {
                    continue;
                }
                let total = state.words.checked_add(len).context("operand budget overflow")?;
                if total > word_cap {
                    bail!("operand capture budget exceeded");
                }
                let logical = {
                    let declarations = &state.window.as_ref().expect("armed").declarations;
                    let bound = declarations.iter().position(|row| {
                        row.binding == Some(index)
                            && row.matches_dispatch(id, &shader, ordinal)
                            && row.matches_filter(layer, tensor.as_deref())
                    });
                    bound.or_else(|| {
                        declarations.iter().position(|row| {
                            row.binding.is_none()
                                && row.matches_dispatch(id, &shader, ordinal)
                                && row.matches_filter(layer, tensor.as_deref())
                        })
                    })
                };
                if let Some(index) = logical {
                    if let Some(hit) = state.hits.get_mut(index) {
                        *hit += 1;
                    }
                }
                let logical = logical.map(|index| {
                    state.window.as_ref().expect("armed").declarations[index].clone()
                });
                let copy = GpuBuffer::zeros_f32(&batch.device, len)?;
                batch.copy_f32(src, &copy, len)?;
                state.words = total;
                state.rows.push(Row {
                    dispatch: id,
                    binding: index,
                    access: role(access),
                    region: [region.buffer, region.offset, region.size],
                    pipeline: pipeline.clone(),
                    logical,
                    copy,
                });
            }
            Ok(())
        })
    }

    fn tensor_layout(logical: Option<&Declaration>, words: usize, region_words: usize) -> Result<Value> {
        let Some(declaration) = logical else {
            return Ok(json!({"status":"UNAVAILABLE", "shape":null, "stride":null,
                "elementBytes":null, "byteLength":words * 4, "wordCount":words,
                "regionBytes":region_words * 4, "complete":false,
                "reason":"no logical declaration for this row"}));
        };
        let Some(shape) = declaration.shape.as_ref() else {
            return Ok(json!({"status":"UNAVAILABLE", "shape":null, "stride":null,
                "elementBytes":declaration.element_bytes, "byteLength":words * 4,
                "wordCount":words, "regionBytes":region_words * 4, "complete":false,
                "packing":declaration.packing,
                "reason":"the declaration has no shape"}));
        };
        let elements = shape.iter().try_fold(1usize, |total, &dim| total.checked_mul(dim))
            .context("operand declaration shape overflows")?;
        let expected = elements
            .checked_mul(declaration.element_bytes)
            .context("operand declaration byte length overflows")?;
        let captured = words.checked_mul(4).context("operand byte length overflows")?;
        ensure!(captured <= expected,
            "declared shape {:?} is smaller than the captured region", shape);
        let complete = captured == expected;
        Ok(json!({"status":if complete {"COMPLETE"} else {"PARTIAL"},
            "shape":shape, "stride":declaration.stride, "elementBytes":declaration.element_bytes,
            "byteLength":captured, "wordCount":words, "logicalBytes":expected,
            "regionBytes":region_words * 4, "complete":complete, "packing":declaration.packing,
            "reason":if complete {Value::Null} else {json!("partial operand window")}}))
    }

    fn logical_row(logical: Option<&Declaration>) -> Value {
        match logical {
            None => json!({"status":"UNAVAILABLE", "source":null}),
            Some(row) => json!({
                "status":"DECLARED", "source":"request-declared",
                "architecture":row.architecture, "layer":row.layer, "tensor":row.tensor,
                "parameter":row.parameter, "role":row.operand_role, "producer":row.producer,
                "consumer":row.consumer, "step":row.step, "microbatch":row.microbatch,
            }),
        }
    }

    pub fn take_operands() -> Result<Value> {
        let state = STATE.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
        if let Some(window) = state.window.as_ref() {
            ensure!(state.open,
                "operand window trigger {:?} at occurrence {} never opened",
                window.trigger, window.occurrence);
            for (index, hit) in state.hits.iter().enumerate() {
                ensure!(*hit > 0,
                    "operand declaration {} matched no captured binding", index);
            }
            LAST.with(|last| {
                *last.borrow_mut() = Some(json!({
                    "schema":2,
                    "status":if state.closed {"CLOSED"} else if state.open {"BUDGET"} else {"NOT-OPENED"},
                    "trigger":window.trigger, "occurrence":window.occurrence,
                    "dispatch":window.dispatch, "dispatches":window.dispatches,
                    "roles":match window.roles {
                        Roles::All => "all", Roles::Read => "read", Roles::Write => "write",
                    },
                    "layer":window.layer, "tensor":window.tensor,
                    "declarations":window.declarations.len(),
                    "matchedDeclarations":state.hits.iter().filter(|hit| **hit > 0).count(),
                    "capturedDispatches":state.rows.iter()
                        .map(|row| row.dispatch).collect::<std::collections::BTreeSet<_>>().len(),
                    "words":state.words,
                }));
            });
        } else {
            LAST.with(|last| *last.borrow_mut() = Some(json!({"schema":2,"status":"NOT ARMED"})));
        }
        let mut rows = Vec::new();
        for row in state.rows {
            let words = row.copy.capacity_bytes() / 4;
            let bits = row.copy.read_u32(words)?;
            let digest = format!("{:x}", Sha256::digest(bytemuck::cast_slice::<u32, u8>(&bits)));
            let region_words = (row.region[2] / 4) as usize;
            rows.push(json!({
                "schema":2, "dispatch":row.dispatch, "binding":row.binding,
                "access":row.access, "region":row.region, "pipeline":row.pipeline,
                "words":bits.len(), "sha256":digest,
                "layout":tensor_layout(row.logical.as_ref(), bits.len(), region_words)?,
                "logical":logical_row(row.logical.as_ref()),
                "bits":bits
            }));
        }
        Ok(Value::Array(rows))
    }

    pub fn take_operand_status() -> Value {
        LAST.with(|last| last.borrow().clone())
            .unwrap_or_else(|| json!({"schema":2,"status":"NOT ARMED"}))
    }
}
#[cfg(feature = "diagnostics")]
pub use operands::{
    capture_operands, reset_operands, take_operand_status, take_operands, Declaration,
    OperandWindow, Roles, ADMISSION as OPERAND_ADMISSION,
};
#[cfg(feature = "diagnostics")]
pub(super) use operands::snapshot;
// Large coherent-v9 traces are streamed to a fresh sidecar instead of
// retaining thousands of JSON objects on the phone.
struct Sidecar {
    writer: std::io::BufWriter<std::fs::File>,
    count: usize,
    failed: bool,
}
static SIDE: Mutex<Option<Sidecar>> = Mutex::new(None);

pub fn capture_to(path: &std::path::Path) -> Result<()> {
    let mut slot = SIDE.lock().map_err(|_| anyhow!("Poisoned trace lock"))?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    *slot = Some(Sidecar {
        writer: std::io::BufWriter::new(file),
        count: 0,
        failed: false,
    });
    Ok(())
}

static NEXT: AtomicU64 = AtomicU64::new(1);
static COMPLETED: Mutex<Vec<Value>> = Mutex::new(Vec::new());
static DROPPED: AtomicUsize = AtomicUsize::new(0);

pub fn properties(device: &VulkanDevice) -> Value {
    let p = unsafe {
        device
            .inner
            .instance
            .get_physical_device_properties(device.physical_device)
    };
    let queue_families = unsafe {
        device
            .inner
            .instance
            .get_physical_device_queue_family_properties(device.physical_device)
    };
    let queue_timestamp_valid_bits = queue_families
        .get(device.queue_family_index() as usize)
        .map(|family| family.timestamp_valid_bits)
        .unwrap_or(0);
    let l = p.limits;
    json!({"name":device.name(),"vendor":p.vendor_id,"device":p.device_id,
        "driver":p.driver_version,"api":p.api_version,"maxStorageBufferRange":l.max_storage_buffer_range,
        "alignment":l.min_storage_buffer_offset_alignment,"maxInvocations":l.max_compute_work_group_invocations,
        "maxStorageDescriptors":l.max_per_stage_descriptor_storage_buffers,
        "maxGroupSize":l.max_compute_work_group_size,"maxGroups":l.max_compute_work_group_count,
        "timestampComputeAndGraphics":l.timestamp_compute_and_graphics != 0,
        "queueTimestampValidBits":queue_timestamp_valid_bits,
        "timestampPeriodNs":l.timestamp_period,
        "admitted":admit(device).is_ok(),"policy":"Experimental FP32 only"})
}

pub fn admit(device: &VulkanDevice) -> Result<()> {
    let p = unsafe {
        device
            .inner
            .instance
            .get_physical_device_properties(device.physical_device)
    };
    let name = device.name().replace("(TM)", "").replace(' ', "");
    let forced = std::env::var_os("HIERARCHOS_VULKAN_FORCE_VENDOR").is_some();
    if !super::android_fp32_target(p.vendor_id, &name, forced)
        || p.api_version < vk::API_VERSION_1_1
        || p.limits.max_compute_work_group_invocations < 256
        || p.limits.max_compute_work_group_size[0] < 256
    {
        bail!("Requires physical Qualcomm Adreno 830, Vulkan 1.1 and 256-wide compute. No vendor override.");
    }
    Ok(())
}

pub(super) fn admit_module(
    device: &VulkanDevice,
    bytes: &[u8],
    bindings: usize,
    push: u32,
    subgroup: Option<u32>,
) -> Result<()> {
    admit(device)?;
    if shader_debug_name(fnv1a64(bytes)) == Some("transformer_minimax_m3_block_mask") {
        bail!("MiniMax M3 block mask quarantined after Adreno compiler stack exhaustion");
    }
    let l = unsafe {
        device
            .inner
            .instance
            .get_physical_device_properties(device.physical_device)
    }
    .limits;
    if bindings
        > l.max_per_stage_descriptor_storage_buffers
            .min(l.max_descriptor_set_storage_buffers) as usize
        || push > l.max_push_constants_size
        || subgroup.is_some()
    {
        bail!("Unsupported Android descriptor, constant or subgroup requirement");
    }
    // Conservative SPIR-V capability allowlist. No implicit FP16, matrix or subgroup admission.
    let words = read_spv(&mut Cursor::new(bytes))?;
    let mut stream = words.get(5..).context("short SPIR-V header")?;
    let mut fixed_size = false;
    while let Some(&op) = stream.first() {
        let n = (op >> 16) as usize;
        if n == 0 || n > stream.len() {
            bail!("Invalid SPIR-V instruction");
        }
        let ins = &stream[..n];
        match op & 65535 {
            17 if !matches!(ins.get(1), Some(1 | 50)) => {
                bail!("Unqualified Android SPIR-V capability {:?}", ins.get(1))
            }
            16 if ins.get(2) == Some(&17) && n == 6 => {
                let sizes = &ins[3..6];
                if sizes
                    .iter()
                    .zip(l.max_compute_work_group_size)
                    .any(|(&v, max)| v == 0 || v > max)
                    || sizes.iter().map(|&v| v as u64).product::<u64>()
                        > l.max_compute_work_group_invocations as u64
                {
                    bail!("Workgroup exceeds Android limits");
                }
                fixed_size = true;
            }
            54 => break,
            _ => {}
        }
        stream = &stream[n..];
    }
    if !fixed_size {
        bail!("Expected fixed Android local size");
    }
    Ok(())
}

pub(super) struct Pipeline {
    creation: u64,
    module: u64,
    sha256: String,
    subgroup: Option<u32>,
}
impl Pipeline {
    pub(super) fn loaded(words: &[u32], module: vk::ShaderModule, subgroup: Option<u32>) -> Self {
        Self {
            creation: NEXT.fetch_add(1, Ordering::Relaxed),
            module: module.as_raw(),
            sha256: format!(
                "{:x}",
                Sha256::digest(bytemuck::cast_slice::<u32, u8>(words))
            ),
            subgroup,
        }
    }
}

pub(super) fn validate_regions(
    batch: &ComputeBatch,
    buffers: &[&GpuBuffer],
    groups: [u32; 3],
) -> Result<()> {
    // Physical-device limits are immutable for the lifetime of the device.
    // Querying them for every dispatch adds a driver query to the hot record
    // path without changing validation. Cache the admitted device's limits.
    struct CachedLimits {
        device: u64,
        limits: vk::PhysicalDeviceLimits,
    }
    static LIMITS: std::sync::OnceLock<CachedLimits> = std::sync::OnceLock::new();
    let physical = batch.device.physical_device;
    let l = if let Some(cached) = LIMITS.get() {
        if cached.device == physical.as_raw() {
            cached.limits
        } else {
            unsafe {
                batch
                    .inner
                    .instance
                    .get_physical_device_properties(physical)
            }
            .limits
        }
    } else {
        let limits = unsafe {
            batch
                .inner
                .instance
                .get_physical_device_properties(physical)
        }
        .limits;
        let _ = LIMITS.set(CachedLimits {
            device: physical.as_raw(),
            limits,
        });
        limits
    };
    if groups
        .iter()
        .zip(l.max_compute_work_group_count)
        .any(|(&v, max)| v == 0 || v > max)
    {
        bail!("Android dispatch grid outside device limits");
    }
    for b in buffers {
        let r = b.buffer_region_key();
        if r.offset % l.min_storage_buffer_offset_alignment != 0
            || r.size > l.max_storage_buffer_range as u64
        {
            bail!("Android storage region is unaligned or too large");
        }
    }
    Ok(())
}

pub(super) fn record(
    kernel: &CompiledKernel,
    batch: &mut ComputeBatch,
    groups: [u32; 3],
    push: &[u8],
) {
    if batch.android_dispatches.len() >= LIMIT {
        DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let p = &kernel._shared_pipeline.trace;
    let regions: Vec<_> = batch
        .bound_descriptor_buffers
        .iter()
        .map(|b| json!([b.buffer, b.offset, b.size]))
        .collect();
    batch.android_dispatches.push(json!({
        "dispatch":NEXT.fetch_add(1,Ordering::Relaxed),"commandBuffer":batch.command_buffer.as_raw(),
        "creation":p.creation,"module":p.module,"moduleSha256":p.sha256,
        "shader":shader_debug_name(kernel.shader_signature),"entry":"main","specialization":[],
        "pipeline":kernel.pipeline.as_raw(),"pipelineLayout":kernel.pipeline_layout.as_raw(),
        "descriptorLayout":kernel.descriptor_set_layout.as_raw(),"descriptorSet":batch.bound_descriptor_set.map(|v|v.as_raw()),
        "regions":regions,"groups":groups,"subgroup":p.subgroup,"pushBytes":push
    }));
}

// Only publish after a successful fence/timeline wait. Abandoned batches drop their pending records.
pub(super) fn completed(events: &mut Vec<Value>) {
    use std::io::Write;
    if let Some(s) = SIDE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for event in events.drain(..) {
            if s.failed
                || s.count >= 100_000
                || serde_json::to_writer(&mut s.writer, &event).is_err()
                || s.writer.write_all(b"\n").is_err()
            {
                s.failed = true;
                DROPPED.fetch_add(1, Ordering::Relaxed);
            } else {
                s.count += 1;
            }
        }
        return;
    }
    let mut out = COMPLETED.lock().unwrap_or_else(|e| e.into_inner());
    let count = events.len().min(LIMIT.saturating_sub(out.len()));
    DROPPED.fetch_add(events.len() - count, Ordering::Relaxed);
    out.extend(events.drain(..count));
    events.clear();
}

/// One serialized qualification job per process. Truncation invalidates qualification.
pub fn take_trace() -> Value {
    use std::io::Write;
    if let Some(mut s) = SIDE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let ok = s.writer.flush().is_ok() && s.writer.get_ref().sync_all().is_ok() && !s.failed;
        return json!({"sidecarRows":s.count,"flushed":ok,"completed":[],"dropped":DROPPED.swap(0,Ordering::Relaxed)});
    }
    let mut out = COMPLETED.lock().unwrap_or_else(|e| e.into_inner());
    json!({"completed":std::mem::take(&mut *out),"dropped":DROPPED.swap(0,Ordering::Relaxed)})
}

/// Explicit probe only. The historical module never replaces a graph kernel.
pub fn replay_silu(
    device: &VulkanDevice,
    spv: &[u8],
    gate: &[f32],
    up: &[f32],
) -> Result<Vec<f32>> {
    admit(device)?;
    if gate.is_empty()
        || gate.len() != up.len()
        || gate.len() > 65536
        || format!("{:x}", Sha256::digest(spv))
            != "17f94cba499de76bc16e84f09752aafc879549cbaeb1c653ad7558b044ba6ec9"
    {
        bail!("Expected pinned phase-XC module and equal bounded input vectors");
    }
    let n = gate.len() as u32;
    let k = ComputeKernel::new_with_access(
        device,
        spv,
        &[
            BindingAccess::ReadOnly,
            BindingAccess::ReadOnly,
            BindingAccess::WriteOnly,
        ],
        4,
    )?;
    let a = GpuBuffer::from_f32(device, gate)?;
    let b = GpuBuffer::from_f32(device, up)?;
    let c = GpuBuffer::zeros_f32(device, gate.len())?;
    let mut batch = ComputeBatch::new(device)?;
    k.record_dispatch(
        &mut batch,
        &[&a, &b, &c],
        &n.to_le_bytes(),
        [n.div_ceil(256), 1, 1],
    )?;
    batch.submit()?;
    c.read_f32(gate.len())
}

// The parent constructor describes kernels for many unrelated architectures.
// Compile only the kernels that a real Android workload actually uses. Keep
// the shared interner, layout validation and dispatch implementation.
pub(crate) struct DeferredKernel {
    device: VulkanDevice,
    module: Box<[u8]>,
    signature: u64,
    access: Box<[BindingAccess]>,
    push: u32,
    subgroup: Option<u32>,
    compiled: std::sync::OnceLock<Result<CompiledKernel, String>>,
}
impl DeferredKernel {
    pub(crate) fn new(
        device: &VulkanDevice,
        spirv: &[u8],
        count: usize,
        push: u32,
    ) -> Result<Self> {
        let words = read_spv(&mut Cursor::new(spirv))?;
        Self::new_with_access(
            device,
            spirv,
            &spirv_access::binding_accesses(&words, count),
            push,
        )
    }
    pub(crate) fn new_with_access(
        device: &VulkanDevice,
        spirv: &[u8],
        access: &[BindingAccess],
        push: u32,
    ) -> Result<Self> {
        Self::new_with_access_and_subgroup(device, spirv, access, push, None)
    }
    pub(crate) fn new_with_access_and_subgroup(
        device: &VulkanDevice,
        spirv: &[u8],
        access: &[BindingAccess],
        push: u32,
        subgroup: Option<u32>,
    ) -> Result<Self> {
        if access.is_empty() {
            bail!("Expected storage buffer bindings");
        }
        Ok(Self {
            device: device.clone(),
            module: spirv.into(),
            signature: fnv1a64(spirv),
            access: access.into(),
            push,
            subgroup,
            compiled: Default::default(),
        })
    }
    pub(crate) fn shader_signature(&self) -> u64 {
        self.signature
    }
    pub(crate) fn shader_name(&self) -> Option<&'static str> {
        shader_debug_name(self.signature)
    }
    pub(crate) fn record_dispatch(
        &self,
        batch: &mut ComputeBatch,
        buffers: &[&GpuBuffer],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<()> {
        let kernel = self.compiled.get_or_init(|| {
            CompiledKernel::new_with_access_and_subgroup(
                &self.device,
                &self.module,
                &self.access,
                self.push,
                self.subgroup,
            )
            .map_err(|e| format!("Android {:?}: {e:#}", self.shader_name()))
        });
        kernel
            .as_ref()
            .map_err(|err| anyhow!("{err}"))?
            .record_dispatch(batch, buffers, push, groups)
    }
}
