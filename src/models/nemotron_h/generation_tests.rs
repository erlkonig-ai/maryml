//! Scripted control-flow tests plus one explicitly ignored native dispatch test.
//! The scripted cases are NOT a CPU model, codec oracle or GPU witness.
//! Existing chat tests own token grammar/UTF-8 semantics; these scripts inject
//! failures and logits at the same private loop boundary used by production.
use super::super::chat::{Invocation, Tools};
use super::super::session::MAX_CHUNK;
use super::*;
use std::{cell::Cell, collections::VecDeque, rc::Rc};

struct Script {
    capacity: usize,
    committed: Vec<u32>,
    status: Status,
    predictions: VecDeque<u32>,
    logits: Vec<f32>,
    appends: Vec<Vec<u32>>,
    resets: usize,
    fail_reset: bool,
    fail_append: Option<usize>,
    cancel_after_append: Option<(usize, Rc<Cell<bool>>)>,
    cancel_inside_prefill: Option<Rc<Cell<bool>>>,
    saved_prefixes: Vec<Vec<u32>>,
    restored: usize,
    // Multi-boundary sealed-replacement model of Session: pending boundaries
    // publish in order once committed IDs cover them, as `publish_seed_if_complete`.
    seed: Option<Vec<u32>>,
    pending_seals: Vec<usize>,
    reseedable: bool,
}
fn row(id: u32) -> Vec<f32> {
    let mut values = vec![0.0; 16];
    values[id as usize] = 1.0;
    values
}
impl Script {
    fn new(predictions: &[u32]) -> Self {
        Self {
            capacity: 300,
            committed: Vec::new(),
            status: Status::Ready,
            predictions: predictions.iter().copied().collect(),
            logits: Vec::new(),
            appends: Vec::new(),
            resets: 0,
            fail_reset: false,
            fail_append: None,
            cancel_after_append: None,
            cancel_inside_prefill: None,
            saved_prefixes: Vec::new(),
            restored: 0,
            seed: None,
            pending_seals: Vec::new(),
            reseedable: true,
        }
    }
}
impl Runtime for Script {
    fn reset_for_prompt_sealed(&mut self, ids: &[u32], seals: &[usize]) -> Result<PromptReset> {
        let saved: Vec<&[u32]> = self.saved_prefixes.iter().map(|p| p.as_slice()).collect();
        let plan = super::super::session::reseal_plan(
            &saved,
            false,
            self.reseedable,
            ids,
            seals,
            |_, _, _| true,
        );
        match &plan {
            PromptReset::Restored { tokens, seals } => {
                let idx = self
                    .saved_prefixes
                    .iter()
                    .position(|p| p.len() == *tokens)
                    .unwrap();
                self.status = Status::Poisoned;
                ensure!(!self.fail_reset, "scripted restore failure");
                self.saved_prefixes.truncate(idx + 1);
                self.committed = self.saved_prefixes[idx].clone();
                self.logits = row(11);
                self.restored += 1;
                if seals.is_empty() {
                    self.seed = None;
                    self.pending_seals.clear();
                } else {
                    let last = *seals.last().unwrap();
                    self.seed = Some(ids[..last].to_vec());
                    self.pending_seals = seals.clone();
                }
                self.status = Status::Ready;
            }
            PromptReset::Resealed { seals } => {
                self.reset()?;
                self.saved_prefixes.clear();
                let last = *seals.last().unwrap();
                self.seed = Some(ids[..last].to_vec());
                self.pending_seals = seals.clone();
            }
            PromptReset::Cleared => {
                self.reset()?;
                self.saved_prefixes.clear();
                self.seed = None;
                self.pending_seals.clear();
            }
        }
        Ok(plan)
    }
    fn reset_for_prompt(&mut self, ids: &[u32]) -> Result<()> {
        self.reset_for_prompt_sealed(ids, &[]).map(|_| ())
    }
    fn prefill(
        &mut self,
        ids: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome> {
        if cancelled() {
            return Ok(PrefillOutcome::Cancelled);
        }
        if ids.len() > MAX_CHUNK {
            if let Some(signal) = &self.cancel_inside_prefill {
                self.appends.push(ids.to_vec());
                self.status = Status::Poisoned;
                signal.set(true); // Stand in for private layer advancement.
                assert!(cancelled());
                return Ok(PrefillOutcome::Cancelled);
            }
        }
        self.append(ids)?;
        Ok(PrefillOutcome::Completed)
    }
    fn context_capacity(&self) -> usize {
        self.capacity
    }
    fn vocabulary_size(&self) -> usize {
        16
    }
    fn committed_ids(&self) -> &[u32] {
        &self.committed
    }
    fn status(&self) -> Status {
        self.status
    }
    fn last_logits(&self) -> Option<&[f32]> {
        (self.status == Status::Ready && !self.committed.is_empty()).then_some(&self.logits)
    }
    fn reset(&mut self) -> Result<()> {
        self.resets += 1;
        self.status = Status::Poisoned;
        ensure!(!self.fail_reset, "scripted reset failure");
        self.committed.clear();
        self.logits.clear();
        self.status = Status::Ready;
        Ok(())
    }
    fn append(&mut self, ids: &[u32]) -> Result<()> {
        self.appends.push(ids.to_vec());
        self.status = Status::Poisoned;
        ensure!(
            self.fail_append != Some(self.appends.len()),
            "scripted append failure"
        );
        self.logits = row(self
            .predictions
            .pop_front()
            .expect("script needs next logits"));
        self.committed.extend_from_slice(ids);
        self.status = Status::Ready;
        while let Some(&target) = self.pending_seals.first() {
            if self.committed.len() < target {
                break;
            }
            let Some(seed) = &self.seed else {
                break;
            };
            if self.committed.starts_with(&seed[..target]) {
                self.saved_prefixes.push(seed[..target].to_vec());
                self.pending_seals.remove(0);
            } else {
                break;
            }
        }
        if self.pending_seals.is_empty() {
            self.seed = None;
        }
        if let Some((count, signal)) = &self.cancel_after_append {
            if *count == self.appends.len() {
                signal.set(true);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct DecodeScript {
    ids: Vec<u32>,
    fail_push: Option<usize>,
    fail_finish: bool,
    protocol_push: Option<usize>,
    protocol_finish: bool,
    cancel_on_push: Option<Rc<Cell<bool>>>,
}
impl DecodeScript {
    fn partial(&self) -> PartialOutput {
        PartialOutput {
            raw_text: self
                .ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","),
            protocol_error: self
                .protocol_push
                .filter(|&at| self.ids.len() >= at)
                .map(|_| "scripted malformed push".into()),
            ..PartialOutput::default()
        }
    }
}
impl Decoder for DecodeScript {
    fn push(&mut self, id: u32) -> Result<PartialOutput> {
        self.ids.push(id);
        ensure!(
            self.fail_push != Some(self.ids.len()),
            "scripted decode failure"
        );
        if let Some(signal) = &self.cancel_on_push {
            signal.set(true);
        }
        Ok(self.partial())
    }
    fn finish(self, stop: StopReason) -> Result<Completion> {
        ensure!(!self.fail_finish, "scripted finish failure");
        let mut partial = self.partial();
        if self.protocol_finish {
            partial.protocol_error = Some("scripted malformed finish".into());
        }
        // Deliberately offer two calls on every stop to check the owner's
        // whole-batch suppression. This is not OutputParser grammar behavior.
        Ok(Completion {
            partial,
            stop,
            proposals: vec![
                Invocation::new(
                    "exec",
                    serde_json::from_value(serde_json::json!({"command":"mock, never executed"}))?,
                    &Tools::exec_only(),
                )?;
                2
            ],
        })
    }
}
fn run(script: &mut Script, prompt: &[u32], budget: usize, decoder: DecodeScript) -> TurnOutput {
    run_turn(
        script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        prompt,
        budget,
        &mut || false,
        decoder,
    )
}
fn errored(out: &TurnOutput, needle: &str) {
    assert!(matches!(&out.completion.stop, StopReason::Error(message) if message.contains(needle)));
    assert!(out.completion.proposals.is_empty());
}

#[derive(Default)]
struct ProgressSpan {
    fields: Vec<(String, String)>,
    closed: bool,
}

#[derive(Clone)]
struct ProgressCapture(
    std::sync::Arc<std::sync::Mutex<Vec<ProgressSpan>>>,
    &'static str,
);
impl Default for ProgressCapture {
    fn default() -> Self {
        Self(Default::default(), "native_append")
    }
}

struct ProgressFields<'a>(&'a mut Vec<(String, String)>);
impl tracing::field::Visit for ProgressFields<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.push((field.name().into(), format!("{value:?}")));
    }
}
impl tracing::Subscriber for ProgressCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_span()
            && metadata.target() == "mary.nemotron.progress"
            && metadata.name() == self.1
    }
    fn new_span(&self, attributes: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut span = ProgressSpan::default();
        attributes.record(&mut ProgressFields(&mut span.fields));
        let mut spans = self.0.lock().unwrap();
        spans.push(span);
        tracing::span::Id::from_u64(spans.len() as u64)
    }
    fn record(&self, id: &tracing::span::Id, record: &tracing::span::Record<'_>) {
        record.record(&mut ProgressFields(
            &mut self.0.lock().unwrap()[id.into_u64() as usize - 1].fields,
        ));
    }
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {
        panic!("progress enables no events")
    }
    fn try_close(&self, id: tracing::span::Id) -> bool {
        self.0.lock().unwrap()[id.into_u64() as usize - 1].closed = true;
        true
    }
}
impl ProgressSpan {
    fn field(&self, name: &str) -> Option<&str> {
        let mut values = self.fields.iter().filter(|(key, _)| key == name);
        let value = values.next().map(|(_, value)| value.as_str());
        assert!(values.next().is_none(), "{name} must be written only once");
        value
    }
}

#[test]
#[ignore = "reserved CUDA: real Session reuse dispatch, cancelled before prefill"]
fn generation_gpu_session_reuse_dispatch_returns_before_prefill_cancel() {
    use super::super::session::tests::{fixture, limits};
    use cubecl::cuda::CudaDevice;

    let (snapshot, source, layers) = fixture();
    let seed = [1, 5, 7];
    let mut session = Session::from_snapshot_seed(
        snapshot,
        source,
        &layers,
        CudaDevice { index: 0 },
        limits(),
        &seed,
    )
    .unwrap();
    let ownership = session.prefix_ownership().unwrap();
    assert!(session.can_reuse_prefix(&seed));
    assert!(session.committed_ids().is_empty());
    let capture = ProgressCapture(Default::default(), "native_prefix");
    let cancel_calls = Cell::new(0);
    let output = tracing::subscriber::with_default(capture.clone(), || {
        run_turn(
            &mut session,
            &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
            &seed,
            1,
            &mut || {
                cancel_calls.set(cancel_calls.get() + 1);
                let spans = capture.0.lock().unwrap();
                if cancel_calls.get() == 1 {
                    assert!(spans.is_empty());
                    false // Enter the actual Runtime<Session> reuse branch.
                } else {
                    assert_eq!(cancel_calls.get(), 2);
                    assert_eq!(spans.len(), 1, "real Session reuse hook must have run");
                    assert!(
                        spans[0].closed,
                        "reuse dispatch must return before cancellation"
                    );
                    true // Session::prefill_ids checks this before any prefill work.
                }
            },
            DecodeScript::default(),
        )
    });
    assert_eq!(cancel_calls.get(), 2);
    assert_eq!(output.completion.stop, StopReason::Cancelled);
    assert!(output.emitted_ids.is_empty());
    assert_eq!(output.committed_tokens, 0);
    assert_eq!(output.session_status, Status::Ready);
    assert_eq!(session.prefix_ownership().unwrap(), ownership);
    assert!(session.saved_prefix().is_none());
    assert!(session.can_reuse_prefix(&seed));
    let spans = capture.0.lock().unwrap();
    assert_eq!(spans[0].field("outcome"), Some("\"seed_pending\""));
    assert_eq!(spans[0].field("reused_prefix_tokens"), Some("0"));
    assert_eq!(spans[0].field("saved_prefix_tokens"), Some("0"));
    assert_eq!(spans[0].field("session_ready"), Some("true"));
}

#[test]
fn generation_progress_distinguishes_returned_success_and_failure_without_rich_timing() {
    for fail in [false, true] {
        let make = || {
            let mut script = Script::new(&[5, 11]);
            script.fail_append = fail.then_some(2);
            script
        };
        let mut baseline = make();
        let off =
            tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
                run(&mut baseline, &[1, 3], 2, DecodeScript::default())
            });
        let capture = ProgressCapture::default();
        let mut script = make();
        let on = tracing::subscriber::with_default(capture.clone(), || {
            assert!(!tracing::enabled!(target: "mary.nemotron.timing", tracing::Level::INFO));
            #[cfg(feature = "nemotron-timing")]
            {
                assert!(TurnTiming::start(0).is_none());
                assert!(super::super::host_timing::start().is_none());
            }
            run(&mut script, &[1, 3], 2, DecodeScript::default())
        });
        assert_eq!(on.emitted_ids, off.emitted_ids);
        assert_eq!(on.completion.stop, off.completion.stop);
        assert_eq!(on.session_status, off.session_status);
        assert_eq!(on.committed_tokens, off.committed_tokens);
        assert_eq!(script.appends, baseline.appends);
        let spans = capture.0.lock().unwrap();
        assert_eq!(spans.len(), 2);
        for (index, span) in spans.iter().enumerate() {
            let ok = index == 0 || !fail;
            assert!(span.closed);
            assert_eq!(
                span.field("role"),
                Some(if index == 0 {
                    "\"prompt\""
                } else {
                    "\"generated\""
                })
            );
            assert_eq!(
                span.field("committed_before"),
                Some(if index == 0 { "0" } else { "2" })
            );
            assert_eq!(
                span.field("attempted_tokens"),
                Some(if index == 0 { "2" } else { "1" })
            );
            assert_eq!(span.field("prompt_tokens"), Some("2"));
            assert_eq!(span.field("append_returned"), Some("true"));
            assert_eq!(
                span.field("append_ok"),
                Some(if ok { "true" } else { "false" })
            );
            assert_eq!(
                span.field("completed_tokens"),
                Some(if index == 0 {
                    "2"
                } else if ok {
                    "1"
                } else {
                    "0"
                })
            );
            assert_eq!(
                span.field("committed_after"),
                Some(if index == 0 || !ok { "2" } else { "3" })
            );
            assert_eq!(
                span.field("session_ready"),
                Some(if ok { "true" } else { "false" })
            );
            assert!(span.field("append_wall_ns").unwrap().parse::<u64>().is_ok());
            assert_eq!(span.field("append_cancelled"), Some("false"));
            assert_eq!(span.fields.len(), 11, "bounded numeric/static fields only");
        }
    }
}

#[test]
fn generation_progress_unwind_has_no_return_or_success_fields() {
    let capture = ProgressCapture::default();
    let mut script = Script::new(&[]); // Missing scripted logits panics inside append.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tracing::subscriber::with_default(capture.clone(), || {
            run(&mut script, &[1], 1, DecodeScript::default())
        });
    }));
    assert!(result.is_err());
    assert_eq!(script.status, Status::Poisoned);
    let spans = capture.0.lock().unwrap();
    assert_eq!(spans.len(), 1);
    assert!(
        spans[0].closed,
        "an unwind closes the span without claiming a return"
    );
    assert_eq!(spans[0].fields.len(), 4);
    for name in [
        "append_returned",
        "append_ok",
        "append_cancelled",
        "completed_tokens",
        "committed_after",
        "session_ready",
        "append_wall_ns",
    ] {
        assert_eq!(spans[0].field(name), None, "{name}");
    }
}

#[test]
fn generation_progress_cancellation_counts_only_appends_that_returned() {
    for initially_cancelled in [false, true] {
        let capture = ProgressCapture::default();
        let cancelled = Rc::new(Cell::new(initially_cancelled));
        let mut script = Script::new(&[5]);
        script.cancel_after_append = Some((1, Rc::clone(&cancelled)));
        let output = tracing::subscriber::with_default(capture.clone(), || {
            run_turn(
                &mut script,
                &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
                &vec![1; 257],
                2,
                &mut || cancelled.get(),
                DecodeScript::default(),
            )
        });
        assert_eq!(output.completion.stop, StopReason::Cancelled);
        let spans = capture.0.lock().unwrap();
        if initially_cancelled {
            assert!(spans.is_empty());
        } else {
            assert_eq!(spans.len(), 1, "one known prompt span");
            assert_eq!(spans[0].field("completed_tokens"), Some("257"));
            assert_eq!(spans[0].field("prompt_tokens"), Some("257"));
            assert_eq!(spans[0].field("append_ok"), Some("true"));
        }
    }
}

#[test]
fn generation_long_prefill_cancel_is_not_reusable_and_never_publishes_completion() {
    let mut script = Script::new(&[11]);
    script.committed = vec![9];
    let signal = Rc::new(Cell::new(false));
    script.cancel_inside_prefill = Some(signal.clone());
    let prompt = [vec![9], vec![1; MAX_CHUNK + 1]].concat();
    let capture = ProgressCapture::default();
    let out = tracing::subscriber::with_default(capture.clone(), || {
        run_turn(
            &mut script,
            &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
            &prompt,
            1,
            &mut || signal.get(),
            DecodeScript::default(),
        )
    });
    assert_eq!(out.completion.stop, StopReason::Cancelled);
    assert_eq!(out.session_status, Status::Poisoned);
    assert_eq!(out.committed_tokens, 1, "old IDs are diagnostic only");
    assert!(out.emitted_ids.is_empty());
    assert_eq!(
        script.appends[0].len(),
        257,
        "entire known suffix, not short fallback"
    );
    let spans = capture.0.lock().unwrap();
    assert_eq!(spans.len(), 1);
    for (name, value) in [
        ("append_returned", "true"),
        ("append_ok", "false"),
        ("append_cancelled", "true"),
        ("completed_tokens", "0"),
        ("committed_after", "1"),
        ("session_ready", "false"),
    ] {
        assert_eq!(spans[0].field(name), Some(value));
    }
    drop(spans);
    script.cancel_inside_prefill = None;
    let next = run(&mut script, &prompt, 1, DecodeScript::default());
    assert_eq!(
        script.resets, 1,
        "diagnostic matching prefix MUST reset after cancellation"
    );
    assert_eq!(script.appends[1], prompt);
    assert_eq!(next.emitted_ids, [11]);
    assert_eq!(script.committed, prompt, "emitted EOS remains unattended");
    // Exact reuse uses the previously computed last logits, no empty prefill.
    let count = script.appends.len();
    let again = run(&mut script, &prompt, 1, DecodeScript::default());
    assert_eq!(again.emitted_ids, [11]);
    assert_eq!(script.appends.len(), count);
}

// Observe the actual production loop event without a subscriber dependency or
// a CPU model. These remain scripted state/control-flow witnesses, not kernels.
#[cfg(feature = "nemotron-timing")]
#[test]
fn generation_timing_counts_include_failed_attempts_without_state_changes() {
    use std::sync::{Arc, Mutex};
    use tracing::{
        field::Visit,
        span::{Attributes, Id, Record},
        Event, Metadata, Subscriber,
    };

    #[derive(Clone, Default)]
    struct Capture {
        events: Arc<Mutex<Vec<Vec<(String, String)>>>>,
        spans: Arc<Mutex<Vec<Vec<(String, String)>>>>,
    }
    #[derive(Default)]
    struct Fields(Vec<(String, String)>);
    impl Visit for Fields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0.push((field.name().into(), format!("{value:?}")));
        }
    }
    impl Subscriber for Capture {
        fn enabled(&self, meta: &Metadata<'_>) -> bool {
            meta.target() == "mary.nemotron.timing" || meta.target() == "mary.nemotron.progress"
        }
        fn new_span(&self, attrs: &Attributes<'_>) -> Id {
            assert_eq!(attrs.metadata().name(), "native_append");
            let mut fields = Fields::default();
            attrs.record(&mut fields);
            let mut spans = self.spans.lock().unwrap();
            spans.push(fields.0);
            Id::from_u64(spans.len() as u64)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields::default();
            event.record(&mut fields);
            self.events.lock().unwrap().push(fields.0);
        }
    }

    for (fail, reuse) in [(false, false), (true, false), (false, true)] {
        let make = || {
            let mut script = Script::new(&[5, 11]);
            script.committed = if reuse { vec![1, 3] } else { vec![9] };
            script.fail_append = fail.then_some(2);
            script
        };
        let mut off = make();
        let baseline =
            tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
                run(&mut off, &[1, 3, 4], 2, DecodeScript::default())
            });
        let mut on = make();
        let capture = Capture::default();
        let observed = tracing::subscriber::with_default(capture.clone(), || {
            run(&mut on, &[1, 3, 4], 2, DecodeScript::default())
        });
        assert_eq!(observed.emitted_ids, baseline.emitted_ids);
        assert_eq!(observed.completion.stop, baseline.completion.stop);
        assert_eq!(observed.committed_tokens, baseline.committed_tokens);
        assert_eq!(observed.session_status, baseline.session_status);
        assert_eq!(on.appends, off.appends);
        assert_eq!(on.resets, off.resets);
        let spans = capture.spans.lock().unwrap();
        assert_eq!(spans.len(), 2, "one span per actual append attempt");
        for (span, role, before, tokens) in [
            (
                &spans[0],
                "\"prompt\"",
                if reuse { "2" } else { "0" },
                if reuse { "1" } else { "3" },
            ),
            (&spans[1], "\"generated\"", "3", "1"),
        ] {
            let field = |name: &str| span.iter().find(|(key, _)| key == name).unwrap().1.as_str();
            assert_eq!(field("role"), role);
            assert_eq!(field("committed_before"), before);
            assert_eq!(field("attempted_tokens"), tokens);
        }
        // With prefix reuse both chunks have T=1, but retain distinct roles.
        // The failed generated append still owns its correctly labelled span.
        let events = capture.events.lock().unwrap();
        assert_eq!(events.len(), 1, "one aggregate, not per-token events");
        let field = |name: &str| {
            events[0]
                .iter()
                .find(|(key, _)| key == name)
                .unwrap()
                .1
                .clone()
        };
        assert_eq!(field("phase"), "\"generation\"");
        for (name, value) in [
            ("reset_calls", if reuse { "0" } else { "1" }),
            ("reset_completed", if reuse { "0" } else { "1" }),
            ("committed_before", if reuse { "2" } else { "1" }),
            ("reused_tokens", if reuse { "2" } else { "0" }),
            ("prompt_tokens", "3"),
            ("prompt_append_calls", "1"),
            ("prompt_attended_tokens", if reuse { "1" } else { "3" }),
            ("generated_append_calls", "1"),
            ("generated_attempted_tokens", "1"),
        ] {
            assert_eq!(field(name), value, "{name}");
        }
        assert_eq!(
            field("generated_attended_tokens"),
            if fail { "0" } else { "1" }
        );
        assert_eq!(field("emitted_tokens"), if fail { "1" } else { "2" });
        assert_eq!(field("attended_tokens"), if fail { "3" } else { "4" });
        // The synthetic error message and emitted/raw text never enter timing.
        assert!(!format!("{events:?}").contains("scripted"));
    }
}

#[test]
fn generation_eos_is_retained_at_budget_boundary_not_attended() {
    for eos in [2, 11] {
        let mut s = Script::new(&[5, eos]);
        let out = run(&mut s, &[1], 2, DecodeScript::default());
        assert_eq!(out.emitted_ids, [5, eos]);
        assert_eq!(out.completion.stop, StopReason::Eos { id: eos });
        assert_eq!(out.committed_tokens, 2);
        assert_eq!(s.committed, [1, 5]);
        assert_eq!(s.appends, [vec![1], vec![5]]);
        assert_eq!(out.completion.partial.raw_text, format!("5,{eos}"));
        assert_eq!(out.completion.proposals.len(), 2);
        assert!(out.decoded_complete && out.limit.is_none());
    }
}

#[test]
fn generation_zero_budget_does_not_reset_or_append() {
    let mut s = Script::new(&[]);
    s.committed = vec![9];
    s.status = Status::Poisoned;
    let out = run(&mut s, &[1], 0, DecodeScript::default());
    assert_eq!(out.completion.stop, StopReason::Budget);
    assert_eq!(out.limit, Some(LimitCause::TokenBudget));
    assert!(out.emitted_ids.is_empty() && out.completion.proposals.is_empty());
    assert_eq!(out.session_status, Status::Poisoned);
    assert_eq!(s.committed, [9]);
    assert!(s.appends.is_empty() && s.resets == 0);
}

#[test]
fn generation_context_limit_is_budget_not_eos_and_does_not_overflow() {
    let mut s = Script::new(&[5, 6, 7]);
    s.capacity = 3;
    let out = run(&mut s, &[1], usize::MAX, DecodeScript::default());
    assert_eq!(out.emitted_ids, [5, 6, 7]);
    assert_eq!(out.completion.stop, StopReason::Budget);
    assert_eq!(out.limit, Some(LimitCause::Context));
    assert_eq!(s.committed, [1, 5, 6]);
    assert_eq!(out.committed_tokens, 3);
    assert!(out.completion.proposals.is_empty());
}

#[test]
fn generation_cancel_before_work_and_during_private_prefill() {
    let mut s = Script::new(&[5]);
    s.committed = vec![9];
    let mut sampler = Sampler::new(SamplingConfig::greedy(), 0).unwrap();
    let out = run_turn(
        &mut s,
        &mut sampler,
        &[1],
        2,
        &mut || true,
        DecodeScript::default(),
    );
    assert_eq!(out.completion.stop, StopReason::Cancelled);
    assert_eq!(s.committed, [9]);
    assert!(s.appends.is_empty() && s.resets == 0);
    let signal = Rc::new(Cell::new(false));
    s.cancel_inside_prefill = Some(signal.clone());
    let out = run_turn(
        &mut s,
        &mut sampler,
        &vec![1; MAX_CHUNK + 1],
        2,
        &mut || signal.get(),
        DecodeScript::default(),
    );
    assert_eq!(out.completion.stop, StopReason::Cancelled);
    assert_eq!(out.committed_tokens, 0, "no all-layer prefix was published");
    assert_eq!(out.session_status, Status::Poisoned);
    assert_eq!(s.appends.len(), 1);
    assert_eq!(s.resets, 1);
    assert!(out.emitted_ids.is_empty() && out.completion.proposals.is_empty());
}

#[test]
fn generation_cancel_after_emission_retains_unattended_id() {
    let mut s = Script::new(&[5]);
    let signal = Rc::new(Cell::new(false));
    let decoder = DecodeScript {
        cancel_on_push: Some(signal.clone()),
        ..Default::default()
    };
    let out = run_turn(
        &mut s,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &[1],
        4,
        &mut || signal.get(),
        decoder,
    );
    assert_eq!(out.completion.stop, StopReason::Cancelled);
    assert_eq!(out.emitted_ids, [5]);
    assert_eq!(out.committed_tokens, 1);
    assert_eq!(out.completion.partial.raw_text, "5");
    assert!(out.completion.proposals.is_empty());
}

#[test]
fn generation_exact_prefix_reuse_and_replacement() {
    let mut s = Script::new(&[6]);
    s.committed = vec![1];
    s.logits = row(5);
    let out = run(&mut s, &[1], 1, DecodeScript::default());
    assert_eq!(out.emitted_ids, [5]);
    assert!(s.appends.is_empty() && s.resets == 0);
    let out = run(&mut s, &[9], 1, DecodeScript::default());
    assert_eq!(out.emitted_ids, [6]);
    assert_eq!(s.committed, [9]);
    assert_eq!(s.resets, 1);
    assert_eq!(s.appends, [vec![9]]);
}

#[test]
fn generation_reset_failure_retains_actual_status_and_no_old_prefix_promise() {
    let mut s = Script::new(&[]);
    s.committed = vec![9];
    s.fail_reset = true;
    let out = run(&mut s, &[1], 2, DecodeScript::default());
    errored(&out, "reset failure");
    assert_eq!(out.session_status, Status::Poisoned);
    assert_eq!(out.committed_tokens, 1);
    assert!(s.appends.is_empty() && out.emitted_ids.is_empty());
}

#[test]
fn generation_runtime_error_keeps_emission_and_partial() {
    let mut s = Script::new(&[5]);
    s.fail_append = Some(2);
    let out = run(&mut s, &[1], 3, DecodeScript::default());
    errored(&out, "append failure");
    assert_eq!(out.emitted_ids, [5]);
    assert_eq!(out.completion.partial.raw_text, "5");
    assert!(out.decoded_complete);
    assert_eq!(out.session_status, Status::Poisoned);
    assert_eq!(out.committed_tokens, 1);
}

#[test]
fn generation_decoder_failure_keeps_all_ids_and_last_valid_partial() {
    let mut s = Script::new(&[5, 6]);
    let decoder = DecodeScript {
        fail_push: Some(2),
        ..Default::default()
    };
    let out = run(&mut s, &[1], 3, decoder);
    errored(&out, "decode failure");
    assert_eq!(out.emitted_ids, [5, 6]);
    assert_eq!(out.completion.partial.raw_text, "5");
    assert!(!out.decoded_complete);
    assert_eq!(out.session_status, Status::Ready);
    assert_eq!(s.committed, [1, 5]);
}

#[test]
fn generation_finish_failure_does_not_mask_runtime_failure() {
    let mut s = Script::new(&[5]);
    s.fail_append = Some(2);
    let decoder = DecodeScript {
        fail_finish: true,
        ..Default::default()
    };
    let out = run(&mut s, &[1], 3, decoder);
    errored(&out, "append failure");
    errored(&out, "finish failure");
    assert_eq!(out.emitted_ids, [5]);
    assert_eq!(out.completion.partial.raw_text, "5");
    assert!(!out.decoded_complete);
}

#[test]
fn generation_push_protocol_error_retains_newest_decoded_partial() {
    let mut s = Script::new(&[5, 6]);
    let decoder = DecodeScript {
        protocol_push: Some(2),
        ..Default::default()
    };
    let out = run(&mut s, &[1], 3, decoder);
    errored(&out, "malformed push");
    assert_eq!(out.emitted_ids, [5, 6]);
    assert_eq!(out.completion.partial.raw_text, "5,6");
    assert_eq!(
        out.completion.partial.protocol_error.as_deref(),
        Some("scripted malformed push")
    );
    assert!(out.decoded_complete);
    assert_eq!(s.committed, [1, 5]);
}

#[test]
fn generation_finish_protocol_error_keeps_decoded_eos_and_suppresses_proposal() {
    let mut s = Script::new(&[2]);
    let decoder = DecodeScript {
        protocol_finish: true,
        ..Default::default()
    };
    let out = run(&mut s, &[1], 1, decoder);
    errored(&out, "malformed finish");
    assert_eq!(out.emitted_ids, [2]);
    assert_eq!(out.completion.partial.raw_text, "2");
    assert_eq!(
        out.completion.partial.protocol_error.as_deref(),
        Some("scripted malformed finish")
    );
    assert!(out.decoded_complete && out.limit.is_none());
    assert_eq!(s.committed, [1]);
}

#[test]
fn generation_finish_protocol_error_preserves_original_runtime_failure() {
    let mut s = Script::new(&[5]);
    s.fail_append = Some(2);
    let decoder = DecodeScript {
        protocol_finish: true,
        ..Default::default()
    };
    let out = run(&mut s, &[1], 3, decoder);
    errored(&out, "append failure");
    errored(&out, "malformed finish");
    assert_eq!(out.emitted_ids, [5]);
    assert_eq!(out.completion.partial.raw_text, "5");
    assert!(out.completion.partial.protocol_error.is_some());
    assert!(out.decoded_complete);
    assert_eq!(out.session_status, Status::Poisoned);
}

#[test]
fn generation_whole_prompt_preflight_preserves_old_state() {
    let mut invalid = vec![1; MAX_CHUNK + 1];
    invalid[MAX_CHUNK] = 99;
    for prompt in [Vec::new(), invalid, vec![1; 301]] {
        let mut s = Script::new(&[]);
        s.committed = vec![9];
        let out = run(&mut s, &prompt, 1, DecodeScript::default());
        assert!(matches!(out.completion.stop, StopReason::Error(_)));
        assert!(out.completion.proposals.is_empty());
        assert_eq!(s.committed, [9]);
        assert_eq!(out.session_status, Status::Ready);
        assert!(s.appends.is_empty() && s.resets == 0);
    }
}

#[test]
fn generation_nonfinite_row_is_not_silently_masked_by_sampler() {
    let mut s = Script::new(&[]);
    s.committed = vec![1];
    s.logits = row(5);
    s.logits[6] = f32::NAN;
    let out = run(&mut s, &[1], 1, DecodeScript::default());
    errored(&out, "invalid native next-logit row");
    assert!(out.emitted_ids.is_empty());
    assert!(s.appends.is_empty() && s.resets == 0);
}

// Admission scripts bypass rendering; the public methods use the actual codec.
fn rendered(ids: &[u32]) -> RenderedPrompt {
    RenderedPrompt {
        text: "scripted complete prompt".into(),
        token_ids: ids.to_vec(),
        images: Vec::new(),
    }
}

// Drive's fits boundary: only the explicit capacity rejection becomes false.
fn capacity_fits(admission: Result<PromptAdmission>) -> Result<bool> {
    match admission {
        Ok(_) => Ok(true),
        Err(error) if error.downcast_ref::<PromptCapacityExceeded>().is_some() => Ok(false),
        Err(error) => Err(error),
    }
}

#[test]
fn generation_preflight_capacity_rejection_is_typed_and_nonmutating() {
    for status in [Status::Ready, Status::Poisoned] {
        let mut s = Script::new(&[5, 6]);
        s.capacity = 4;
        s.committed = vec![9];
        s.logits = row(5);
        s.status = status;
        assert!(capacity_fits(admit_prompt(&s, rendered(&[1, 3]), 2)).unwrap());
        assert!(capacity_fits(admit_prompt(&s, rendered(&[1, 3, 4, 5]), 0)).unwrap());
        for (ids, budget) in [(vec![1, 3], 3), (vec![1; 5], 0)] {
            let error = admit_prompt(&s, rendered(&ids), budget)
                .unwrap_err()
                .context("caller admission context");
            assert_eq!(
                error.downcast_ref::<PromptCapacityExceeded>(),
                Some(&PromptCapacityExceeded {
                    required_tokens: 5,
                    capacity: 4,
                })
            );
            assert!(!capacity_fits(Err(error)).unwrap());
        }
        assert_eq!(s.committed, [9]);
        assert_eq!(s.logits, row(5));
        assert_eq!(s.predictions, VecDeque::from([5, 6]));
        assert_eq!(s.status, status);
        assert!(s.appends.is_empty() && s.resets == 0);
    }
}

#[test]
fn generation_preflight_invalid_even_oversized_is_not_capacity_rejection() {
    let mut s = Script::new(&[5]);
    s.capacity = 4;
    s.committed = vec![9];
    s.logits = row(5);
    let mut oversized_invalid = vec![1; MAX_CHUNK + 1];
    oversized_invalid[MAX_CHUNK] = 99;
    for ids in [Vec::new(), vec![99], oversized_invalid] {
        let error = capacity_fits(admit_prompt(&s, rendered(&ids), 8)).unwrap_err();
        assert!(error.downcast_ref::<PromptCapacityExceeded>().is_none());
    }
    // Public preflight returns render errors before admission. The scripted
    // boundary must propagate that ordinary error, not guess from its text.
    let render_error = Err(anyhow::anyhow!("scripted render failure")).context("render");
    assert!(capacity_fits(render_error).is_err());
    assert_eq!(s.committed, [9]);
    assert_eq!(s.logits, row(5));
    assert_eq!(s.predictions, VecDeque::from([5]));
    assert_eq!(s.status, Status::Ready);
    assert!(s.appends.is_empty() && s.resets == 0);
}

#[test]
fn generation_preflight_checked_overflow_is_not_capacity_rejection() {
    let mut s = Script::new(&[5]);
    s.capacity = usize::MAX;
    s.committed = vec![9];
    s.logits = row(5);
    let error = capacity_fits(admit_prompt(&s, rendered(&[1]), usize::MAX)).unwrap_err();
    assert!(error.downcast_ref::<PromptCapacityExceeded>().is_none());
    assert_eq!(s.committed, [9]);
    assert_eq!(s.logits, row(5));
    assert_eq!(s.predictions, VecDeque::from([5]));
    assert_eq!(s.status, Status::Ready);
    assert!(s.appends.is_empty() && s.resets == 0);
}

#[test]
fn generation_preflight_reserves_every_emission_without_mutating() {
    let mut s = Script::new(&[]);
    s.capacity = 4;
    s.committed = vec![9];
    s.status = Status::Poisoned;
    let admission = admit_prompt(&s, rendered(&[1, 3]), 2).unwrap();
    assert_eq!(admission.prompt().token_ids, [1, 3]);
    assert_eq!(admission.prompt().text, "scripted complete prompt");
    assert_eq!(admission.requested_new_tokens(), 2);
    assert_eq!(admission.reserved_attended_tokens(), 4);
    assert_eq!(admission.capacity(), 4);
    assert!(admit_prompt(&s, rendered(&[1, 3]), 3).is_err());
    let zero = admit_prompt(&s, rendered(&[1, 3, 4, 5]), 0).unwrap();
    assert_eq!(zero.reserved_attended_tokens(), 4);
    assert_eq!(zero.requested_new_tokens(), 0);
    assert_eq!(s.committed, [9]);
    assert_eq!(s.status, Status::Poisoned);
    assert!(s.appends.is_empty() && s.resets == 0);
}

#[test]
fn generation_replacement_rejects_full_prompt_and_render_failure_before_reset() {
    let mut invalid = vec![1; MAX_CHUNK + 1];
    invalid[MAX_CHUNK] = 99;
    for ids in [Vec::new(), invalid, vec![1; 301]] {
        let mut s = Script::new(&[]);
        s.committed = vec![9];
        let admission = admit_prompt(&s, rendered(&ids), 1);
        assert!(matches!(
            replace_admitted(&mut s, admission, &[]),
            ReplacementOutcome::RejectedUnchanged { .. }
        ));
        assert_eq!(s.committed, [9]);
        assert_eq!(s.status, Status::Ready);
        assert!(s.appends.is_empty() && s.resets == 0);
    }
    let mut s = Script::new(&[]);
    s.committed = vec![9];
    let outcome = replace_admitted(&mut s, Err(anyhow::anyhow!("scripted render failure")), &[]);
    assert!(
        matches!(outcome, ReplacementOutcome::RejectedUnchanged { error } if error.contains("render failure"))
    );
    assert_eq!(s.committed, [9]);
    assert!(s.appends.is_empty() && s.resets == 0);
}

#[test]
fn generation_replacement_rejects_reserve_and_overflow_before_reset() {
    for budget in [300, usize::MAX] {
        let mut s = Script::new(&[]);
        s.committed = vec![9];
        let admission = admit_prompt(&s, rendered(&[1]), budget);
        let outcome = replace_admitted(&mut s, admission, &[]);
        let ReplacementOutcome::RejectedUnchanged { error } = outcome else {
            panic!("must reject")
        };
        assert!(error.contains(if budget == usize::MAX {
            "overflows"
        } else {
            "exceeds"
        }));
        assert_eq!(s.committed, [9]);
        assert_eq!(s.status, Status::Ready);
        assert!(s.appends.is_empty() && s.resets == 0);
    }
}

#[test]
fn generation_replacement_success_is_empty_ready_not_prefilled() {
    let mut s = Script::new(&[]);
    s.committed = vec![1]; // Even an exact old prefix is deliberately reset.
    s.logits = row(5);
    let admission = admit_prompt(&s, rendered(&[1]), 0);
    let ReplacementOutcome::ReadyForAssignment { admission, .. } =
        replace_admitted(&mut s, admission, &[])
    else {
        panic!("reset must succeed")
    };
    assert_eq!(admission.prompt().token_ids, [1]);
    assert_eq!(s.resets, 1);
    assert!(s.committed.is_empty() && s.logits.is_empty() && s.appends.is_empty());
    assert_eq!(s.status, Status::Ready);
}

#[test]
fn generation_saved_prefix_uses_boundary_logits_and_only_prefills_suffix() {
    let mut s = Script::new(&[]);
    s.saved_prefixes = vec![vec![1, 2]];
    s.committed = vec![1, 2, 9];
    s.logits = row(5);
    let output = run(&mut s, &[1, 2], 1, DecodeScript::default());
    assert_eq!(
        output.emitted_ids,
        [11],
        "exact seed uses saved EOS logits, not later-tail logits"
    );
    assert_eq!(s.restored, 1);
    assert!(s.appends.is_empty() && s.resets == 0);
    s.committed.push(9);
    s.predictions.push_back(11);
    let output = run(&mut s, &[1, 2, 3], 1, DecodeScript::default());
    assert_eq!(output.emitted_ids, [11]);
    assert_eq!(s.appends, [vec![3]]);
    assert_eq!(s.restored, 2);
    s.predictions.push_back(11);
    let _ = run(&mut s, &[1], 1, DecodeScript::default());
    assert_eq!(
        s.resets, 1,
        "a shorter common prefix cannot use a later Mamba boundary"
    );
    assert_eq!(s.appends.last().unwrap(), &[1]);
}

#[test]
fn generation_saved_prefix_refusal_cancel_and_restore_failure_preserve_control_contract() {
    let mut s = Script::new(&[]);
    s.saved_prefixes = vec![vec![1, 2]];
    s.committed = vec![1, 2, 9];
    s.logits = row(5);
    s.capacity = 3;
    let invalid = admit_prompt(&s, rendered(&[1, 2]), 2);
    assert!(matches!(
        replace_admitted(&mut s, invalid, &[]),
        ReplacementOutcome::RejectedUnchanged { .. }
    ));
    assert_eq!(s.restored, 0);
    let output = run_turn(
        &mut s,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &[1, 2],
        1,
        &mut || true,
        DecodeScript::default(),
    );
    assert!(matches!(output.completion.stop, StopReason::Cancelled));
    assert_eq!(s.committed, [1, 2, 9]);
    assert_eq!(s.restored, 0);
    s.fail_reset = true;
    let admitted = admit_prompt(&s, rendered(&[1, 2]), 1);
    assert!(matches!(
        replace_admitted(&mut s, admitted, &[]),
        ReplacementOutcome::ResetFailedTerminal { .. }
    ));
    assert_eq!(s.status, Status::Poisoned);
    assert!(s.appends.is_empty());
}

#[test]
fn generation_replacement_reset_failure_is_terminal_not_rejected_unchanged() {
    let mut s = Script::new(&[]);
    s.committed = vec![9];
    s.fail_reset = true;
    let admission = admit_prompt(&s, rendered(&[1]), 2);
    let outcome = replace_admitted(&mut s, admission, &[]);
    assert!(matches!(outcome, ReplacementOutcome::ResetFailedTerminal {
            error, session_status: Status::Poisoned, committed_tokens: 1
        } if error.contains("reset failure")));
    assert_eq!(s.status, Status::Poisoned);
    assert_eq!(s.resets, 1);
    assert!(s.appends.is_empty());
    // Retained count is diagnostic; the outcome makes no rollback assertion.
    assert_eq!(s.committed, [9]);
}

struct MultimodalScript {
    capacity: usize,
    committed: Vec<u32>,
    committed_images: Vec<RenderedImageSpan>,
    status: Status,
    predictions: VecDeque<u32>,
    logits: Vec<f32>,
    prefills: Vec<(Vec<u32>, Vec<(usize, [u8; 32], usize)>)>,
    resets: usize,
    restored: usize,
    saved_prefix: Option<(Vec<u32>, Vec<RenderedImageSpan>)>,
}

impl MultimodalScript {
    fn new(predictions: &[u32]) -> Self {
        Self {
            capacity: 300,
            committed: Vec::new(),
            committed_images: Vec::new(),
            status: Status::Ready,
            predictions: predictions.iter().copied().collect(),
            logits: Vec::new(),
            prefills: Vec::new(),
            resets: 0,
            restored: 0,
            saved_prefix: None,
        }
    }

    fn row(id: u32) -> Vec<f32> {
        let mut values = vec![0.0; 32];
        values[id as usize] = 1.0;
        values
    }

    fn spans_match(
        prompt_images: &[RenderedImageSpan],
        prefix_len: usize,
        committed: &[RenderedImageSpan],
    ) -> bool {
        let mut matched = 0usize;
        for span in prompt_images {
            if span.start < prefix_len {
                if span.start + span.len > prefix_len || committed.get(matched) != Some(span) {
                    return false;
                }
                matched += 1;
            }
        }
        matched == committed.len()
    }
}

impl Runtime for MultimodalScript {
    fn context_capacity(&self) -> usize {
        self.capacity
    }
    fn vocabulary_size(&self) -> usize {
        32
    }
    fn committed_ids(&self) -> &[u32] {
        &self.committed
    }
    fn status(&self) -> Status {
        self.status
    }
    fn last_logits(&self) -> Option<&[f32]> {
        (self.status == Status::Ready && !self.committed.is_empty()).then_some(&self.logits)
    }
    fn reset(&mut self) -> Result<()> {
        self.resets += 1;
        self.committed.clear();
        self.committed_images.clear();
        self.logits.clear();
        self.status = Status::Ready;
        Ok(())
    }
    fn append(&mut self, ids: &[u32]) -> Result<()> {
        self.committed.extend_from_slice(ids);
        self.logits = Self::row(self.predictions.pop_front().expect("next logits"));
        self.status = Status::Ready;
        Ok(())
    }
    fn prefill(
        &mut self,
        ids: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome> {
        if cancelled() {
            return Ok(PrefillOutcome::Cancelled);
        }
        self.append(ids)?;
        Ok(PrefillOutcome::Completed)
    }
}

impl MultimodalRuntime for MultimodalScript {
    type Embedding = usize;
    fn can_reuse_multimodal(&self, ids: &[u32], images: &[RenderedImageSpan]) -> bool {
        self.status == Status::Ready
            && ids.starts_with(&self.committed)
            && Self::spans_match(images, self.committed.len(), &self.committed_images)
    }
    fn planned_multimodal_from(&self, ids: &[u32], images: &[RenderedImageSpan]) -> usize {
        if self.can_reuse_multimodal(ids, images) {
            self.committed.len()
        } else if let Some((p_ids, p_imgs)) = &self.saved_prefix {
            if ids.starts_with(p_ids) && Self::spans_match(images, p_ids.len(), p_imgs) {
                p_ids.len()
            } else {
                0
            }
        } else {
            0
        }
    }
    fn reset_for_multimodal_prompt(
        &mut self,
        ids: &[u32],
        images: &[RenderedImageSpan],
    ) -> Result<()> {
        if let Some((p_ids, p_imgs)) = self.saved_prefix.clone() {
            if ids.starts_with(&p_ids) && Self::spans_match(images, p_ids.len(), &p_imgs) {
                self.committed = p_ids;
                self.committed_images = p_imgs;
                self.logits = Self::row(11);
                self.restored += 1;
                self.status = Status::Ready;
                return Ok(());
            }
        }
        self.reset()
    }
    fn prefill_multimodal(
        &mut self,
        ids: &[u32],
        images: &[(usize, [u8; 32], &usize)],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<PrefillOutcome> {
        if cancelled() {
            return Ok(PrefillOutcome::Cancelled);
        }
        let base = self.committed.len();
        let recorded: Vec<(usize, [u8; 32], usize)> =
            images.iter().map(|&(s, d, &len)| (s, d, len)).collect();
        self.prefills.push((ids.to_vec(), recorded));
        self.committed.extend_from_slice(ids);
        for &(start, digest, len) in images {
            self.committed_images.push(RenderedImageSpan {
                start: base + start,
                len: *len,
                digest,
            });
        }
        self.logits = Self::row(self.predictions.pop_front().expect("next logits"));
        self.status = Status::Ready;
        Ok(PrefillOutcome::Completed)
    }
}

fn synthetic_prepared(num_tokens: usize) -> PreparedVisionImage {
    use super::super::vision_input::VisionGrid;
    PreparedVisionImage {
        grid: VisionGrid {
            patch_rows: 2,
            patch_cols: num_tokens * 2,
            patch_size: 4,
            downsample_factor: 2,
        },
        patch_input_dim: 48,
        patches: vec![0.0; 2 * num_tokens * 2 * 48],
    }
}

#[test]
fn generation_multimodal_dedup_missing_and_prefix_reuse_control_flow() {
    let d1 = [0x11; 32];
    let d2 = [0x22; 32];
    let d3 = [0x33; 32];
    // Prompt containing digest d1 TWICE in the suffix (at 2..4 and 6..8).
    let repeated_prompt = RenderedPrompt {
        text: "scripted".into(),
        token_ids: vec![1, 19, 18, 18, 20, 19, 18, 18, 20, 5],
        images: vec![
            RenderedImageSpan {
                start: 2,
                len: 2,
                digest: d1,
            },
            RenderedImageSpan {
                start: 6,
                len: 2,
                digest: d1,
            },
        ],
    };

    // 1. Missing vision tower fails cleanly before any reset/mutation.
    let mut script = MultimodalScript::new(&[11]);
    script.committed = vec![9];
    let map_d1 = BTreeMap::from([(d1, synthetic_prepared(2))]);
    let out = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &repeated_prompt,
        &map_d1,
        None,
        1,
        &mut || false,
        DecodeScript::default(),
    );
    errored(&out, "no vision tower");
    assert_eq!(script.committed, [9]);
    assert_eq!(script.resets, 0);

    // 2. Missing digest or mismatched token count fails cleanly before encoding/reset.
    let encode_calls = Cell::new(0usize);
    let mut enc = |p: &PreparedVisionImage| -> Result<usize> {
        encode_calls.set(encode_calls.get() + 1);
        Ok(p.num_image_tokens())
    };
    let out_missing = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &repeated_prompt,
        &BTreeMap::new(),
        Some(&mut enc),
        1,
        &mut || false,
        DecodeScript::default(),
    );
    errored(&out_missing, "missing prepared vision image");
    assert_eq!(encode_calls.get(), 0);
    assert_eq!(script.committed, [9]);
    assert_eq!(script.resets, 0);

    let bad_count_map = BTreeMap::from([(d1, synthetic_prepared(3))]);
    let out_mismatch = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &repeated_prompt,
        &bad_count_map,
        Some(&mut enc),
        1,
        &mut || false,
        DecodeScript::default(),
    );
    errored(&out_mismatch, "disagrees with rendered span length");
    assert_eq!(encode_calls.get(), 0);
    assert_eq!(script.committed, [9]);

    // 3. Repeated digest in suffix calls encoder ONCE while scattering both spans.
    let out_dedup = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &repeated_prompt,
        &map_d1,
        Some(&mut enc),
        1,
        &mut || false,
        DecodeScript::default(),
    );
    assert_eq!(out_dedup.emitted_ids, [11]);
    assert_eq!(
        encode_calls.get(),
        1,
        "repeated suffix digest must encode once"
    );
    assert_eq!(script.prefills.len(), 1);
    assert_eq!(script.prefills[0].1, vec![(2, d1, 2), (6, d1, 2)]);

    // 4. Follow-up extending committed multimodal prefix does NOT re-encode d1,
    //    succeeding even with an empty images map and vision=None!
    let mut followup = repeated_prompt.clone();
    followup.token_ids.extend_from_slice(&[7, 8]);
    script.predictions.push_back(11);
    let out_followup = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &followup,
        &BTreeMap::new(),
        None,
        1,
        &mut || false,
        DecodeScript::default(),
    );
    assert_eq!(out_followup.emitted_ids, [11]);
    assert_eq!(encode_calls.get(), 1);
    assert_eq!(script.resets, 1);
    assert_eq!(script.prefills.len(), 2);
    assert_eq!(script.prefills[1].0, vec![7, 8]);
    assert!(script.prefills[1].1.is_empty());

    // 5. Same token IDs with a DIFFERENT image digest forces reset and re-encode.
    let mut changed = repeated_prompt.clone();
    changed.images[0].digest = d2;
    changed.images[1].digest = d3;
    let map_d2_d3 = BTreeMap::from([(d2, synthetic_prepared(2)), (d3, synthetic_prepared(2))]);
    script.predictions.push_back(11);
    let out_changed = run_turn_multimodal(
        &mut script,
        &mut Sampler::new(SamplingConfig::greedy(), 0).unwrap(),
        &changed,
        &map_d2_d3,
        Some(&mut enc),
        1,
        &mut || false,
        DecodeScript::default(),
    );
    assert_eq!(out_changed.emitted_ids, [11]);
    assert_eq!(encode_calls.get(), 3, "two new distinct digests encoded");
    assert_eq!(script.resets, 2);
    assert_eq!(script.committed_images, changed.images);

    // 6. admit_multimodal_prompt and replace_admitted_multimodal checks.
    script.capacity = 10;
    let bad_span = RenderedPrompt {
        text: "bad".into(),
        token_ids: vec![1; 12],
        images: vec![RenderedImageSpan {
            start: 1,
            len: 2,
            digest: d1,
        }],
    };
    let err = admit_multimodal_prompt(&script, bad_span, 1).unwrap_err();
    assert!(err.downcast_ref::<PromptCapacityExceeded>().is_none());
    let cap_err = admit_multimodal_prompt(&script, repeated_prompt.clone(), 1).unwrap_err();
    assert!(cap_err.downcast_ref::<PromptCapacityExceeded>().is_some());

    script.capacity = 300;
    script.saved_prefix = Some((
        repeated_prompt.token_ids.clone(),
        repeated_prompt.images.clone(),
    ));
    let admission = admit_multimodal_prompt(&script, followup.clone(), 1);
    assert!(matches!(
        replace_admitted_multimodal(&mut script, admission, &[]),
        ReplacementOutcome::ReadyForAssignment { .. }
    ));
    assert_eq!(script.restored, 1);
    assert_eq!(script.committed_images, repeated_prompt.images);

    let mismatch_admission = admit_multimodal_prompt(&script, changed, 1);
    assert!(matches!(
        replace_admitted_multimodal(&mut script, mismatch_admission, &[]),
        ReplacementOutcome::ReadyForAssignment { .. }
    ));
    assert_eq!(
        script.restored, 1,
        "digest mismatch must reset, not restore"
    );
    assert!(script.committed.is_empty());
    assert!(script.committed_images.is_empty());
}

fn synthetic_vision_tokenizer_bytes() -> Vec<u8> {
    use serde_json::json;
    const MARKERS: [&str; 21] = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<image>",
        "<img>",
        "</img>",
    ];
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for id in 0..1000usize {
        let text = MARKERS
            .get(id)
            .map(|s| (*s).to_string())
            .unwrap_or_else(|| format!("<SPECIAL_{id}>"));
        vocab.insert(text.clone(), json!(id));
        added.push(json!({
            "id": id,
            "content": text,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": !(12..=17).contains(&id),
        }));
    }
    let mut chars: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    chars.sort();
    for (i, ch) in chars.into_iter().enumerate() {
        vocab.insert(ch.to_string(), json!(1000 + i));
    }
    serde_json::to_vec(&json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        },
        "added_tokens": added
    }))
    .unwrap()
}

#[test]
fn generation_gpu_end_to_end_vision_tower_generator_multimodal_turn() {
    use super::super::{
        chat::{ContentPart, MultimodalHistory, MultimodalMessage},
        session::{tests::fixture_hybrid_no_moe, Limits},
        vision::tests::synthetic_tower_for_llm_hidden,
        vision_input::{prepare_image, Pixels, Raster},
    };
    use cubecl::cuda::CudaDevice;

    let device = CudaDevice { index: 0 };
    let tower = synthetic_tower_for_llm_hidden(device.clone(), 4096);
    let tok_bytes = synthetic_vision_tokenizer_bytes();
    let (snapshot, source, layers) = fixture_hybrid_no_moe(256, 1256, Some(&tok_bytes));
    let lim = Limits {
        capacity: 256,
        max_resident_bytes: 512 << 20,
        max_chunk_bytes: 512 << 20,
    };
    let session = Session::from_snapshot(snapshot, source, &layers, device, lim).unwrap();
    let mut generator = Generator::new(session).unwrap().with_vision(tower.clone());
    assert!(generator.vision().is_some());

    // Build two visually distinct 16x16 RGB8 images that resolve to the exact same token count.
    let rgb_a = vec![240u8; 16 * 16 * 3];
    let rgb_b: Vec<u8> = (0..16 * 16 * 3)
        .map(|i| if (i / 3) % 2 == 0 { 10 } else { 250 })
        .collect();
    let prep_a = prepare_image(
        tower.config(),
        Raster {
            width: 16,
            height: 16,
            pixels: Pixels::Rgb8(&rgb_a),
        },
    )
    .unwrap();
    let prep_b = prepare_image(
        tower.config(),
        Raster {
            width: 16,
            height: 16,
            pixels: Pixels::Rgb8(&rgb_b),
        },
    )
    .unwrap();
    assert_eq!(prep_a.num_image_tokens(), prep_b.num_image_tokens());
    let image_tokens = prep_a.num_image_tokens();
    let digest_a = [0xa1; 32];
    let digest_b = [0xb2; 32];

    let make_hist = |digest: [u8; 32], followup: Option<&str>| {
        let mut messages = vec![MultimodalMessage::User(vec![
            ContentPart::Image {
                token_count: image_tokens,
                digest,
            },
            ContentPart::Text("what is shown?".into()),
        ])];
        if let Some(text) = followup {
            messages.push(MultimodalMessage::Assistant {
                reasoning: String::new(),
                answer: "ok".into(),
                tool_calls: vec![],
            });
            messages.push(MultimodalMessage::User(vec![ContentPart::Text(
                text.into(),
            )]));
        }
        MultimodalHistory {
            system: "sys".into(),
            rendered_system: None,
            messages,
        }
    };

    let opts = TurnOptions {
        enable_thinking: false,
        tools_enabled: false,
        max_new_tokens: 1,
    };
    let hist_a = make_hist(digest_a, None);
    let hist_b = make_hist(digest_b, None);

    // Pure CPU preflight_multimodal checks without encoding or mutating session.
    let admitted_a = generator.preflight_multimodal(&hist_a, opts).unwrap();
    let admitted_b = generator.preflight_multimodal(&hist_b, opts).unwrap();
    assert_eq!(
        admitted_a.prompt().token_ids,
        admitted_b.prompt().token_ids,
        "identical text and token count must produce identical token IDs"
    );
    assert_eq!(admitted_a.prompt().images.len(), 1);
    assert!(generator.session().committed_ids().is_empty());

    // Turn A: real CUDA vision encode -> real BF16 scatter -> real hybrid forward.
    let map_a = BTreeMap::from([(digest_a, prep_a)]);
    let out_a = generator.turn_multimodal(&hist_a, &map_a, opts, || false);
    assert!(
        !matches!(out_a.completion.stop, StopReason::Error(_)),
        "turn A failed: {:?}",
        out_a.completion.stop
    );
    assert_eq!(out_a.session_status, Status::Ready);
    assert_eq!(generator.session().committed_images().len(), 1);
    assert_eq!(generator.session().committed_images()[0].digest, digest_a);
    let logits_a = generator.session().last_logits().unwrap().values.to_vec();
    assert!(logits_a.iter().all(|v| v.is_finite()));

    // Turn B: identical token IDs, DIFFERENT image digest -> must reset, encode B, and produce
    // measurably different logits on GPU.
    let map_b = BTreeMap::from([(digest_b, prep_b)]);
    let out_b = generator.turn_multimodal(&hist_b, &map_b, opts, || false);
    assert!(
        !matches!(out_b.completion.stop, StopReason::Error(_)),
        "turn B failed: {:?}",
        out_b.completion.stop
    );
    assert_eq!(out_b.session_status, Status::Ready);
    assert_eq!(generator.session().committed_images()[0].digest, digest_b);
    let logits_b = generator.session().last_logits().unwrap().values.to_vec();
    assert!(logits_b.iter().all(|v| v.is_finite()));
    let diff = logits_a
        .iter()
        .zip(&logits_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff > 1e-3,
        "distinct synthetic vision tower outputs must produce different GPU logits (diff={diff})"
    );

    // Follow-up turn extending hist_b: detach vision AND pass empty map -> succeeds purely by
    // reusing committed multimodal prefix without re-encoding image B!
    let committed_before = generator.session().committed_ids().len();
    let hist_b_followup = make_hist(digest_b, Some("follow up"));
    generator.set_vision(None);
    assert!(generator.vision().is_none());
    let out_followup =
        generator.turn_multimodal(&hist_b_followup, &BTreeMap::new(), opts, || false);
    assert!(
        !matches!(out_followup.completion.stop, StopReason::Error(_)),
        "follow-up turn reusing committed image failed: {:?}",
        out_followup.completion.stop
    );
    assert_eq!(out_followup.session_status, Status::Ready);
    assert!(generator.session().committed_ids().len() > committed_before);
    assert_eq!(generator.session().committed_images().len(), 1);
    assert_eq!(generator.session().committed_images()[0].digest, digest_b);

    // Uncommitted new image with vision detached refuses cleanly without mutating session.
    let committed_after_followup = generator.session().committed_ids().to_vec();
    let out_no_vision = generator.turn_multimodal(&hist_a, &map_a, opts, || false);
    errored(&out_no_vision, "no vision tower");
    assert_eq!(generator.session().status(), Status::Ready);
    assert_eq!(
        generator.session().committed_ids(),
        committed_after_followup.as_slice()
    );

    // prepare_multimodal_history_replacement resets cleanly to ReadyForAssignment.
    let rep = generator.prepare_multimodal_history_replacement(&hist_a, opts);
    assert!(matches!(
        rep,
        ReplacementOutcome::ReadyForAssignment {
            offered_seals,
            ..
        } if offered_seals.is_empty()
    ));
    assert!(generator.session().committed_ids().is_empty());
    assert!(generator.session().committed_images().is_empty());
}

/// Multi-boundary cover sequences over the scripted runtime's model of a Session:
/// restore deepest matching boundary first, drop invalidated deeper boundaries,
/// and schedule forward sealing for deeper offered boundaries.
#[test]
fn sealed_replacement_reuses_deepest_level_and_reseals_forward() {
    let mut s = Script::new(&[11; 16]);
    let wake = |s: &mut Script, prompt: &[u32], seals: &[usize]| {
        let admission = admit_prompt(s, rendered(prompt), 1);
        let ReplacementOutcome::ReadyForAssignment {
            offered_seals,
            reset,
            ..
        } = replace_admitted(s, admission, seals)
        else {
            panic!("replacement must succeed")
        };
        assert_eq!(offered_seals, seals);
        let reused = s.committed.len();
        let output = run(s, prompt, 1, DecodeScript::default());
        assert_eq!(output.session_status, Status::Ready);
        assert_eq!(s.committed, prompt, "the whole prompt is attended");
        (reset, reused)
    };
    // First wake: nothing saved yet; reseal at [2, 4, 6].
    assert_eq!(
        wake(&mut s, &[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4, 6]),
        (
            PromptReset::Resealed {
                seals: vec![2, 4, 6]
            },
            0
        )
    );
    assert_eq!(
        s.saved_prefixes,
        vec![vec![1, 2], vec![1, 2, 3, 4], vec![1, 2, 3, 4, 5, 6]]
    );
    // (1) append-only past B2: deepest boundary 6 restores, no forward seals.
    assert_eq!(
        wake(&mut s, &[1, 2, 3, 4, 5, 6, 9, 10], &[2, 4, 6]),
        (
            PromptReset::Restored {
                tokens: 6,
                seals: vec![]
            },
            6
        )
    );
    assert_eq!(s.appends.last().unwrap(), &[9, 10]);
    // (2) young-bucket edit between B1=4 and B2=6: restores 4, reseals 7 forward.
    assert_eq!(
        wake(&mut s, &[1, 2, 3, 4, 12, 13, 14, 15], &[2, 4, 7]),
        (
            PromptReset::Restored {
                tokens: 4,
                seals: vec![7]
            },
            4
        )
    );
    assert_eq!(s.appends.last().unwrap(), &[12, 13, 14, 15]);
    assert_eq!(
        s.saved_prefixes,
        vec![vec![1, 2], vec![1, 2, 3, 4], vec![1, 2, 3, 4, 12, 13, 14]]
    );
    // (3) mid-bucket edit between B0=2 and B1=4: restores 2, drops 4/7, reseals [5, 7].
    assert_eq!(
        wake(&mut s, &[1, 2, 8, 9, 10, 11, 12, 13], &[2, 5, 7]),
        (
            PromptReset::Restored {
                tokens: 2,
                seals: vec![5, 7]
            },
            2
        )
    );
    assert_eq!(s.appends.last().unwrap(), &[8, 9, 10, 11, 12, 13]);
    assert_eq!(
        s.saved_prefixes,
        vec![
            vec![1, 2],
            vec![1, 2, 8, 9, 10],
            vec![1, 2, 8, 9, 10, 11, 12]
        ]
    );
    // (4) old-bucket edit before B0=2: clears all, reseals [2, 5, 7].
    assert_eq!(
        wake(&mut s, &[9, 2, 8, 9, 10, 11, 12, 13], &[2, 5, 7]),
        (
            PromptReset::Resealed {
                seals: vec![2, 5, 7]
            },
            0
        )
    );
    assert_eq!(s.saved_prefixes[0], vec![9, 2]);
    // An owner not admitted as seeded clears on miss.
    s.reseedable = false;
    assert_eq!(
        wake(&mut s, &[3, 3, 3, 6], &[2, 3]),
        (PromptReset::Cleared, 0)
    );
    assert!(s.saved_prefixes.is_empty() && s.seed.is_none());
}

#[test]
fn reseal_plan_restores_deepest_first_and_reseals_only_when_admitted() {
    use super::super::session::reseal_plan;
    let yes = |_: usize, _: usize, _: &[usize]| true;
    let ids = [1, 2, 3, 4, 5, 6];
    let saved: [&[u32]; 3] = [&[1, 2], &[1, 2, 3, 4], &[1, 2, 3, 4, 9, 9]];
    // Deepest matching boundary is 4; forward seal 5 > 4 is scheduled.
    assert_eq!(
        reseal_plan(&saved, false, true, &ids, &[2, 4, 5], yes),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![5]
        }
    );
    // All offered seals <= restored boundary: restore with no forward seals.
    assert_eq!(
        reseal_plan(&saved, false, true, &ids, &[2, 4], yes),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![]
        }
    );
    // Invalid / duplicate / unsorted / out-of-range offered seals still restore
    // matching prefix without scheduling forward seals, and clear on miss.
    for bad in [&[0, 5][..], &[4, 4][..], &[5, 3][..], &[2, 7][..]] {
        assert_eq!(
            reseal_plan(&saved, false, true, &ids, bad, yes),
            PromptReset::Restored {
                tokens: 4,
                seals: vec![]
            }
        );
        assert_eq!(
            reseal_plan(&[&[9, 9]], false, true, &ids, bad, yes),
            PromptReset::Cleared
        );
    }
    // Unadmitted forward seal still restores the matching prefix (seals: []).
    let mut asked = None;
    assert_eq!(
        reseal_plan(
            &saved,
            false,
            true,
            &ids,
            &[2, 4, 5],
            |prompt, restored, fwd| {
                asked = Some((prompt, restored, fwd.to_vec()));
                false
            }
        ),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![]
        }
    );
    assert_eq!(asked, Some((6, 4, vec![5])));
    // Miss reseals when admitted.
    assert_eq!(
        reseal_plan(&[&[1, 9]], false, true, &ids, &[2, 4], yes),
        PromptReset::Resealed { seals: vec![2, 4] }
    );
    // Incomplete publication (seed_pending = true) refuses to restore.
    assert_eq!(
        reseal_plan(&saved, true, true, &ids, &[2, 4], yes),
        PromptReset::Resealed { seals: vec![2, 4] }
    );
    // Empty seals on miss -> Cleared.
    assert_eq!(
        reseal_plan(&[], false, true, &ids, &[], yes),
        PromptReset::Cleared
    );
    // Non-reseedable owner restores on hit (without forward seals) and clears on miss.
    assert_eq!(
        reseal_plan(&saved, false, false, &ids, &[2, 4, 5], yes),
        PromptReset::Restored {
            tokens: 4,
            seals: vec![]
        }
    );
    assert_eq!(
        reseal_plan(&[], false, false, &ids, &[2, 4], yes),
        PromptReset::Cleared
    );
    // Unadmitted miss -> Cleared.
    let mut miss_asked = None;
    assert_eq!(
        reseal_plan(&[], false, true, &ids, &[2, 4], |prompt, restored, fwd| {
            miss_asked = Some((prompt, restored, fwd.to_vec()));
            false
        }),
        PromptReset::Cleared
    );
    assert_eq!(miss_asked, Some((6, 0, vec![2, 4])));
}

#[test]
fn prefix_token_ids_zero_messages_renders_system_frame_with_tool_schemas() {
    use super::super::{
        chat::{ContentPart, Message, MultimodalHistory, MultimodalMessage},
        ingress::tokenizer_binding,
    };
    use triblespace::core::blob::MemoryBlobStore;
    use triblespace::prelude::SnapshotSource;

    let bytes = synthetic_vision_tokenizer_bytes();
    let mut blobs = MemoryBlobStore::new();
    let fragment = tokenizer_binding::save(&bytes, "prefix-zero-fixture", &mut blobs).unwrap();
    blobs.union(fragment.blobs().clone());
    let binding = fragment.root().unwrap();
    let facts = fragment.facts();
    let base = tokenizer_binding::bases(facts, binding).next().unwrap();
    let pre = tokenizer_binding::pre_tokenizers(facts, binding)
        .next()
        .unwrap();
    let codec = ChatCodec::rebuild(facts, &blobs.snapshot().unwrap(), binding, base, pre)
        .unwrap()
        .with_tools(Tools::exec_only());

    let history = History {
        system: "system policy".into(),
        rendered_system: None,
        messages: vec![
            Message::User("first user".into()),
            Message::Assistant {
                reasoning: String::new(),
                answer: "first answer".into(),
                tool_calls: vec![],
            },
        ],
    };
    let full = codec
        .render_adapted(
            &history,
            RenderOptions {
                enable_thinking: true,
                medium_effort: false,
                add_generation_prompt: true,
                tools_enabled: true,
            },
        )
        .unwrap();
    let frame_with_tools =
        prefix_token_ids(&codec, &history, &full.token_ids, 0, true, true).unwrap();
    assert!(!frame_with_tools.is_empty());
    assert!(frame_with_tools.len() < full.token_ids.len());
    assert!(full.token_ids.starts_with(&frame_with_tools));
    let decoded_frame = codec.decode(&frame_with_tools).unwrap();
    assert!(decoded_frame.contains("system policy"));
    assert!(decoded_frame.contains("<name>exec</name>"));
    assert!(!decoded_frame.contains("first user"));

    let one_msg = prefix_token_ids(&codec, &history, &full.token_ids, 1, true, true).unwrap();
    assert!(one_msg.len() > frame_with_tools.len());
    assert!(full.token_ids.starts_with(&one_msg));

    // Multimodal counterpart also seals at the system frame for 0 messages.
    let mm_history = MultimodalHistory {
        system: "system policy".into(),
        rendered_system: None,
        messages: vec![MultimodalMessage::User(vec![
            ContentPart::Image {
                token_count: 2,
                digest: [0x55; 32],
            },
            ContentPart::Text("describe".into()),
        ])],
    };
    let mm_full = codec
        .render_multimodal(
            &mm_history,
            RenderOptions {
                enable_thinking: true,
                medium_effort: false,
                add_generation_prompt: true,
                tools_enabled: true,
            },
        )
        .unwrap();
    let mm_frame =
        prefix_multimodal_token_ids(&codec, &mm_history, &mm_full, 0, true, true).unwrap();
    assert_eq!(mm_frame, frame_with_tools);
    assert!(mm_full.token_ids.starts_with(&mm_frame));
    let mm_one = prefix_multimodal_token_ids(&codec, &mm_history, &mm_full, 1, true, true).unwrap();
    assert!(mm_one.len() > mm_frame.len());
    assert!(mm_full.token_ids.starts_with(&mm_one));

    // Explicit distinction: &[0] seals the system frame; &[] offers no seals.
    assert_eq!(
        collect_text_seals(&codec, &history, &full.token_ids, &[0], true, true),
        vec![frame_with_tools.len()]
    );
    assert!(collect_text_seals(&codec, &history, &full.token_ids, &[], true, true).is_empty());
    assert_eq!(
        collect_multimodal_seals(&codec, &mm_history, &mm_full, &[0], true, true),
        vec![mm_frame.len()]
    );
    assert!(collect_multimodal_seals(&codec, &mm_history, &mm_full, &[], true, true).is_empty());

    // Multi-boundary seal collection accepts strictly increasing message counts
    // and rejects unsorted/duplicate slices cleanly.
    assert_eq!(
        collect_text_seals(&codec, &history, &full.token_ids, &[0, 1, 2], true, true),
        vec![
            frame_with_tools.len(),
            one_msg.len(),
            prefix_token_ids(&codec, &history, &full.token_ids, 2, true, true)
                .unwrap()
                .len()
        ]
    );
    assert!(collect_text_seals(&codec, &history, &full.token_ids, &[1, 0], true, true).is_empty());
    assert!(collect_text_seals(&codec, &history, &full.token_ids, &[1, 1], true, true).is_empty());
    assert!(collect_text_seals(&codec, &history, &full.token_ids, &[99], true, true).is_empty());
    assert_eq!(
        collect_multimodal_seals(&codec, &mm_history, &mm_full, &[0, 1], true, true),
        vec![mm_frame.len(), mm_one.len()]
    );
    assert!(
        collect_multimodal_seals(&codec, &mm_history, &mm_full, &[1, 0], true, true).is_empty()
    );
}
