//! Host unit tests and GB10 CUDA GPU verification/timing tests for cooperative
//! multi-owner `Generator` grouped decode.
//!
//! Host tests exercise the exact same control-plane state machine
//! (`begin_grouped_turn_inner` / `step_grouped_inner`) via a scripted
//! `GroupedRuntime` without a CPU model or numerical oracle.
//!
//! GPU tests run on the 6-layer synthetic Nemotron-H hybrid
//! (`Mamba, Moe, Attention, Mamba, Moe, Attention`; 512 experts, top_k=22,
//! NVFP4 weights, W4A4 activations) with real `ChatCodec`, `Generator`, and
//! `Session::from_device_model`.

use super::super::chat::{Invocation, Message, Tools};
use super::*;
use std::{cell::Cell, collections::VecDeque, rc::Rc, time::Instant};

// ============================================================================
// Scripted Host Runtime (control-plane tests only; zero math oracle)
// ============================================================================

#[derive(Default)]
struct SharedBank {
    stopped: Cell<bool>,
    dispatches: Cell<usize>,
    batch_sizes: std::cell::RefCell<Vec<usize>>,
    fail_on_dispatch: Cell<Option<usize>>,
    predispatch_fail_on: Cell<Option<usize>>,
}

struct GroupedScript {
    bank: Rc<SharedBank>,
    capacity: usize,
    vocab: usize,
    committed: Vec<u32>,
    status: Status,
    predictions: VecDeque<Vec<f32>>,
    logits: Vec<f32>,
    prefills: Vec<Vec<u32>>,
    chunk_calls: Vec<(Vec<u32>, bool)>,
    pending_seals: Vec<usize>,
    published_seals: Vec<usize>,
    grouped_tokens: Vec<u32>,
    resets: usize,
}

fn one_hot(vocab: usize, id: u32) -> Vec<f32> {
    let mut row = vec![0.0f32; vocab];
    row[id as usize] = 1.0;
    row
}

impl GroupedScript {
    fn new(bank: Rc<SharedBank>, predictions: &[u32]) -> Self {
        let vocab = 16;
        Self {
            bank,
            capacity: 64,
            vocab,
            committed: Vec::new(),
            status: Status::Ready,
            predictions: predictions.iter().map(|&id| one_hot(vocab, id)).collect(),
            logits: Vec::new(),
            prefills: Vec::new(),
            chunk_calls: Vec::new(),
            pending_seals: Vec::new(),
            published_seals: Vec::new(),
            grouped_tokens: Vec::new(),
            resets: 0,
        }
    }
}

impl Runtime for GroupedScript {
    fn context_capacity(&self) -> usize {
        self.capacity
    }
    fn vocabulary_size(&self) -> usize {
        self.vocab
    }
    fn committed_ids(&self) -> &[u32] {
        &self.committed
    }
    fn status(&self) -> Status {
        if self.bank.stopped.get() {
            Status::Poisoned
        } else {
            self.status
        }
    }
    fn last_logits(&self) -> Option<&[f32]> {
        (self.status() == Status::Ready && !self.committed.is_empty() && !self.logits.is_empty())
            .then_some(&self.logits)
    }
    fn can_reuse(&self, ids: &[u32]) -> bool {
        self.status() == Status::Ready
            && ids.starts_with(&self.committed)
            && (self.committed.is_empty()
                || !self.logits.is_empty()
                || ids.len() > self.committed.len())
    }
    fn reset(&mut self) -> Result<()> {
        ensure!(
            !self.bank.stopped.get(),
            "uploaded model stopped after grouped dispatch failure"
        );
        self.resets += 1;
        self.committed.clear();
        self.logits.clear();
        self.pending_seals.clear();
        self.status = Status::Ready;
        Ok(())
    }
    fn append(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill_chunk(ids, true)
    }
    fn next_prefill_chunk_len(&self, remaining: usize, max_chunk: usize) -> usize {
        let mut take = remaining.min(max_chunk).min(MAX_CHUNK);
        if let Some(&next_seal) = self.pending_seals.first() {
            take = take.min(next_seal.saturating_sub(self.committed.len()));
        }
        take
    }
    fn prefill_chunk(&mut self, ids: &[u32], compute_logits: bool) -> Result<()> {
        ensure!(
            !self.bank.stopped.get(),
            "uploaded model stopped after grouped dispatch failure"
        );
        ensure!(
            self.status == Status::Ready,
            "session poisoned; successful reset required"
        );
        let end = self.committed.len() + ids.len();
        if let Some(&next_seal) = self.pending_seals.first() {
            ensure!(end <= next_seal, "chunk crosses pending seal boundary");
        }
        let hits_seal = self.pending_seals.first().copied() == Some(end);
        let effective_logits = compute_logits || hits_seal;
        self.prefills.push(ids.to_vec());
        self.chunk_calls.push((ids.to_vec(), effective_logits));
        if effective_logits {
            self.logits = self
                .predictions
                .pop_front()
                .expect("scripted prediction row");
        } else {
            self.logits.clear();
        }
        self.committed.extend_from_slice(ids);
        if hits_seal {
            let sealed = self.pending_seals.remove(0);
            self.published_seals.push(sealed);
        }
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

impl GroupedRuntime for GroupedScript {
    fn shares_device_model(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.bank, &other.bank)
    }
    fn decode_grouped_batch(runtimes: &mut [&mut Self], tokens: &[u32]) -> Result<()> {
        ensure!(
            !runtimes.is_empty() && runtimes.len() <= MAX_GROUPED_BATCH,
            "invalid batch size"
        );
        ensure!(runtimes.len() == tokens.len(), "token count mismatch");
        let bank = runtimes[0].bank.clone();
        ensure!(
            runtimes.iter().all(|r| Rc::ptr_eq(&r.bank, &bank)),
            "mismatched shared model"
        );
        ensure!(
            !bank.stopped.get(),
            "uploaded model stopped after grouped dispatch failure"
        );
        for (r, &tok) in runtimes.iter().zip(tokens) {
            ensure!(r.status == Status::Ready, "session not ready");
            ensure!((tok as usize) < r.vocab, "token outside vocab");
            ensure!(r.committed.len() < r.capacity, "capacity exhausted");
        }
        let call_num = bank.dispatches.get() + 1;
        if bank.predispatch_fail_on.get() == Some(call_num) {
            // Pre-dispatch refusal: no session mutation, no terminal health latch.
            anyhow::bail!("simulated pre-dispatch grouped budget refusal");
        }
        bank.dispatches.set(call_num);
        bank.batch_sizes.borrow_mut().push(runtimes.len());
        if bank.fail_on_dispatch.get() == Some(call_num) {
            // Post-dispatch shared device failure: terminal health latch + poison all.
            bank.stopped.set(true);
            for r in runtimes.iter_mut() {
                r.status = Status::Poisoned;
            }
            anyhow::bail!("simulated post-dispatch shared device failure");
        }
        for (r, &tok) in runtimes.iter_mut().zip(tokens) {
            r.grouped_tokens.push(tok);
            r.committed.push(tok);
            r.logits = r
                .predictions
                .pop_front()
                .expect("scripted grouped prediction row");
        }
        Ok(())
    }
}

impl GroupedPrefillRuntime for GroupedScript {
    fn prefill_grouped_batch(
        runtimes: &mut [&mut Self],
        chunks: &[&[u32]],
        logits: &[bool],
    ) -> Result<()> {
        let bank = runtimes[0].bank.clone();
        if bank.predispatch_fail_on.get().is_some() {
            anyhow::bail!("aggregate allowance refused");
        }
        bank.dispatches.set(bank.dispatches.get() + 1);
        bank.batch_sizes.borrow_mut().push(runtimes.len());
        if bank.fail_on_dispatch.get().is_some() {
            bank.stopped.set(true);
            anyhow::bail!("device dispatch failed");
        }
        for ((runtime, chunk), logits) in runtimes.iter_mut().zip(chunks).zip(logits) {
            runtime.prefill_chunk(chunk, *logits)?;
        }
        Ok(())
    }
}

#[test]
fn grouped_host_prefill_pair_progress_cancel_and_failure_isolation() {
    for case in 0..6 {
        let bank = Rc::new(SharedBank::default());
        let mut runtimes = [
            GroupedScript::new(bank.clone(), &[5, 6, 7]),
            GroupedScript::new(bank.clone(), &[8, 9, 10]),
        ];
        let mut progress: Vec<_> = runtimes
            .iter_mut()
            .map(|r| {
                init_grouped_turn_chunked_progress(
                    r,
                    &[1, 2, 3, 4, 5],
                    2,
                    false,
                    3,
                    &mut || false,
                    ScriptDecoder::default(),
                )
            })
            .collect();
        if case == 1 {
            runtimes[0].committed.push(9);
        }
        if case == 2 {
            bank.predispatch_fail_on.set(Some(1));
        }
        if case == 3 {
            bank.fail_on_dispatch.set(Some(1));
        }
        if case == 5 {
            runtimes[0].pending_seals = vec![2, 4];
            runtimes[1].pending_seals = vec![3];
        }
        let mut slots: Vec<_> = runtimes
            .iter_mut()
            .zip(progress.iter_mut())
            .map(|(r, p)| (r, Some(p)))
            .collect();
        let out = step_grouped_prefill_inner(&mut slots, &mut |i| case == 4 && i == 0).unwrap();
        drop(slots);
        match case {
            0 | 5 => {
                assert_eq!(out.dispatched, 2);
                assert_eq!(runtimes[0].committed.len(), if case == 5 { 2 } else { 3 });
                assert_eq!(runtimes[1].committed.len(), 3);
                while progress.iter().any(|p| p.is_prefilling()) {
                    let mut slots: Vec<_> = runtimes
                        .iter_mut()
                        .zip(progress.iter_mut())
                        .map(|(r, p)| (r, Some(p)))
                        .collect();
                    step_grouped_prefill_inner(&mut slots, &mut |_| false).unwrap();
                }
                assert!(runtimes.iter().all(|r| r.committed == [1, 2, 3, 4, 5]));
                if case == 5 {
                    assert_eq!(runtimes[0].published_seals, [2, 4]);
                    assert_eq!(runtimes[1].published_seals, [3]);
                }
            }
            1 | 4 => {
                assert_eq!(out.dispatched, 1);
                assert_eq!(out.outcomes[0], PrefillChunkOutcome::Finished);
                assert_eq!(runtimes[1].committed, [1, 2, 3]);
                assert!(!bank.stopped.get());
                assert_eq!(runtimes[0].committed.len(), usize::from(case == 1));
            }
            2 | 3 => {
                assert_eq!(out.dispatched, 0);
                assert!(runtimes.iter().all(|r| r.committed.is_empty()));
                assert!(progress.iter().all(|p| p.is_finished()));
                assert_eq!(bank.stopped.get(), case == 3);
            }
            _ => unreachable!(),
        }
    }
}

#[derive(Default)]
struct ScriptDecoder {
    ids: Vec<u32>,
    fail_push: Option<usize>,
    fail_finish: bool,
    protocol_push: Option<usize>,
    protocol_finish: bool,
    proposals: Vec<Invocation>,
    cancel_on_push: Option<(usize, Rc<Cell<bool>>)>,
}

impl ScriptDecoder {
    fn with_proposal(mut self) -> Self {
        self.proposals.push(
            Invocation::new(
                "exec",
                serde_json::from_value(serde_json::json!({"command": "echo ok"})).unwrap(),
                &Tools::exec_only(),
            )
            .unwrap(),
        );
        self
    }

    fn text(&self) -> String {
        self.ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl Decoder for ScriptDecoder {
    fn push(&mut self, id: u32) -> Result<PartialOutput> {
        self.ids.push(id);
        let n = self.ids.len();
        if let Some((at, ref flag)) = self.cancel_on_push {
            if at == n {
                flag.set(true);
            }
        }
        ensure!(self.fail_push != Some(n), "scripted decode failure");
        Ok(PartialOutput {
            raw_text: self.text(),
            reasoning: String::new(),
            answer: self.text(),
            protocol_error: (self.protocol_push == Some(n))
                .then(|| "scripted protocol error".into()),
        })
    }

    fn finish(self, stop: StopReason) -> Result<Completion> {
        ensure!(!self.fail_finish, "scripted finish failure");
        Ok(Completion {
            partial: PartialOutput {
                raw_text: self.text(),
                reasoning: String::new(),
                answer: self.text(),
                protocol_error: self
                    .protocol_finish
                    .then(|| "scripted finish protocol error".into()),
            },
            stop,
            proposals: self.proposals,
        })
    }
}

fn greedy_sampler() -> Sampler {
    Sampler::new(SamplingConfig::greedy(), 0).unwrap()
}

fn drive_pair(
    a: &mut GroupedTurnState<'_, GroupedScript, ScriptDecoder>,
    b: &mut GroupedTurnState<'_, GroupedScript, ScriptDecoder>,
    mut cancelled: impl FnMut(usize) -> bool,
) -> Result<Vec<GroupedStepOutcome>> {
    let mut steps = Vec::new();
    while !a.is_finished() || !b.is_finished() {
        let mut s0 = a.as_slot();
        let mut s1 = b.as_slot();
        steps.push(step_grouped_inner(&mut [&mut s0, &mut s1], &mut cancelled)?);
    }
    Ok(steps)
}

#[test]
fn grouped_host_n1_matches_single_owner_decode_loop_semantics() {
    // 1. EOS (2 and 11) at the last budget slot is Eos, not Budget, with no EOS feedback.
    for eos in [2u32, 11] {
        let bank = Rc::new(SharedBank::default());
        let mut s_serial = GroupedScript::new(bank.clone(), &[5, eos]);
        let mut s_group = GroupedScript::new(bank.clone(), &[5, eos]);
        let mut smp_s = greedy_sampler();
        let mut smp_g = greedy_sampler();

        let out_serial = run_turn(
            &mut s_serial,
            &mut smp_s,
            &[1, 3],
            2,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        let mut turn = begin_grouped_turn_inner(
            &mut s_group,
            &mut smp_g,
            &[1, 3],
            2,
            true,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        while !turn.is_finished() {
            let mut slot = turn.as_slot();
            step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        }
        let out_group = turn.into_output().unwrap();

        assert_eq!(out_group.emitted_ids, out_serial.emitted_ids);
        assert_eq!(out_group.emitted_ids, vec![5, eos]);
        assert_eq!(out_group.completion.stop, StopReason::Eos { id: eos });
        assert_eq!(out_group.completion.stop, out_serial.completion.stop);
        assert_eq!(out_group.completion.proposals.len(), 1);
        assert_eq!(out_group.limit, None);
        assert_eq!(s_group.committed, vec![1, 3, 5]);
        assert_eq!(s_group.grouped_tokens, vec![5]);
        assert_eq!(s_group.committed, s_serial.committed);
    }

    // 2. Proposals cleared when tools_enabled == false even on Eos.
    {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank, &[11]);
        let mut smp = greedy_sampler();
        let mut turn = begin_grouped_turn_inner(
            &mut s,
            &mut smp,
            &[1],
            2,
            false,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        let mut slot = turn.as_slot();
        let step = step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        assert_eq!(step.dispatched, 0);
        let out = turn.into_output().unwrap();
        assert_eq!(out.completion.stop, StopReason::Eos { id: 11 });
        assert!(out.completion.proposals.is_empty());
    }

    // 3. TokenBudget clears proposals and does not feed back final emitted token.
    {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank, &[5, 6]);
        let mut smp = greedy_sampler();
        let mut turn = begin_grouped_turn_inner(
            &mut s,
            &mut smp,
            &[1, 3],
            2,
            true,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        while !turn.is_finished() {
            let mut slot = turn.as_slot();
            step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        }
        let out = turn.into_output().unwrap();
        assert_eq!(out.emitted_ids, vec![5, 6]);
        assert_eq!(out.completion.stop, StopReason::Budget);
        assert_eq!(out.limit, Some(LimitCause::TokenBudget));
        assert!(out.completion.proposals.is_empty());
        assert_eq!(s.committed, vec![1, 3, 5]);
    }

    // 4. Context limit stops with Budget(Context) without overflowing capacity.
    {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank, &[5, 6, 7]);
        s.capacity = 3;
        let mut smp = greedy_sampler();
        let mut turn = begin_grouped_turn_inner(
            &mut s,
            &mut smp,
            &[1],
            10,
            true,
            &mut || false,
            ScriptDecoder::default(),
        );
        while !turn.is_finished() {
            let mut slot = turn.as_slot();
            step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        }
        let out = turn.into_output().unwrap();
        assert_eq!(out.emitted_ids, vec![5, 6, 7]);
        assert_eq!(out.completion.stop, StopReason::Budget);
        assert_eq!(out.limit, Some(LimitCause::Context));
        assert_eq!(s.committed, vec![1, 5, 6]);
    }

    // 5. Protocol error on finish converts Eos into Error and clears proposals.
    {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank, &[11]);
        let mut smp = greedy_sampler();
        let mut dec = ScriptDecoder::default().with_proposal();
        dec.protocol_finish = true;
        let mut turn =
            begin_grouped_turn_inner(&mut s, &mut smp, &[1], 2, true, &mut || false, dec);
        let mut slot = turn.as_slot();
        step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        let out = turn.into_output().unwrap();
        assert!(matches!(out.completion.stop, StopReason::Error(ref e) if e.contains("protocol")));
        assert!(out.completion.proposals.is_empty());
        assert!(out.decoded_complete);
    }

    // 6. Decoder push error sets decoded_complete = false and retains emitted ID.
    {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank, &[5, 6]);
        let mut smp = greedy_sampler();
        let mut dec = ScriptDecoder::default();
        dec.fail_push = Some(2);
        let mut turn =
            begin_grouped_turn_inner(&mut s, &mut smp, &[1], 3, true, &mut || false, dec);
        while !turn.is_finished() {
            let mut slot = turn.as_slot();
            step_grouped_inner(&mut [&mut slot], &mut |_| false).unwrap();
        }
        let out = turn.into_output().unwrap();
        assert_eq!(out.emitted_ids, vec![5, 6]);
        assert!(!out.decoded_complete);
        assert!(matches!(out.completion.stop, StopReason::Error(ref e) if e.contains("decode")));
        assert_eq!(out.completion.partial.raw_text, "5");
    }
}

#[test]
fn grouped_host_n2_admission_and_predispatch_rejections_preserve_peer_and_health() {
    // 1. Mismatched DeviceModels rejected pre-dispatch without mutating either turn.
    {
        let bank_a = Rc::new(SharedBank::default());
        let bank_b = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank_a.clone(), &[5, 11]);
        let mut sb = GroupedScript::new(bank_b.clone(), &[6, 11]);
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();
        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1],
            3,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[2],
            3,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let err = {
            let mut s0 = ta.as_slot();
            let mut s1 = tb.as_slot();
            step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false)
                .unwrap_err()
                .to_string()
        };
        assert!(err.contains("DeviceModel"));
        assert!(!ta.is_finished() && !tb.is_finished());
        assert!(ta.emitted_ids().is_empty() && tb.emitted_ids().is_empty());
        assert!(!bank_a.stopped.get() && !bank_b.stopped.get());
    }

    // 2. Oversized batch (> MAX_GROUPED_BATCH) rejected pre-dispatch without mutation.
    {
        let bank = Rc::new(SharedBank::default());
        let mut scripts: Vec<_> = (0..=MAX_GROUPED_BATCH)
            .map(|_| GroupedScript::new(bank.clone(), &[5, 11]))
            .collect();
        let mut samplers: Vec<_> = (0..=MAX_GROUPED_BATCH).map(|_| greedy_sampler()).collect();
        let mut turns: Vec<_> = scripts
            .iter_mut()
            .zip(samplers.iter_mut())
            .map(|(s, smp)| {
                begin_grouped_turn_inner(
                    s,
                    smp,
                    &[1],
                    2,
                    false,
                    &mut || false,
                    ScriptDecoder::default(),
                )
            })
            .collect();
        let err = {
            let mut slots: Vec<_> = turns.iter_mut().map(GroupedTurnState::as_slot).collect();
            let mut slot_refs: Vec<_> = slots.iter_mut().collect();
            step_grouped_inner(&mut slot_refs, &mut |_| false)
                .unwrap_err()
                .to_string()
        };
        assert!(err.contains("at most"));
        assert!(
            turns
                .iter()
                .all(|t| !t.is_finished() && t.emitted_ids().is_empty())
        );
        assert!(!bank.stopped.get());
    }

    // 3. Pre-dispatch bad input on Owner B (empty prompt, out-of-vocab, exceeds capacity):
    //    Owner B rejected without mutating B or latching bank; peer A finishes with exact parity.
    for bad_prompt in [vec![], vec![1, 99], vec![1; 65]] {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[5, 6, 11]);
        let mut sb = GroupedScript::new(bank.clone(), &[7, 11]);
        sb.committed = vec![3, 4];
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();

        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1, 2],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &bad_prompt,
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert!(tb.is_finished(), "bad prompt must reject pre-dispatch");
        drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();

        assert_eq!(out_a.emitted_ids, vec![5, 6, 11]);
        assert_eq!(out_a.completion.stop, StopReason::Eos { id: 11 });
        assert_eq!(out_a.session_status, Status::Ready);
        assert!(matches!(out_b.completion.stop, StopReason::Error(_)));
        assert!(out_b.emitted_ids.is_empty());
        assert_eq!(out_b.session_status, Status::Ready);
        assert_eq!(out_b.committed_tokens, 2);
        assert_eq!(sb.committed, vec![3, 4]);
        assert_eq!(sb.resets, 0);
        assert!(sb.prefills.is_empty() && sb.grouped_tokens.is_empty());
        assert!(!bank.stopped.get());
    }

    // 4. Pre-dispatch already-poisoned Owner B rejected before mutation/dispatch;
    //    bank stays healthy and peer A completes cleanly.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[5, 6, 11]);
        let mut sb = GroupedScript::new(bank.clone(), &[7, 11]);
        sb.committed = vec![9];
        sb.status = Status::Poisoned;
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();

        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1, 2],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[3, 4],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert!(tb.is_finished());
        drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();

        assert_eq!(out_a.emitted_ids, vec![5, 6, 11]);
        assert_eq!(out_a.completion.stop, StopReason::Eos { id: 11 });
        assert_eq!(out_a.session_status, Status::Ready);
        assert!(
            matches!(out_b.completion.stop, StopReason::Error(ref e) if e.contains("poisoned"))
        );
        assert_eq!(out_b.session_status, Status::Poisoned);
        assert_eq!(out_b.committed_tokens, 1);
        assert_eq!(sb.committed, vec![9]);
        assert_eq!(sb.resets, 0);
        assert!(sb.prefills.is_empty() && sb.grouped_tokens.is_empty());
        assert!(!bank.stopped.get());
    }

    // 5. Mid-turn non-finite logits on Owner B rejected BEFORE decode_grouped;
    //    peer A still dispatches and completes cleanly, bank stays healthy.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[5, 6, 11]);
        let mut sb = GroupedScript::new(bank.clone(), &[7, 8, 11]);
        let mut nan_row = one_hot(16, 8);
        nan_row[0] = f32::NAN;
        sb.predictions[1] = nan_row;
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();

        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[2],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let steps = drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        assert_eq!(steps[0].dispatched, 2);
        assert_eq!(
            steps[1].dispatched, 1,
            "only healthy A dispatched on step 1"
        );
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();
        assert_eq!(out_a.emitted_ids, vec![5, 6, 11]);
        assert_eq!(out_a.completion.stop, StopReason::Eos { id: 11 });
        assert!(
            matches!(out_b.completion.stop, StopReason::Error(ref e) if e.contains("next-logit"))
        );
        assert_eq!(out_b.emitted_ids, vec![7]);
        assert_eq!(out_b.session_status, Status::Ready);
        assert!(!bank.stopped.get());
    }
}

#[test]
fn grouped_host_n2_early_eos_budget_and_cancel_do_not_block_peer() {
    // 1. Peer B finishes early via EOS on step 1 while A continues to step 3.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[4, 5, 6, 11]);
        let mut sb = GroupedScript::new(bank.clone(), &[7, 11]);
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();
        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1],
            6,
            true,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[2],
            6,
            true,
            &mut || false,
            ScriptDecoder::default().with_proposal(),
        );
        let steps = drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        assert_eq!(steps[0].dispatched, 2);
        assert_eq!(steps[1].dispatched, 1, "B emitted EOS; A still dispatches");
        assert_eq!(steps[2].dispatched, 1);
        assert_eq!(steps[3].dispatched, 0);
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();
        assert_eq!(out_a.emitted_ids, vec![4, 5, 6, 11]);
        assert_eq!(out_b.emitted_ids, vec![7, 11]);
        assert_eq!(out_b.completion.stop, StopReason::Eos { id: 11 });
        assert_eq!(out_b.completion.proposals.len(), 1);
        assert_eq!(sb.grouped_tokens, vec![7], "no EOS feedback");
    }

    // 2. Peer B finishes early via TokenBudget while A continues.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[4, 5, 6, 7]);
        let mut sb = GroupedScript::new(bank.clone(), &[8, 9, 10]);
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();
        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1],
            4,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[2],
            2,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let steps = drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        assert_eq!(steps[0].dispatched, 2);
        assert_eq!(steps[1].dispatched, 1);
        assert_eq!(steps[2].dispatched, 1);
        assert_eq!(steps[3].dispatched, 0);
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();
        assert_eq!(out_a.emitted_ids, vec![4, 5, 6, 7]);
        assert_eq!(out_b.emitted_ids, vec![8, 9]);
        assert_eq!(out_b.completion.stop, StopReason::Budget);
        assert_eq!(out_b.limit, Some(LimitCause::TokenBudget));
        assert_eq!(sb.grouped_tokens, vec![8]);
    }

    // 3. Peer B cancels after sampling token 1 (via post-push cancel check):
    //    B retains emitted token 1 without decode feedback, A continues immediately.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[4, 5, 6]);
        let mut sb = GroupedScript::new(bank.clone(), &[8, 9, 10]);
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();
        let cancel_b = Rc::new(Cell::new(false));
        let mut dec_b = ScriptDecoder::default();
        dec_b.cancel_on_push = Some((2, cancel_b.clone()));

        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1],
            3,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        let mut tb =
            begin_grouped_turn_inner(&mut sb, &mut smpb, &[2], 3, false, &mut || false, dec_b);
        let steps = drive_pair(&mut ta, &mut tb, |idx| idx == 1 && cancel_b.get()).unwrap();
        assert_eq!(steps[0].dispatched, 2);
        assert_eq!(steps[1].dispatched, 1);
        assert_eq!(steps[2].dispatched, 0);
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();
        assert_eq!(out_a.emitted_ids, vec![4, 5, 6]);
        assert_eq!(out_b.emitted_ids, vec![8, 9]);
        assert_eq!(out_b.completion.stop, StopReason::Cancelled);
        assert_eq!(sb.grouped_tokens, vec![8], "cancelled token not fed back");
    }
}

#[test]
fn grouped_host_n2_late_arrival_stalled_peer_and_staggered_lifetimes() {
    let bank = Rc::new(SharedBank::default());
    let mut sa = GroupedScript::new(bank.clone(), &[3, 4, 5, 6, 7, 8, 11]);
    let mut sb = GroupedScript::new(bank.clone(), &[9, 10, 11, 12, 11]);
    let mut smpa = greedy_sampler();
    let mut smpb = greedy_sampler();

    // Owner A starts alone and advances 2 steps before Owner B arrives.
    let mut ta = begin_grouped_turn_inner(
        &mut sa,
        &mut smpa,
        &[1],
        10,
        false,
        &mut || false,
        ScriptDecoder::default(),
    );
    for _ in 0..2 {
        let mut s0 = ta.as_slot();
        let step = step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
        assert_eq!(step.dispatched, 1);
    }
    assert_eq!(ta.emitted_ids(), &[3, 4]);

    // Owner B arrives mid-turn (distinct shorter lifetime) and joins at N=2.
    {
        let mut tb1 = begin_grouped_turn_inner(
            &mut sb,
            &mut smpb,
            &[2],
            5,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        {
            let mut s0 = ta.as_slot();
            let mut s1 = tb1.as_slot();
            let step = step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false).unwrap();
            assert_eq!(step.dispatched, 2);
        }
        assert_eq!(ta.emitted_ids(), &[3, 4, 5]);
        assert_eq!(tb1.emitted_ids(), &[9]);

        // Owner B stalls between steps: Owner A advances immediately alone (N=1).
        {
            let mut s0 = ta.as_slot();
            let step = step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
            assert_eq!(step.dispatched, 1);
        }
        assert_eq!(ta.emitted_ids(), &[3, 4, 5, 6]);
        assert_eq!(tb1.emitted_ids(), &[9], "stalled B untouched");

        // Owner B resumes, rejoins N=2, and finishes Turn 1 on EOS.
        {
            let mut s0 = ta.as_slot();
            let mut s1 = tb1.as_slot();
            let step = step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false).unwrap();
            assert_eq!(step.dispatched, 2);
        }
        {
            let mut s0 = ta.as_slot();
            let mut s1 = tb1.as_slot();
            let step = step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false).unwrap();
            assert_eq!(step.dispatched, 1, "B hit EOS; A still dispatches");
        }
        let out_b1 = tb1.into_output().unwrap();
        assert_eq!(out_b1.emitted_ids, vec![9, 10, 11]);
        assert_eq!(out_b1.completion.stop, StopReason::Eos { id: 11 });
    }

    // Owner B starts a SECOND turn while Owner A is STILL in its first turn!
    let mut tb2 = begin_grouped_turn_inner(
        &mut sb,
        &mut smpb,
        &[2, 9, 10, 13],
        5,
        false,
        &mut || false,
        ScriptDecoder::default(),
    );
    while !ta.is_finished() || !tb2.is_finished() {
        let mut s0 = ta.as_slot();
        let mut s1 = tb2.as_slot();
        step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false).unwrap();
    }
    let out_a = ta.into_output().unwrap();
    let out_b2 = tb2.into_output().unwrap();
    assert_eq!(out_a.emitted_ids, vec![3, 4, 5, 6, 7, 8, 11]);
    assert_eq!(out_a.completion.stop, StopReason::Eos { id: 11 });
    assert_eq!(out_b2.emitted_ids, vec![12, 11]);
    assert_eq!(out_b2.completion.stop, StopReason::Eos { id: 11 });
    assert_eq!(*bank.batch_sizes.borrow(), vec![1, 1, 2, 1, 2, 1, 1]);
}

#[test]
fn grouped_host_n2_postdispatch_fatal_stop_poisons_all_and_blocks_subsequent_turns() {
    let bank = Rc::new(SharedBank::default());
    bank.fail_on_dispatch.set(Some(2));
    let mut sa = GroupedScript::new(bank.clone(), &[3, 4, 5, 11]);
    let mut sb = GroupedScript::new(bank.clone(), &[6, 7, 8, 11]);
    let mut sc = GroupedScript::new(bank.clone(), &[9, 11]);
    let mut smpa = greedy_sampler();
    let mut smpb = greedy_sampler();
    let mut smpc = greedy_sampler();

    let mut ta = begin_grouped_turn_inner(
        &mut sa,
        &mut smpa,
        &[1],
        5,
        true,
        &mut || false,
        ScriptDecoder::default().with_proposal(),
    );
    let mut tb = begin_grouped_turn_inner(
        &mut sb,
        &mut smpb,
        &[2],
        5,
        true,
        &mut || false,
        ScriptDecoder::default().with_proposal(),
    );
    let steps = drive_pair(&mut ta, &mut tb, |_| false).unwrap();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].dispatched, 2);
    assert_eq!(steps[1].dispatched, 2);
    assert_eq!(steps[1].newly_finished, 2);
    assert_eq!(steps[1].still_active, 0);

    let out_a = ta.into_output().unwrap();
    let out_b = tb.into_output().unwrap();
    assert_eq!(out_a.emitted_ids, vec![3, 4]);
    assert_eq!(out_b.emitted_ids, vec![6, 7]);
    assert!(
        matches!(out_a.completion.stop, StopReason::Error(ref e) if e.contains("shared device failure"))
    );
    assert!(
        matches!(out_b.completion.stop, StopReason::Error(ref e) if e.contains("shared device failure"))
    );
    assert!(out_a.completion.proposals.is_empty());
    assert!(out_b.completion.proposals.is_empty());
    assert_eq!(out_a.session_status, Status::Poisoned);
    assert_eq!(out_b.session_status, Status::Poisoned);
    assert_eq!(sa.status(), Status::Poisoned);
    assert_eq!(sb.status(), Status::Poisoned);
    assert_eq!(sc.status(), Status::Poisoned);

    // Subsequent turns on A, B, or idle bystander C fail loudly.
    for (script, smp) in [
        (&mut sa, &mut smpa),
        (&mut sb, &mut smpb),
        (&mut sc, &mut smpc),
    ] {
        let turn = begin_grouped_turn_inner(
            script,
            smp,
            &[1],
            2,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert!(turn.is_finished());
        let out = turn.into_output().unwrap();
        assert!(matches!(out.completion.stop, StopReason::Error(ref e) if e.contains("poisoned")));
        assert_eq!(out.session_status, Status::Poisoned);
    }
}

#[test]
fn grouped_host_chunked_prefill_interleaves_with_peer_and_skips_nonfinal_logits() {
    // 1. Invalid chunk sizes (0 and MAX_CHUNK + 1) reject pre-dispatch without mutating.
    for bad_chunk in [0usize, MAX_CHUNK + 1] {
        let bank = Rc::new(SharedBank::default());
        let mut s = GroupedScript::new(bank.clone(), &[5, 11]);
        s.committed = vec![3];
        s.logits = one_hot(16, 4);
        let mut smp = greedy_sampler();
        let turn = begin_grouped_turn_chunked_inner(
            &mut s,
            &mut smp,
            &[1, 2, 3],
            4,
            false,
            bad_chunk,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert!(turn.is_finished());
        let out = turn.into_output().unwrap();
        assert!(
            matches!(out.completion.stop, StopReason::Error(ref e) if e.contains("chunk_size"))
        );
        assert_eq!(out.session_status, Status::Ready);
        assert_eq!(s.committed, vec![3]);
        assert_eq!(s.resets, 0);
        assert!(!bank.stopped.get());
    }

    // 2. Uneven 10-token prompt on peer B with chunk_size = 3 interleaved with active peer A.
    {
        let bank = Rc::new(SharedBank::default());
        let mut sa = GroupedScript::new(bank.clone(), &[3, 4, 5, 6, 7, 8, 9, 11]);
        let mut sb = GroupedScript::new(bank.clone(), &[10, 12, 11]);
        let mut smpa = greedy_sampler();
        let mut smpb = greedy_sampler();

        let mut ta = begin_grouped_turn_inner(
            &mut sa,
            &mut smpa,
            &[1, 2],
            10,
            false,
            &mut || false,
            ScriptDecoder::default(),
        );
        // A steps once alone before B arrives.
        {
            let mut s0 = ta.as_slot();
            assert_eq!(
                step_grouped_inner(&mut [&mut s0], &mut |_| false)
                    .unwrap()
                    .dispatched,
                1
            );
        }

        let prompt_b: Vec<u32> = (1..=10).collect();
        let mut tb = begin_grouped_turn_chunked_inner(
            &mut sb,
            &mut smpb,
            &prompt_b,
            5,
            false,
            3,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert!(tb.is_prefilling());
        assert_eq!(tb.prefill_remaining(), 10);

        // Passing a still-prefilling turn into step_grouped refuses pre-dispatch with zero mutation.
        {
            let mut s0 = ta.as_slot();
            let mut s1 = tb.as_slot();
            let err = step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("chunked prefill"));
        }
        assert_eq!(ta.emitted_ids(), &[3]);
        assert_eq!(tb.prefill_remaining(), 10);

        // Interleave 1 chunk of B with 1 N=1 decode step of A until B is ready.
        let mut outcomes = Vec::new();
        while tb.is_prefilling() {
            let outcome = tb.step_prefill_chunk(&mut || false);
            outcomes.push(outcome);
            if tb.is_prefilling() {
                // Non-final chunk skips logits and leaves Session Ready!
                assert_eq!(tb.runtime.status(), Status::Ready);
                assert!(tb.runtime.last_logits().is_none());
                let mut s0 = ta.as_slot();
                let step = step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
                assert_eq!(step.dispatched, 1);
            }
        }
        assert_eq!(
            outcomes,
            vec![
                PrefillChunkOutcome::Progressed {
                    committed_tokens: 3,
                    remaining_tokens: 7
                },
                PrefillChunkOutcome::Progressed {
                    committed_tokens: 3,
                    remaining_tokens: 4
                },
                PrefillChunkOutcome::Progressed {
                    committed_tokens: 3,
                    remaining_tokens: 1
                },
                PrefillChunkOutcome::ReadyForDecode {
                    committed_tokens: 1
                },
            ]
        );
        assert!(tb.runtime.last_logits().is_some());

        // Now B joins A at N=2 until both finish!
        let joined_steps = drive_pair(&mut ta, &mut tb, |_| false).unwrap();
        assert_eq!(joined_steps[0].dispatched, 2);
        assert_eq!(joined_steps[1].dispatched, 2);
        let out_a = ta.into_output().unwrap();
        let out_b = tb.into_output().unwrap();
        assert_eq!(out_a.emitted_ids, vec![3, 4, 5, 6, 7, 8, 9, 11]);
        assert_eq!(out_b.emitted_ids, vec![10, 12, 11]);
        assert_eq!(
            sb.chunk_calls,
            vec![
                (vec![1, 2, 3], false),
                (vec![4, 5, 6], false),
                (vec![7, 8, 9], false),
                (vec![10], true),
            ]
        );
        assert_eq!(*bank.batch_sizes.borrow(), vec![1, 1, 1, 1, 2, 2, 1]);
    }

    // 3. Pending seals clamp chunks and force logits at each seal boundary.
    {
        let bank = Rc::new(SharedBank::default());
        // Predictions: seal@4, seal@7, final@10, then decode 11 (EOS).
        let mut sb = GroupedScript::new(bank, &[1, 2, 11]);
        sb.pending_seals = vec![4, 7];
        let mut smpb = greedy_sampler();
        let prompt: Vec<u32> = (1..=10).collect();
        let mut tb = begin_grouped_turn_chunked_inner(
            &mut sb,
            &mut smpb,
            &prompt,
            4,
            false,
            3,
            &mut || false,
            ScriptDecoder::default(),
        );
        while tb.is_prefilling() {
            tb.step_prefill_chunk(&mut || false);
        }
        {
            let mut s1 = tb.as_slot();
            step_grouped_inner(&mut [&mut s1], &mut |_| false).unwrap();
        }
        let out = tb.into_output().unwrap();
        assert_eq!(out.emitted_ids, vec![11]);
        assert_eq!(sb.published_seals, vec![4, 7]);
        assert_eq!(
            sb.chunk_calls,
            vec![
                (vec![1, 2, 3], false),
                (vec![4], true),
                (vec![5, 6, 7], true),
                (vec![8, 9, 10], true),
            ]
        );
    }
}

#[test]
fn grouped_host_chunked_prefill_cancel_at_yield_preserves_prefix_and_reuses() {
    let bank = Rc::new(SharedBank::default());
    let mut sa = GroupedScript::new(bank.clone(), &[3, 4, 5, 11]);
    let mut sb = GroupedScript::new(bank.clone(), &[9, 11, 10, 11, 12, 11]);
    let mut smpa = greedy_sampler();
    let mut smpb = greedy_sampler();

    let mut ta = begin_grouped_turn_inner(
        &mut sa,
        &mut smpa,
        &[1],
        6,
        false,
        &mut || false,
        ScriptDecoder::default(),
    );
    let prompt_b = vec![2, 3, 4, 5, 6, 7, 8];
    let out_b_cancel = {
        let mut tb = begin_grouped_turn_chunked_inner(
            &mut sb,
            &mut smpb,
            &prompt_b,
            4,
            false,
            3,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert_eq!(
            tb.step_prefill_chunk(&mut || false),
            PrefillChunkOutcome::Progressed {
                committed_tokens: 3,
                remaining_tokens: 4
            }
        );
        // Peer A advances while B yields.
        {
            let mut s0 = ta.as_slot();
            assert_eq!(
                step_grouped_inner(&mut [&mut s0], &mut |_| false)
                    .unwrap()
                    .dispatched,
                1
            );
        }
        // Cancel B at yield boundary via cancelled() == true.
        assert_eq!(
            tb.step_prefill_chunk(&mut || true),
            PrefillChunkOutcome::Finished
        );
        assert!(tb.is_finished());
        tb.into_output().unwrap()
    };
    assert_eq!(out_b_cancel.completion.stop, StopReason::Cancelled);
    assert_eq!(out_b_cancel.session_status, Status::Ready);
    assert_eq!(out_b_cancel.committed_tokens, 3);
    assert!(out_b_cancel.emitted_ids.is_empty());
    assert_eq!(sb.committed, vec![2, 3, 4]);
    assert!(sb.last_logits().is_none());

    // Peer A finishes cleanly on healthy shared bank.
    while !ta.is_finished() {
        let mut s0 = ta.as_slot();
        step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
    }
    let out_a = ta.into_output().unwrap();
    assert_eq!(out_a.emitted_ids, vec![3, 4, 5, 11]);
    assert!(!bank.stopped.get());

    // Follow-up turn on B with the SAME prompt reuses the 3 committed tokens with zero reset!
    assert!(sb.can_reuse(&prompt_b));
    assert!(!sb.can_reuse(&prompt_b[..3]));
    let mut tb_resume = begin_grouped_turn_chunked_inner(
        &mut sb,
        &mut smpb,
        &prompt_b,
        4,
        false,
        3,
        &mut || false,
        ScriptDecoder::default(),
    );
    assert_eq!(tb_resume.prefill_remaining(), 4);
    while tb_resume.is_prefilling() {
        tb_resume.step_prefill_chunk(&mut || false);
    }
    while !tb_resume.is_finished() {
        let mut s1 = tb_resume.as_slot();
        step_grouped_inner(&mut [&mut s1], &mut |_| false).unwrap();
    }
    let out_resume = tb_resume.into_output().unwrap();
    assert_eq!(out_resume.emitted_ids, vec![9, 11]);
    assert_eq!(sb.resets, 0, "resumed same prompt without resetting");

    // Cancel via cancel_and_finish() mid-prefill on a fresh prompt, then follow up with an
    // exact-length match of the logit-less prefix: must cleanly reset and produce logits.
    let prompt_c = vec![6, 7, 8, 9, 10];
    {
        let mut tc = begin_grouped_turn_chunked_inner(
            &mut sb,
            &mut smpb,
            &prompt_c,
            4,
            false,
            2,
            &mut || false,
            ScriptDecoder::default(),
        );
        assert_eq!(
            tc.step_prefill_chunk(&mut || false),
            PrefillChunkOutcome::Progressed {
                committed_tokens: 2,
                remaining_tokens: 3
            }
        );
        let out_c = tc.cancel_and_finish();
        assert_eq!(out_c.completion.stop, StopReason::Cancelled);
        assert_eq!(out_c.session_status, Status::Ready);
        assert_eq!(out_c.committed_tokens, 2);
    }
    assert!(sb.last_logits().is_none());
    let resets_before = sb.resets;
    let out_exact = run_turn(
        &mut sb,
        &mut smpb,
        &prompt_c[..2],
        4,
        &mut || false,
        ScriptDecoder::default(),
    );
    assert_eq!(out_exact.emitted_ids, vec![10, 11]);
    assert_eq!(out_exact.completion.stop, StopReason::Eos { id: 11 });
    assert_eq!(
        sb.resets,
        resets_before + 1,
        "exact-length match on logit-less partial prefix resets cleanly"
    );
}

#[test]
fn grouped_host_inplace_turn_supports_crossing_lifetimes_and_send_bounds() {
    fn assert_send<T: Send>() {}
    assert_send::<Generator<triblespace::core::blob::MemoryBlobStoreSnapshot>>();
    assert_send::<OutputParser<'static>>();

    struct Slot {
        runtime: GroupedScript,
        sampler: Sampler,
        active: Option<TurnProgressState<ScriptDecoder>>,
    }

    let bank = Rc::new(SharedBank::default());
    let mut slots = vec![Slot {
        runtime: GroupedScript::new(bank.clone(), &[4, 5, 11, 7, 8, 11]),
        sampler: greedy_sampler(),
        active: None,
    }];

    // A starts Turn 1 (chunk_size=2 over 4 tokens -> 2 prefill chunks).
    slots[0].active = Some(init_grouped_turn_chunked_progress(
        &mut slots[0].runtime,
        &[1, 2, 3, 4],
        4,
        false,
        2,
        &mut || false,
        ScriptDecoder::default(),
    ));
    {
        let slot0 = &mut slots[0];
        assert_eq!(
            step_prefill_chunk_state(
                &mut slot0.runtime,
                slot0.active.as_mut().unwrap(),
                &mut || false,
            ),
            PrefillChunkOutcome::Progressed {
                committed_tokens: 2,
                remaining_tokens: 2
            }
        );
        assert_eq!(
            step_prefill_chunk_state(
                &mut slot0.runtime,
                slot0.active.as_mut().unwrap(),
                &mut || false,
            ),
            PrefillChunkOutcome::ReadyForDecode {
                committed_tokens: 2
            }
        );
    }

    // Step A once (emits 4), then dynamically push B into the Vec while A's turn stays live.
    {
        let slot0 = &mut slots[0];
        let mut s0 = GroupedStepSlot {
            runtime: &mut slot0.runtime,
            sampler: &mut slot0.sampler,
            progress: slot0.active.as_mut().unwrap(),
        };
        let step = step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
        assert_eq!(step.dispatched, 1);
    }

    slots.push(Slot {
        runtime: GroupedScript::new(bank.clone(), &[6, 9, 10, 12, 11]),
        sampler: greedy_sampler(),
        active: None,
    });
    slots[1].active = Some(init_grouped_turn_chunked_progress(
        &mut slots[1].runtime,
        &[1, 3, 5, 7],
        8,
        false,
        2,
        &mut || false,
        ScriptDecoder::default(),
    ));
    // Interleave B's prefill chunks with A's decode step.
    {
        let slot1 = &mut slots[1];
        assert_eq!(
            step_prefill_chunk_state(
                &mut slot1.runtime,
                slot1.active.as_mut().unwrap(),
                &mut || false,
            ),
            PrefillChunkOutcome::Progressed {
                committed_tokens: 2,
                remaining_tokens: 2
            }
        );
    }
    {
        let slot0 = &mut slots[0];
        let mut s0 = GroupedStepSlot {
            runtime: &mut slot0.runtime,
            sampler: &mut slot0.sampler,
            progress: slot0.active.as_mut().unwrap(),
        };
        let step = step_grouped_inner(&mut [&mut s0], &mut |_| false).unwrap();
        assert_eq!(step.dispatched, 1); // A emits 5
    }
    {
        let slot1 = &mut slots[1];
        assert_eq!(
            step_prefill_chunk_state(
                &mut slot1.runtime,
                slot1.active.as_mut().unwrap(),
                &mut || false,
            ),
            PrefillChunkOutcome::ReadyForDecode {
                committed_tokens: 2
            }
        );
    }

    // Both A and B step together: A hits EOS(11), B emits 6 and stays active.
    {
        let (left, right) = slots.split_at_mut(1);
        let slot0 = &mut left[0];
        let slot1 = &mut right[0];
        let mut s0 = GroupedStepSlot {
            runtime: &mut slot0.runtime,
            sampler: &mut slot0.sampler,
            progress: slot0.active.as_mut().unwrap(),
        };
        let mut s1 = GroupedStepSlot {
            runtime: &mut slot1.runtime,
            sampler: &mut slot1.sampler,
            progress: slot1.active.as_mut().unwrap(),
        };
        let step = step_grouped_inner(&mut [&mut s0, &mut s1], &mut |_| false).unwrap();
        assert_eq!(step.sampled, 2);
        assert_eq!(step.dispatched, 1); // only B continues
        assert_eq!(step.newly_finished, 1);
    }

    let out_a1 = slots[0].active.take().unwrap().finished.unwrap();
    assert_eq!(out_a1.emitted_ids, vec![4, 5, 11]);
    assert_eq!(out_a1.completion.stop, StopReason::Eos { id: 11 });
    assert!(!slots[1].active.as_ref().unwrap().is_finished());

    // A starts Turn 2 WHILE B is STILL in Turn 1 (crossing non-LIFO lifetime).
    slots[0].active = Some(init_grouped_turn_chunked_progress(
        &mut slots[0].runtime,
        &[1, 2, 3, 4, 4, 5, 13],
        4,
        false,
        2,
        &mut || false,
        ScriptDecoder::default(),
    ));
    {
        let slot0 = &mut slots[0];
        assert_eq!(
            step_prefill_chunk_state(
                &mut slot0.runtime,
                slot0.active.as_mut().unwrap(),
                &mut || false,
            ),
            PrefillChunkOutcome::ReadyForDecode {
                committed_tokens: 1
            }
        );
    }

    // Drive both until both finish (A2 finishes before B1 or vice versa, both grouped N=2).
    let mut n2_steps = 0usize;
    while slots
        .iter()
        .any(|s| s.active.as_ref().is_some_and(|p| !p.is_finished()))
    {
        let mut step_slots: Vec<GroupedStepSlot<'_, GroupedScript>> = slots
            .iter_mut()
            .filter_map(|s| {
                let p = s.active.as_mut()?;
                (!p.is_finished() && !p.is_prefilling()).then_some(GroupedStepSlot {
                    runtime: &mut s.runtime,
                    sampler: &mut s.sampler,
                    progress: p,
                })
            })
            .collect();
        let mut refs: Vec<&mut GroupedStepSlot<'_, GroupedScript>> =
            step_slots.iter_mut().collect();
        let step = step_grouped_inner(&mut refs, &mut |_| false).unwrap();
        if step.dispatched >= 2 {
            n2_steps += 1;
        }
    }
    assert!(n2_steps >= 2, "expected grouped N=2 steps across A2 and B1");
    let out_a2 = slots[0].active.take().unwrap().finished.unwrap();
    let out_b1 = slots[1].active.take().unwrap().finished.unwrap();
    assert_eq!(out_a2.emitted_ids, vec![7, 8, 11]);
    assert_eq!(out_b1.emitted_ids, vec![6, 9, 10, 12, 11]);
}

// ============================================================================
// GB10 CUDA GPU Fixture, Parity, Dynamic, Fault, and Warmed Timing Tests
// ============================================================================

#[cfg(feature = "nemotron-cuda")]
mod gpu_tests {
    use super::super::super::{
        ingress::{config::LayerKind, config::TextConfig, native, tokenizer_binding},
        mamba2::contract,
        moe, pile,
        session::{
            DeviceModel, Limits, Session, Source, admission, resident_ownership,
            tests::{inject_error_after_layer, inject_nan_before_layer, state_bytes},
        },
    };
    use super::*;
    use crate::{format::attrs, jsonfacts, leaf, model_collection, tokenizer};
    use anybytes::Bytes;
    use cubecl::cuda::CudaDevice;
    use ed25519_dalek::SigningKey;
    use half::bf16;
    use serde_json::{Value, json};
    use triblespace::{
        core::{
            blob::encodings::tensor::{
                TensorElement,
                elements::{BF16, E4M3, F32, NVFP4},
            },
            collection::{AdmissionPolicy, CollectionPolicy, CollectionStoreExt},
        },
        prelude::*,
    };

    const H: usize = 4096;
    const VOCAB_SIZE: usize = 1256;
    const EOS_TRIGGER_COL: usize = H - 1;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn next_f32_signed(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as u32;
            (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    fn synthetic_chat_tokenizer_bytes() -> Vec<u8> {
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

    /// Return the exact token IDs corresponding to safe ASCII alphanumeric bytes
    /// (plus space) in `synthetic_chat_tokenizer_bytes()` and the `~` EOS trigger ID.
    fn safe_text_and_trigger_ids(tok_bytes: &[u8]) -> (Vec<usize>, usize) {
        let parsed: Value = serde_json::from_slice(tok_bytes).unwrap();
        let vocab = parsed["model"]["vocab"].as_object().unwrap();
        let mut safe = Vec::new();
        let mut trigger = None;
        for (k, v) in vocab {
            let id = v.as_u64().unwrap() as usize;
            if id >= 1000 && k.len() == 1 {
                let ch = k.chars().next().unwrap();
                if ch.is_ascii_alphanumeric() {
                    safe.push(id);
                } else if ch == '~' {
                    trigger = Some(id);
                }
            }
        }
        safe.sort_unstable();
        (safe, trigger.expect("tilde trigger token in byte alphabet"))
    }

    fn bf(v: f32, n: usize) -> Vec<u8> {
        let b = bf16::from_f32(v).to_bits().to_le_bytes();
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&b);
        }
        out
    }

    fn sparse_bf(rows: usize, cols: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * cols * 2];
        let v = bf16::from_f32(0.25).to_bits().to_le_bytes();
        for r in 0..rows {
            let c = (r * 7) % (cols - 1);
            let off = (r * cols + c) * 2;
            out[off] = v[0];
            out[off + 1] = v[1];
        }
        out
    }

    fn tensor<T: TensorElement, const R: usize>(
        repo: &mut MemoryRepo,
        dims: [u64; R],
        data: Vec<u8>,
    ) -> Fragment {
        let blob = leaf::leaf_blob::<T, R>(dims, Bytes::from_source(data)).unwrap();
        let h = repo.put(blob).unwrap();
        entity! { leaf::leaf::<T, R>(): h }
    }

    fn operation<T: TensorElement, const R: usize>(
        repo: &mut MemoryRepo,
        role: &str,
        dims: [u64; R],
        data: Vec<u8>,
    ) -> Fragment {
        let w = tensor::<T, R>(repo, dims, data);
        entity! { attrs::kind: role, attrs::weight*: w }
    }

    fn dense_seeded(
        repo: &mut MemoryRepo,
        role: &str,
        n: usize,
        k: usize,
        rng: &mut SplitMix64,
    ) -> Fragment {
        const E4M3_CODES: [u8; 4] = [0x30, 0x38, 0xb0, 0xb8];
        let mut w = vec![0u8; n * k];
        let max_col = if k == H { H - 1 } else { k };
        let max_row = if n == H {
            H - 1
        } else if role == "attention.v_proj" {
            n - 1
        } else {
            n
        };
        for row in 0..max_row {
            for j in 0..16 {
                let col = (row * 17 + j * 131 + (rng.next_u64() as usize)) % max_col;
                w[row * k + col] = E4M3_CODES[(rng.next_u64() as usize) & 3];
            }
        }
        // Dedicated Attention value->output passthrough on EOS_TRIGGER_COL so a
        // prompt carrying `~` reliably propagates its signal to the generation
        // boundary even across intervening chat-template tokens.
        if role == "attention.v_proj" {
            w[(n - 1) * k + EOS_TRIGGER_COL] = 0x48; // +4.0 E4M3
        } else if role == "attention.o_proj" {
            w[EOS_TRIGGER_COL * k + (k - 1)] = 0x50; // +8.0 E4M3
        }
        let w = tensor::<E4M3, 2>(repo, [n as u64, k as u64], w);
        let mut scales =
            operation::<F32, 0>(repo, native::INPUT_SCALE, [], 1.0f32.to_le_bytes().to_vec());
        scales += operation::<F32, 0>(
            repo,
            native::FP8_WEIGHT_SCALE,
            [],
            0.5f32.to_le_bytes().to_vec(),
        );
        entity! { attrs::kind: role, attrs::weight*: w, attrs::member*: scales }
    }

    /// Seeded `lm-head` `[VOCAB_SIZE, H]` FP8 projection whose active rows sit
    /// exclusively on safe ASCII alphanumeric byte tokens (`safe_ids`), plus a
    /// dedicated column `EOS_TRIGGER_COL` wired to `<|im_end|>` (ID 11) so
    /// ordinary prompts decode clean printable text while a prompt carrying `~`
    /// triggers genuine GPU `StopReason::Eos { id: 11 }`.
    fn lm_head_seeded(repo: &mut MemoryRepo, safe_ids: &[usize], rng: &mut SplitMix64) -> Fragment {
        const E4M3_CODES: [u8; 4] = [0x30, 0x38, 0xb0, 0xb8];
        let mut w = vec![0u8; VOCAB_SIZE * H];
        for &row in safe_ids {
            for j in 0..8 {
                let col = (row * 29 + j * 157 + (rng.next_u64() as usize)) % (H - 1);
                w[row * H + col] = E4M3_CODES[(rng.next_u64() as usize) & 3];
            }
        }
        // Wire `<|im_end|>` (11) to EOS_TRIGGER_COL with strong positive E4M3 weight (8.0 = 0x50).
        w[11 * H + EOS_TRIGGER_COL] = 0x50;
        let w = tensor::<E4M3, 2>(repo, [VOCAB_SIZE as u64, H as u64], w);
        let mut scales = operation::<F32, 0>(
            repo,
            native::INPUT_SCALE,
            [],
            (1.0f32 / 64.0).to_le_bytes().to_vec(),
        );
        scales += operation::<F32, 0>(
            repo,
            native::FP8_WEIGHT_SCALE,
            [],
            (1.0f32 / 32.0).to_le_bytes().to_vec(),
        );
        entity! { attrs::kind: "lm-head", attrs::weight*: w, attrs::member*: scales }
    }

    fn packed_seeded_blob(n: usize, k: usize, rng: &mut SplitMix64) -> Vec<u8> {
        const PACKED_BYTES: [u8; 8] = [0x12, 0x23, 0x9a, 0xab, 0x1a, 0x2b, 0x39, 0x92];
        const SCALE_BYTES: [u8; 3] = [0x34, 0x38, 0x3c];
        let mut w = vec![0u8; n * k / 2];
        for row in 0..n {
            let base = row * (k / 2);
            for step in 0..4 {
                let off = (row * 13 + step * 37 + (rng.next_u64() as usize)) % (k / 2);
                w[base + off] = PACKED_BYTES[(rng.next_u64() as usize) & 7];
            }
        }
        let scale_byte = SCALE_BYTES[(rng.next_u64() as usize) % SCALE_BYTES.len()];
        w.extend(vec![scale_byte; n * k / 16]);
        w.extend((1.0f32 / 32.0).to_le_bytes());
        w
    }

    fn packed_seeded_op(
        repo: &mut MemoryRepo,
        role: &str,
        n: usize,
        k: usize,
        weight_bytes: Vec<u8>,
        input_scale: f32,
    ) -> Fragment {
        let w = tensor::<NVFP4, 2>(repo, [n as u64, k as u64], weight_bytes);
        let scale = operation::<F32, 0>(
            repo,
            native::INPUT_SCALE,
            [],
            input_scale.to_le_bytes().to_vec(),
        );
        entity! { attrs::kind: role, attrs::weight*: w, attrs::member*: scale }
    }

    fn mamba_cfg(c: &TextConfig) -> contract::Config {
        contract::Config {
            heads: c.mamba_num_heads,
            head_dim: c.mamba_head_dim,
            groups: c.n_groups,
            state_dim: c.ssm_state_size,
            conv_kernel: c.conv_kernel,
            norm_epsilon: c.layer_norm_epsilon,
            time_step_min: 0.0,
        }
    }

    struct HybridModelFixture<S> {
        model: Arc<DeviceModel<S>>,
        limits: Limits,
        config: TextConfig,
    }

    /// Build and upload the 6-layer full-MoE-width synthetic Nemotron-H hybrid
    /// (`Mamba, Moe, Attention, Mamba, Moe, Attention`; 512 experts, top_k=22,
    /// NVFP4 weights, W4A4 activations) with a real byte-level `ChatCodec`
    /// tokenizer (`vocab_size = 1256`).
    fn build_hybrid_generator_model(
        capacity: usize,
    ) -> HybridModelFixture<impl BlobStoreGet + Send + Sync> {
        let mut rng = SplitMix64(0x6e65_6d6f_2026_0002);
        let tok_bytes = synthetic_chat_tokenizer_bytes();
        let (safe_ids, eos_trigger_id) = safe_text_and_trigger_ids(&tok_bytes);

        let mut repo = MemoryRepo::default();
        let key = SigningKey::generate(&mut rand::rngs::OsRng);
        let policy = CollectionPolicy::new(
            AdmissionPolicy::direct(key.verifying_key()),
            AdmissionPolicy::direct(key.verifying_key()),
        );
        let collection: model_collection::ModelCollection = repo
            .collection("synthetic-gen-grouped-hybrid", policy)
            .unwrap();

        let value: Value = serde_json::from_str(&format!(
            r#"{{
                "model_type":"nemotron_h",
                "layers_block_type":["mamba","moe","attention","mamba","moe","attention"],
                "hidden_size":4096,"vocab_size":{VOCAB_SIZE},"max_position_embeddings":{capacity},
                "layer_norm_epsilon":0.00001,"residual_in_fp32":false,
                "rescale_prenorm_residual":true,"tie_word_embeddings":false,
                "bos_token_id":1,"eos_token_id":11,"pad_token_id":0,
                "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,
                "attention_bias":false,"sliding_window":null,"conv_kernel":2,"expand":1,
                "mamba_head_dim":64,"mamba_num_heads":64,"mamba_hidden_act":"silu",
                "mamba_proj_bias":false,"mamba_ssm_cache_dtype":"float32","use_bias":false,
                "use_conv_bias":true,"ssm_state_size":4,"n_groups":1,"chunk_size":128,
                "time_step_limit":[0,{{"__float__":"Infinity"}}],
                "time_step_min":0.001,"time_step_max":0.1,"time_step_floor":0.0001,
                "intermediate_size":0,"mlp_hidden_act":"relu2","mlp_bias":false,
                "moe_intermediate_size":2688,"moe_latent_size":1024,
                "moe_shared_expert_intermediate_size":5376,"moe_shared_expert_overlap":false,
                "n_routed_experts":512,"n_shared_experts":1,"num_experts_per_tok":22,
                "norm_topk_prob":true,"routed_scaling_factor":5.0,"n_group":1,"topk_group":1
            }}"#
        ))
        .unwrap();
        let c: TextConfig = serde_json::from_value(value.clone()).unwrap();
        let g = mamba_cfg(&c).layout().unwrap();
        let mut layer_ids = Vec::new();
        let mut members = Fragment::empty();

        for (index, kind) in c.layers_block_type.iter().enumerate() {
            let mut ops = operation::<BF16, 1>(&mut repo, "pre-norm", [H as u64], bf(1.0, H));
            match kind {
                LayerKind::Mamba => {
                    ops += dense_seeded(&mut repo, "mamba.in_proj", g.projected, H, &mut rng);
                    ops += dense_seeded(&mut repo, "mamba.out_proj", H, g.inner, &mut rng);
                    ops += operation::<BF16, 3>(
                        &mut repo,
                        "mamba.conv1d.weight",
                        [g.conv_channels as u64, 1, 2],
                        bf(0.45, g.conv_channels * 2),
                    );
                    ops += operation::<BF16, 1>(
                        &mut repo,
                        "mamba.conv1d.bias",
                        [g.conv_channels as u64],
                        bf(0.01, g.conv_channels),
                    );
                    ops += operation::<BF16, 1>(
                        &mut repo,
                        "mamba.norm",
                        [g.inner as u64],
                        bf(1.0, g.inner),
                    );
                    for (role, v) in [
                        ("mamba.A_log", -1.0f32),
                        ("mamba.D", 1.0),
                        ("mamba.dt_bias", -1.0),
                    ] {
                        ops +=
                            operation::<F32, 1>(&mut repo, role, [64], v.to_le_bytes().repeat(64));
                    }
                }
                LayerKind::Attention => {
                    for (role, n, k) in [
                        ("attention.q_proj", H, H),
                        ("attention.k_proj", 256, H),
                        ("attention.v_proj", 256, H),
                        ("attention.o_proj", H, H),
                    ] {
                        ops += dense_seeded(&mut repo, role, n, k, &mut rng);
                    }
                }
                LayerKind::Moe => {
                    let mut router = Vec::with_capacity(512 * H * 2);
                    for _ in 0..512 * H {
                        let v = rng.next_f32_signed() * 0.08;
                        router.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                    ops += operation::<BF16, 2>(&mut repo, "moe.router", [512, H as u64], router);
                    let bias: Vec<u8> = (0..512)
                        .flat_map(|e| (if e < 12 { 0.35f32 } else { 0.0f32 }).to_le_bytes())
                        .collect();
                    ops += operation::<F32, 1>(&mut repo, "moe.router-bias", [512], bias);
                    ops += operation::<BF16, 2>(
                        &mut repo,
                        "moe.fc1_latent_proj",
                        [1024, H as u64],
                        sparse_bf(1024, H),
                    );
                    ops += operation::<BF16, 2>(
                        &mut repo,
                        "moe.fc2_latent_proj",
                        [H as u64, 1024],
                        sparse_bf(H, 1024),
                    );
                    let sh_up = packed_seeded_blob(5376, H, &mut rng);
                    let sh_down = packed_seeded_blob(H, 5376, &mut rng);
                    ops += packed_seeded_op(
                        &mut repo,
                        "moe.shared.up_proj",
                        5376,
                        H,
                        sh_up,
                        1.0 / 64.0,
                    );
                    ops += packed_seeded_op(
                        &mut repo,
                        "moe.shared.down_proj",
                        H,
                        5376,
                        sh_down,
                        1.0 / 64.0,
                    );
                    let templates: Vec<(Fragment, Fragment)> = (0..32)
                        .map(|_| {
                            let up_blob = packed_seeded_blob(2688, 1024, &mut rng);
                            let down_blob = packed_seeded_blob(1024, 2688, &mut rng);
                            let up_w = tensor::<NVFP4, 2>(&mut repo, [2688, 1024], up_blob);
                            let down_w = tensor::<NVFP4, 2>(&mut repo, [1024, 2688], down_blob);
                            (up_w, down_w)
                        })
                        .collect();
                    for expert_idx in 0..512u64 {
                        let (ref up_w, ref down_w) =
                            templates[(expert_idx as usize) % templates.len()];
                        let up_scale = 1.0f32 / (48.0 + ((expert_idx % 64) as f32) * 0.5);
                        let down_scale = 1.0f32 / (52.0 + ((expert_idx % 48) as f32) * 0.5);
                        let up_sc = operation::<F32, 0>(
                            &mut repo,
                            native::INPUT_SCALE,
                            [],
                            up_scale.to_le_bytes().to_vec(),
                        );
                        let down_sc = operation::<F32, 0>(
                            &mut repo,
                            native::INPUT_SCALE,
                            [],
                            down_scale.to_le_bytes().to_vec(),
                        );
                        let up_op = entity! {
                            attrs::kind: "moe.up_proj",
                            attrs::weight*: up_w.clone(),
                            attrs::member*: up_sc
                        };
                        let down_op = entity! {
                            attrs::kind: "moe.down_proj",
                            attrs::weight*: down_w.clone(),
                            attrs::member*: down_sc
                        };
                        let pair = up_op + down_op;
                        ops += entity! {
                            attrs::kind: pile::EXPERT,
                            attrs::index: expert_idx,
                            attrs::member*: pair
                        };
                    }
                }
            }
            let layer = entity! {
                attrs::kind: pile::LAYER,
                attrs::index: index as u64,
                attrs::member*: ops
            };
            layer_ids.push(layer.root().unwrap());
            members += layer;
        }

        let mut emb = Vec::with_capacity(VOCAB_SIZE * H * 2);
        for tok in 0..VOCAB_SIZE {
            for col in 0..H {
                let v = if col == EOS_TRIGGER_COL {
                    if tok == eos_trigger_id { 48.0 } else { 0.0 }
                } else {
                    rng.next_f32_signed() * 0.3
                };
                emb.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        members += operation::<BF16, 2>(&mut repo, "embedding", [VOCAB_SIZE as u64, H as u64], emb);
        members += operation::<BF16, 1>(&mut repo, "final-norm", [H as u64], bf(1.0, H));
        members += lm_head_seeded(&mut repo, &safe_ids, &mut rng);

        let mut facts = Fragment::empty();
        let cfg_id = jsonfacts::save_json(&json!({"text": value}), &mut repo, &mut facts).unwrap();
        members += entity! { attrs::kind: "nemotron-h-config", attrs::member: cfg_id };
        let tok_frag =
            tokenizer_binding::save(&tok_bytes, "gen-grouped-fixture", &mut repo).unwrap();
        let tok_id = tok_frag.root().unwrap();
        let base_id = tokenizer_binding::bases(tok_frag.facts(), tok_id)
            .next()
            .unwrap();
        let pre_id = tokenizer_binding::pre_tokenizers(tok_frag.facts(), tok_id)
            .next()
            .unwrap();
        members += tok_frag;
        let mut root = entity! {
            attrs::kind: "nemotron-h",
            attrs::member*: members,
            tokenizer::attrs::tokenizer: tok_id
        };
        let root_id = root.root().unwrap();
        root += facts;
        repo.commit(collection, &key, root).unwrap();
        let snapshot =
            model_collection::snapshot_model_collection_for(&repo.snapshot().unwrap(), collection)
                .unwrap();

        let source = Source {
            collection: collection.handle(),
            root: root_id,
            config: cfg_id,
            tokenizer_binding: tok_id,
            tokenizer_base: base_id,
            pre_tokenizer: pre_id,
        };
        let ro = resident_ownership(
            &c,
            Limits {
                capacity,
                max_resident_bytes: usize::MAX,
                max_chunk_bytes: usize::MAX,
            },
        )
        .unwrap();
        let adm = admission(
            &c,
            Limits {
                capacity,
                max_resident_bytes: usize::MAX,
                max_chunk_bytes: usize::MAX,
            },
            capacity,
        )
        .unwrap();
        let limits = Limits {
            capacity,
            max_resident_bytes: ro.fixed_model_bytes + ro.private_state_bytes + (64 << 20),
            max_chunk_bytes: adm
                .prefill
                .device_working_bytes
                .max(adm.max_capacity_chunk_bytes)
                .max(512 << 20),
        };
        let seed_session = Session::from_snapshot(
            Arc::new(snapshot),
            source,
            &layer_ids,
            CudaDevice { index: 0 },
            limits,
        )
        .unwrap();
        let model = seed_session.device_model().clone();
        drop(seed_session);
        HybridModelFixture {
            model,
            limits,
            config: c,
        }
    }

    fn make_generator<S: BlobStoreGet>(
        model: &Arc<DeviceModel<S>>,
        limits: Limits,
    ) -> Generator<S> {
        let session = Session::from_device_model(model.clone(), limits).unwrap();
        Generator::new_with_tools(session, Tools::exec_only()).unwrap()
    }

    fn text_history(system: &str, user: &str) -> History {
        History {
            system: system.into(),
            rendered_system: None,
            messages: vec![Message::User(user.into())],
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn assert_exact_turn_parity<S: BlobStoreGet>(
        label: &str,
        grp: &TurnOutput,
        ser: &TurnOutput,
        grp_gen: &Generator<S>,
        ser_gen: &Generator<S>,
    ) -> f32 {
        assert_eq!(grp.emitted_ids, ser.emitted_ids, "{label}: emitted_ids");
        assert_eq!(
            grp.completion.stop, ser.completion.stop,
            "{label}: stop reason"
        );
        assert_eq!(
            grp.completion.partial.raw_text, ser.completion.partial.raw_text,
            "{label}: raw_text"
        );
        assert_eq!(
            grp.completion.partial.reasoning, ser.completion.partial.reasoning,
            "{label}: reasoning"
        );
        assert_eq!(
            grp.completion.partial.answer, ser.completion.partial.answer,
            "{label}: answer"
        );
        assert_eq!(
            grp.completion.partial.protocol_error, ser.completion.partial.protocol_error,
            "{label}: protocol_error"
        );
        assert_eq!(
            grp.completion.proposals, ser.completion.proposals,
            "{label}: proposals"
        );
        assert_eq!(
            grp.decoded_complete, ser.decoded_complete,
            "{label}: decoded_complete"
        );
        assert_eq!(grp.limit, ser.limit, "{label}: limit");
        assert_eq!(
            grp.committed_tokens, ser.committed_tokens,
            "{label}: committed_tokens"
        );
        assert_eq!(
            grp.session_status, ser.session_status,
            "{label}: session_status"
        );
        let grp_logits = grp_gen.session().last_logits().unwrap().values;
        let ser_logits = ser_gen.session().last_logits().unwrap().values;
        let diff = max_abs_diff(grp_logits, ser_logits);
        assert_eq!(diff, 0.0, "{label}: logits max_abs_diff={diff}");
        assert_eq!(
            state_bytes(grp_gen.session()),
            state_bytes(ser_gen.session()),
            "{label}: Mamba + KV state bytes diverged"
        );
        diff
    }

    fn summarize_ms(samples: &[f64]) -> Value {
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        };
        let p95_idx = ((n as f64) * 0.95).ceil() as usize;
        let p95 = sorted[p95_idx.saturating_sub(1).min(n - 1)];
        let mean = sorted.iter().sum::<f64>() / (n as f64);
        json!({
            "n": n,
            "median": median,
            "p95": p95,
            "max": sorted[n - 1],
            "min": sorted[0],
            "mean": mean,
        })
    }

    fn median_of(samples: &[f64]) -> f64 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        }
    }

    fn meminfo_kib(key: &str) -> u64 {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix(key) {
                if let Some(num) = rest.split_whitespace().nth(1) {
                    return num.parse().unwrap_or(0);
                }
            }
        }
        0
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_grouped_n2_parity_and_continuation() {
        let HybridModelFixture {
            model,
            limits,
            config,
        } = build_hybrid_generator_model(256);
        let ro = resident_ownership(&config, limits).unwrap();

        let mut grp_a = make_generator(&model, limits);
        let mut grp_b = make_generator(&model, limits);
        let mut ser_a = make_generator(&model, limits);
        let mut ser_b = make_generator(&model, limits);

        let opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };
        let mut hist_a = text_history("Owner A system", "Summarize alpha status cleanly.");
        let mut hist_b = text_history(
            "Owner B system",
            "List beta diagnostics with distinct length and tokens.",
        );

        // Turn 1: initial independent prompts.
        let ser_out_a1 = ser_a.turn(&hist_a, opts, || false);
        let ser_out_b1 = ser_b.turn(&hist_b, opts, || false);
        assert_eq!(ser_out_a1.emitted_ids.len(), 6);
        assert_eq!(ser_out_b1.emitted_ids.len(), 6);
        assert_ne!(
            ser_out_a1.emitted_ids, ser_out_b1.emitted_ids,
            "independent prompts must drive distinct token trajectories"
        );
        assert_eq!(ser_out_a1.completion.stop, StopReason::Budget);
        assert_eq!(ser_out_b1.completion.stop, StopReason::Budget);

        let grp_outs1 = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut grp_a,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut grp_b,
                    history: &hist_b,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();
        let diff_a1 =
            assert_exact_turn_parity("turn1_owner_a", &grp_outs1[0], &ser_out_a1, &grp_a, &ser_a);
        let diff_b1 =
            assert_exact_turn_parity("turn1_owner_b", &grp_outs1[1], &ser_out_b1, &grp_b, &ser_b);

        // Turn 2: multi-turn independent continuation reusing each session's history.
        hist_a.messages.push(Message::Assistant {
            reasoning: ser_out_a1.completion.partial.reasoning.clone(),
            answer: ser_out_a1.completion.partial.answer.clone(),
            tool_calls: Vec::new(),
        });
        hist_a
            .messages
            .push(Message::User("Continue alpha turn two.".into()));

        hist_b.messages.push(Message::Assistant {
            reasoning: ser_out_b1.completion.partial.reasoning.clone(),
            answer: ser_out_b1.completion.partial.answer.clone(),
            tool_calls: Vec::new(),
        });
        hist_b.messages.push(Message::User(
            "Continue beta turn two with more detail.".into(),
        ));

        let ser_out_a2 = ser_a.turn(&hist_a, opts, || false);
        let ser_out_b2 = ser_b.turn(&hist_b, opts, || false);
        assert_ne!(
            ser_out_a2.emitted_ids, ser_out_b2.emitted_ids,
            "independent continuation turns must drive distinct token trajectories"
        );
        let grp_outs2 = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut grp_a,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut grp_b,
                    history: &hist_b,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();
        let diff_a2 =
            assert_exact_turn_parity("turn2_owner_a", &grp_outs2[0], &ser_out_a2, &grp_a, &ser_a);
        let diff_b2 =
            assert_exact_turn_parity("turn2_owner_b", &grp_outs2[1], &ser_out_b2, &grp_b, &ser_b);

        println!(
            "GENERATION_GPU_N2_PARITY {}",
            json!({
                "geometry": {
                    "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                    "experts": moe::EXPERTS,
                    "top_k": moe::TOP_K,
                    "vocab_size": config.vocab_size,
                    "capacity": limits.capacity,
                    "fixed_model_bytes": ro.fixed_model_bytes,
                    "private_state_bytes_per_session": ro.private_state_bytes,
                },
                "turn1": {
                    "owner_a": {
                        "emitted_ids": grp_outs1[0].emitted_ids,
                        "answer": grp_outs1[0].completion.partial.answer,
                        "committed_tokens": grp_outs1[0].committed_tokens,
                        "max_abs_diff": diff_a1,
                        "state_bytes_equal": true,
                    },
                    "owner_b": {
                        "emitted_ids": grp_outs1[1].emitted_ids,
                        "answer": grp_outs1[1].completion.partial.answer,
                        "committed_tokens": grp_outs1[1].committed_tokens,
                        "max_abs_diff": diff_b1,
                        "state_bytes_equal": true,
                    },
                },
                "turn2_continuation": {
                    "owner_a": {
                        "emitted_ids": grp_outs2[0].emitted_ids,
                        "answer": grp_outs2[0].completion.partial.answer,
                        "committed_tokens": grp_outs2[0].committed_tokens,
                        "max_abs_diff": diff_a2,
                        "state_bytes_equal": true,
                    },
                    "owner_b": {
                        "emitted_ids": grp_outs2[1].emitted_ids,
                        "answer": grp_outs2[1].completion.partial.answer,
                        "committed_tokens": grp_outs2[1].committed_tokens,
                        "max_abs_diff": diff_b2,
                        "state_bytes_equal": true,
                    },
                },
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_grouped_n2_stall_early_finish_and_late_arrival() {
        let HybridModelFixture { model, limits, .. } = build_hybrid_generator_model(256);

        let hist_a = text_history("Sys A", "Longer owner A stream for dynamic tests.");
        let hist_b = text_history("Sys B", "Peer B stream joining and leaving cleanly.");
        let hist_eos = text_history("Sys EOS", "Immediate eos trigger ~~~~~~~~");

        let opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };
        let opts_b_short = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 2,
        };
        let opts_b_full = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 4,
        };

        // Serial baselines on fresh sessions.
        let mut ser_a = make_generator(&model, limits);
        let mut ser_b_short = make_generator(&model, limits);
        let mut ser_b_full = make_generator(&model, limits);
        let mut ser_eos = make_generator(&model, limits);
        let base_a = ser_a.turn(&hist_a, opts_a, || false);
        let base_b_short = ser_b_short.turn(&hist_b, opts_b_short, || false);
        let base_b_full = ser_b_full.turn(&hist_b, opts_b_full, || false);
        let base_eos = ser_eos.turn(&hist_eos, opts_a, || false);
        assert_eq!(base_eos.completion.stop, StopReason::Eos { id: 11 });
        assert_eq!(base_eos.emitted_ids, vec![11]);

        // 1. Late arrival: A runs 2 steps at N=1 before B arrives, then B joins at N=2,
        //    then B finishes early (budget=2) while A finishes at N=1.
        let mut ga = make_generator(&model, limits);
        let mut gb = make_generator(&model, limits);
        let mut late_dispatches = Vec::new();
        let (out_a_late, out_b_late) = {
            let mut ta = ga.begin_grouped_turn(&hist_a, opts_a, || false);
            for _ in 0..2 {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                late_dispatches.push(s.dispatched);
            }
            assert_eq!(ta.emitted_ids().len(), 2);

            let mut tb = gb.begin_grouped_turn(&hist_b, opts_b_short, || false);
            while !tb.is_finished() {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                late_dispatches.push(s.dispatched);
            }
            let out_b = tb.into_output().unwrap();
            while !ta.is_finished() {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                late_dispatches.push(s.dispatched);
            }
            (ta.into_output().unwrap(), out_b)
        };
        assert_exact_turn_parity("late_owner_a", &out_a_late, &base_a, &ga, &ser_a);
        assert_exact_turn_parity(
            "late_owner_b_budget",
            &out_b_late,
            &base_b_short,
            &gb,
            &ser_b_short,
        );
        // Steps: [N=1, N=1, N=2 (A2+B0), N=1 (A3; B1 hits budget), N=1 (A4), N=0 (A5 hits budget)]
        assert_eq!(late_dispatches, vec![1, 1, 2, 1, 1, 0]);

        // 2. Early EOS on GPU: B hits real StopReason::Eos { id: 11 } on step 0 while
        //    A dispatches immediately in that same step and finishes at exact parity.
        let mut ga_eos = make_generator(&model, limits);
        let mut gb_eos = make_generator(&model, limits);
        let outs_eos = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut ga_eos,
                    history: &hist_a,
                    options: opts_a,
                },
                GroupedTurnRequest {
                    generator: &mut gb_eos,
                    history: &hist_eos,
                    options: opts_a,
                },
            ],
            |_| false,
        )
        .unwrap();
        assert_exact_turn_parity("eos_peer_a", &outs_eos[0], &base_a, &ga_eos, &ser_a);
        assert_exact_turn_parity("eos_peer_b", &outs_eos[1], &base_eos, &gb_eos, &ser_eos);

        // 3. Mid-turn cancel of peer B after 2 emitted tokens: A continues immediately.
        let mut ga_can = make_generator(&model, limits);
        let mut gb_can = make_generator(&model, limits);
        let (out_a_can, out_b_can) = {
            let mut ta = ga_can.begin_grouped_turn(&hist_a, opts_a, || false);
            let mut tb = gb_can.begin_grouped_turn(&hist_b, opts_b_full, || false);
            for _ in 0..2 {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 2);
            }
            let out_b = tb.cancel_and_finish();
            while !ta.is_finished() {
                step_grouped(&mut [ta.as_step()], |_| false).unwrap();
            }
            (ta.into_output().unwrap(), out_b)
        };
        assert_exact_turn_parity("cancel_peer_a", &out_a_can, &base_a, &ga_can, &ser_a);
        assert_eq!(out_b_can.completion.stop, StopReason::Cancelled);
        assert_eq!(out_b_can.emitted_ids, base_b_full.emitted_ids[..2]);
        assert_eq!(out_b_can.session_status, Status::Ready);

        // 4. Stalled peer between steps: A advances 2 steps while B is paused,
        //    then B resumes and rejoins N=2; both finish at exact serial parity.
        let mut ga_stall = make_generator(&model, limits);
        let mut gb_stall = make_generator(&model, limits);
        let mut stall_dispatches = Vec::new();
        let (out_a_stall, out_b_stall) = {
            let mut ta = ga_stall.begin_grouped_turn(&hist_a, opts_a, || false);
            let mut tb = gb_stall.begin_grouped_turn(&hist_b, opts_b_full, || false);
            // Step 0 together (N=2)
            stall_dispatches.push(
                step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false)
                    .unwrap()
                    .dispatched,
            );
            // B stalls for 2 steps: A advances alone immediately!
            for _ in 0..2 {
                stall_dispatches.push(
                    step_grouped(&mut [ta.as_step()], |_| false)
                        .unwrap()
                        .dispatched,
                );
            }
            assert_eq!(ta.emitted_ids().len(), 3);
            assert_eq!(tb.emitted_ids().len(), 1);
            // B resumes and both finish cooperatively.
            while !ta.is_finished() || !tb.is_finished() {
                stall_dispatches.push(
                    step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false)
                        .unwrap()
                        .dispatched,
                );
            }
            (ta.into_output().unwrap(), tb.into_output().unwrap())
        };
        assert_exact_turn_parity("stall_peer_a", &out_a_stall, &base_a, &ga_stall, &ser_a);
        assert_exact_turn_parity(
            "stall_peer_b",
            &out_b_stall,
            &base_b_full,
            &gb_stall,
            &ser_b_full,
        );
        assert_eq!(stall_dispatches, vec![2, 1, 1, 2, 2, 0]);

        println!(
            "GENERATION_GPU_N2_DYNAMIC {}",
            json!({
                "late_arrival_dispatches": late_dispatches,
                "early_eos_stop_b": format!("{:?}", outs_eos[1].completion.stop),
                "cancel_emitted_b": out_b_can.emitted_ids,
                "stall_resume_dispatches": stall_dispatches,
                "all_exact_parity": true,
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_grouped_n2_fault_distinction() {
        let HybridModelFixture { model, limits, .. } = build_hybrid_generator_model(256);
        let hist_a = text_history("Sys A", "Healthy owner A prompt.");
        let hist_b = text_history("Sys B", "Peer B prompt.");
        let hist_oversized = text_history("Sys Bad", &"x".repeat(400));
        let opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 4,
        };

        let mut ser_a = make_generator(&model, limits);
        let base_a = ser_a.turn(&hist_a, opts, || false);

        // (a1) Pre-dispatch bad input (prompt exceeds capacity):
        //      Owner B rejected with StopReason::Error, B session unmutated (Ready),
        //      DeviceModel healthy, peer A finishes with exact parity.
        let mut ga1 = make_generator(&model, limits);
        let mut gb1 = make_generator(&model, limits);
        let outs_bad = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut ga1,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut gb1,
                    history: &hist_oversized,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();
        assert_exact_turn_parity(
            "predispatch_bad_peer_a",
            &outs_bad[0],
            &base_a,
            &ga1,
            &ser_a,
        );
        assert!(matches!(outs_bad[1].completion.stop, StopReason::Error(_)));
        assert_eq!(outs_bad[1].session_status, Status::Ready);
        assert_eq!(outs_bad[1].committed_tokens, 0);
        assert!(gb1.session().committed_ids().is_empty());
        assert!(Session::from_device_model(model.clone(), limits).is_ok());

        // (a2) Pre-dispatch already-poisoned Owner B (individually poisoned on a healthy
        //      DeviceModel via single-session fault): rejected BEFORE decode_grouped dispatch
        //      without mutating B or latching DeviceModel health; peer A completes with exact parity.
        let mut ga2 = make_generator(&model, limits);
        let mut gb2 = make_generator(&model, limits);
        inject_nan_before_layer(gb2.session_mut(), 1);
        let single_err = gb2.session_mut().append_ids(&[1001]);
        assert!(single_err.is_err());
        assert_eq!(gb2.session().status(), Status::Poisoned);
        assert!(Session::from_device_model(model.clone(), limits).is_ok());

        let outs_pois = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut ga2,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut gb2,
                    history: &hist_b,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();
        assert_exact_turn_parity(
            "predispatch_poisoned_peer_a",
            &outs_pois[0],
            &base_a,
            &ga2,
            &ser_a,
        );
        assert!(matches!(
            outs_pois[1].completion.stop,
            StopReason::Error(ref e) if e.contains("poisoned")
        ));
        assert_eq!(outs_pois[1].session_status, Status::Poisoned);
        assert_eq!(outs_pois[1].committed_tokens, 0);
        assert!(Session::from_device_model(model.clone(), limits).is_ok());

        // (b) Post-dispatch shared device execution failure inside decode_grouped:
        //     shared DeviceModel terminally stops, all participating sessions become
        //     Status::Poisoned, affected owners receive StopReason::Error retaining
        //     already-emitted IDs, and any subsequent turn fails loudly.
        let mut gc_bystander = make_generator(&model, limits);
        let mut ga4 = make_generator(&model, limits);
        let mut gb4 = make_generator(&model, limits);
        // Prefill exact prompts via max_new_tokens=1 so committed_ids == exact prompt.
        let pre_opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 1,
        };
        let pre_a = ga4.turn(&hist_a, pre_opts, || false);
        let pre_b = gb4.turn(&hist_b, pre_opts, || false);
        assert_eq!(pre_a.session_status, Status::Ready);
        assert_eq!(pre_b.session_status, Status::Ready);
        // Inject NaN before MoE layer 1 on gb4; next turn reuses exact committed prompt
        // (zero prefill) so the fault fires post-dispatch inside `decode_grouped`!
        inject_nan_before_layer(gb4.session_mut(), 1);

        let outs_post = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut ga4,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut gb4,
                    history: &hist_b,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();

        assert!(matches!(
            outs_post[0].completion.stop,
            StopReason::Error(ref e) if e.contains("grouped generated-token decode")
        ));
        assert!(matches!(
            outs_post[1].completion.stop,
            StopReason::Error(ref e) if e.contains("grouped generated-token decode")
        ));
        assert_eq!(outs_post[0].emitted_ids, vec![base_a.emitted_ids[0]]);
        assert_eq!(outs_post[1].emitted_ids.len(), 1);
        assert_eq!(outs_post[0].session_status, Status::Poisoned);
        assert_eq!(outs_post[1].session_status, Status::Poisoned);
        assert_eq!(ga4.session().status(), Status::Poisoned);
        assert_eq!(gb4.session().status(), Status::Poisoned);
        assert_eq!(gc_bystander.session().status(), Status::Poisoned);

        // Subsequent turns on affected owners AND idle bystander fail loudly,
        // and new sessions from the stopped DeviceModel are refused.
        let after_a = ga4.turn(&hist_a, opts, || false);
        let after_c = gc_bystander.turn(&hist_a, opts, || false);
        assert!(matches!(after_a.completion.stop, StopReason::Error(_)));
        assert_eq!(after_a.session_status, Status::Poisoned);
        assert!(matches!(after_c.completion.stop, StopReason::Error(_)));
        assert_eq!(after_c.session_status, Status::Poisoned);
        let after_grouped = turn_grouped(
            &mut [GroupedTurnRequest {
                generator: &mut gc_bystander,
                history: &hist_a,
                options: opts,
            }],
            |_| false,
        )
        .unwrap();
        assert!(matches!(
            after_grouped[0].completion.stop,
            StopReason::Error(_)
        ));
        assert_eq!(after_grouped[0].session_status, Status::Poisoned);
        assert!(Session::from_device_model(model.clone(), limits).is_err());

        println!(
            "GENERATION_GPU_N2_FAULTS {}",
            json!({
                "predispatch_bad_input": {
                    "peer_a_parity": true,
                    "owner_b_status": format!("{:?}", outs_bad[1].session_status),
                    "model_healthy": true,
                },
                "predispatch_already_poisoned": {
                    "peer_a_parity": true,
                    "owner_b_status": format!("{:?}", outs_pois[1].session_status),
                    "model_healthy": true,
                },
                "postdispatch_shared_failure": {
                    "owner_a_emitted_retained": outs_post[0].emitted_ids,
                    "owner_b_emitted_retained": outs_post[1].emitted_ids,
                    "owner_a_status": format!("{:?}", outs_post[0].session_status),
                    "owner_b_status": format!("{:?}", outs_post[1].session_status),
                    "bystander_status": format!("{:?}", gc_bystander.session().status()),
                    "subsequent_turn_refused": true,
                    "from_device_model_refused": true,
                },
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_grouped_n2_caller_timing() {
        let HybridModelFixture {
            model,
            limits,
            config,
        } = build_hybrid_generator_model(256);
        let alloc_cfg =
            std::env::var("CUBECL_MEMORY_CONFIG").unwrap_or_else(|_| "default".to_string());

        let hist_a = text_history(
            "Timing Owner A",
            "Generate a steady diagnostic token sequence for alpha timing.",
        );
        let hist_b = text_history(
            "Timing Owner B",
            "Generate an independent beta sequence with distinct prompt length and tokens.",
        );
        let gen_tokens = 8usize;
        let opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: gen_tokens,
        };
        let pre_opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 1,
        };

        let mut gen_a = make_generator(&model, limits);
        let mut gen_b = make_generator(&model, limits);
        // Reset both sessions to exact committed prompt boundary (zero prefill noise)
        // for the steady-state decode timing helper.
        let reset_to_prompt = |ga: &mut Generator<_>, gb: &mut Generator<_>| {
            ga.session_mut().reset().unwrap();
            gb.session_mut().reset().unwrap();
            let _ = ga.turn(&hist_a, pre_opts, || false);
            let _ = gb.turn(&hist_b, pre_opts, || false);
        };

        // Parity check before timing.
        reset_to_prompt(&mut gen_a, &mut gen_b);
        let ref_a = gen_a.turn(&hist_a, opts, || false);
        let ref_b = gen_b.turn(&hist_b, opts, || false);
        assert_eq!(ref_a.emitted_ids.len(), gen_tokens);
        assert_eq!(ref_b.emitted_ids.len(), gen_tokens);
        assert_ne!(
            ref_a.emitted_ids, ref_b.emitted_ids,
            "timing owners must decode distinct token trajectories"
        );

        reset_to_prompt(&mut gen_a, &mut gen_b);
        let grp_ref = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut gen_a,
                    history: &hist_a,
                    options: opts,
                },
                GroupedTurnRequest {
                    generator: &mut gen_b,
                    history: &hist_b,
                    options: opts,
                },
            ],
            |_| false,
        )
        .unwrap();
        assert_eq!(grp_ref[0].emitted_ids, ref_a.emitted_ids);
        assert_eq!(grp_ref[1].emitted_ids, ref_b.emitted_ids);

        // ====================================================================
        // Scenario 1: Both owners initially ready (warmed, both orders)
        // ====================================================================
        // Serial helper: Generator::turn for A then Generator::turn for B from
        // prompt-ready state, recording full turn wall time and per-token time
        // (via step-level serial baseline + uninstrumented Generator::turn wall).
        let run_serial_turns = |ga: &mut Generator<_>, gb: &mut Generator<_>| -> (f64, f64, f64) {
            let t0 = Instant::now();
            let oa = ga.turn(&hist_a, opts, || false);
            let ta_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ob = gb.turn(&hist_b, opts, || false);
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(oa.emitted_ids.len(), gen_tokens);
            assert_eq!(ob.emitted_ids.len(), gen_tokens);
            (wall_ms, ta_ms, wall_ms - ta_ms)
        };

        let run_grouped_steps =
            |ga: &mut Generator<_>, gb: &mut Generator<_>| -> (f64, f64, Vec<f64>) {
                let t0 = Instant::now();
                let mut ta = ga.begin_grouped_turn(&hist_a, opts, || false);
                let mut tb = gb.begin_grouped_turn(&hist_b, opts, || false);
                let mut prev = Instant::now();
                let mut step_ms = Vec::with_capacity(gen_tokens);
                while !ta.is_finished() || !tb.is_finished() {
                    let _ = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                    let now = Instant::now();
                    step_ms.push(now.duration_since(prev).as_secs_f64() * 1e3);
                    prev = now;
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let oa = ta.into_output().unwrap();
                let ob = tb.into_output().unwrap();
                assert_eq!(oa.emitted_ids, ref_a.emitted_ids);
                assert_eq!(ob.emitted_ids, ref_b.emitted_ids);
                // Decode inter-token steps are steps 0..gen_tokens-1 (each dispatches N=2).
                let first_decode_ms = step_ms[0];
                (wall_ms, first_decode_ms, step_ms[..gen_tokens - 1].to_vec())
            };

        let warmup = 3usize;
        let iters = 12usize;
        for _ in 0..warmup {
            reset_to_prompt(&mut gen_a, &mut gen_b);
            let _ = run_serial_turns(&mut gen_a, &mut gen_b);
            reset_to_prompt(&mut gen_a, &mut gen_b);
            let _ = run_grouped_steps(&mut gen_a, &mut gen_b);
        }

        let mut both_ready_orders = Vec::new();
        for (order_name, grouped_first) in [
            ("serial_then_grouped", false),
            ("grouped_then_serial", true),
        ] {
            let mut s_wall = Vec::new();
            let mut s_tps = Vec::new();
            let mut s_owner_a_ms = Vec::new();
            let mut s_owner_b_ms = Vec::new();
            let mut s_per_tok_ms = Vec::new();
            let mut g_wall = Vec::new();
            let mut g_tps = Vec::new();
            let mut g_next_tok_ms = Vec::new();
            let mut g_itl_ms = Vec::new();

            for _ in 0..iters {
                if !grouped_first {
                    reset_to_prompt(&mut gen_a, &mut gen_b);
                    let (sw, sa_ms, sb_ms) = run_serial_turns(&mut gen_a, &mut gen_b);
                    s_wall.push(sw);
                    s_tps.push(((2 * gen_tokens) as f64) * 1000.0 / sw);
                    s_owner_a_ms.push(sa_ms);
                    s_owner_b_ms.push(sb_ms);
                    s_per_tok_ms.push(sa_ms / ((gen_tokens - 1) as f64));
                    s_per_tok_ms.push(sb_ms / ((gen_tokens - 1) as f64));

                    reset_to_prompt(&mut gen_a, &mut gen_b);
                    let (gw, first_ms, itls) = run_grouped_steps(&mut gen_a, &mut gen_b);
                    g_wall.push(gw);
                    g_tps.push(((2 * gen_tokens) as f64) * 1000.0 / gw);
                    g_next_tok_ms.push(first_ms);
                    g_itl_ms.extend(itls);
                } else {
                    reset_to_prompt(&mut gen_a, &mut gen_b);
                    let (gw, first_ms, itls) = run_grouped_steps(&mut gen_a, &mut gen_b);
                    g_wall.push(gw);
                    g_tps.push(((2 * gen_tokens) as f64) * 1000.0 / gw);
                    g_next_tok_ms.push(first_ms);
                    g_itl_ms.extend(itls);

                    reset_to_prompt(&mut gen_a, &mut gen_b);
                    let (sw, sa_ms, sb_ms) = run_serial_turns(&mut gen_a, &mut gen_b);
                    s_wall.push(sw);
                    s_tps.push(((2 * gen_tokens) as f64) * 1000.0 / sw);
                    s_owner_a_ms.push(sa_ms);
                    s_owner_b_ms.push(sb_ms);
                    s_per_tok_ms.push(sa_ms / ((gen_tokens - 1) as f64));
                    s_per_tok_ms.push(sb_ms / ((gen_tokens - 1) as f64));
                }
            }
            let s_tps_med = median_of(&s_tps);
            let g_tps_med = median_of(&g_tps);
            both_ready_orders.push(json!({
                "order": order_name,
                "iterations": iters,
                "tokens_per_owner": gen_tokens,
                "speedup_ratio_vs_serial": g_tps_med / s_tps_med,
                "serial_generator_turn": {
                    "agg_tok_per_s": summarize_ms(&s_tps),
                    "pair_wall_ms": summarize_ms(&s_wall),
                    "owner_a_turn_ms": summarize_ms(&s_owner_a_ms),
                    "owner_b_turn_ms": summarize_ms(&s_owner_b_ms),
                    "avg_decode_step_ms": summarize_ms(&s_per_tok_ms),
                },
                "grouped_generator": {
                    "agg_tok_per_s": summarize_ms(&g_tps),
                    "pair_wall_ms": summarize_ms(&g_wall),
                    "time_to_ready_next_token_ms": summarize_ms(&g_next_tok_ms),
                    "per_owner_inter_token_ms": summarize_ms(&g_itl_ms),
                },
            }));
        }

        // ====================================================================
        // Scenario 2: One owner late / prefilling mid-stream
        // ====================================================================
        let late_opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 10,
        };
        let late_opts_b = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };
        let mut before_arrival_a_ms = Vec::new();
        let mut peer_prefill_ms = Vec::new();
        let mut across_peer_prefill_a_ms = Vec::new();
        let mut joined_n2_a_ms = Vec::new();
        let mut joined_n2_b_ms = Vec::new();

        for iter in 0..(warmup + iters) {
            gen_a.session_mut().reset().unwrap();
            gen_b.session_mut().reset().unwrap();
            let _ = gen_a.turn(&hist_a, pre_opts, || false);
            // gen_b stays empty (cold prompt) to measure actual shared-stream prefill!

            let mut ta = gen_a.begin_grouped_turn(&hist_a, late_opts_a, || false);
            let mut last_a = Instant::now();
            // 3 steps of Owner A alone before Peer B arrives (N=1).
            for _ in 0..3 {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 1);
                let now = Instant::now();
                if iter >= warmup {
                    before_arrival_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                }
                last_a = now;
            }
            // Peer B arrives mid-stream and prefills on the shared stream.
            let prefill_t0 = Instant::now();
            let mut tb = gen_b.begin_grouped_turn(&hist_b, late_opts_b, || false);
            let pf_ms = prefill_t0.elapsed().as_secs_f64() * 1e3;
            let mut last_b = Instant::now();

            // First joined N=2 step after Peer B's prefill.
            let s_join = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
            assert_eq!(s_join.dispatched, 2);
            let now = Instant::now();
            if iter >= warmup {
                peer_prefill_ms.push(pf_ms);
                across_peer_prefill_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                joined_n2_b_ms.push(now.duration_since(last_b).as_secs_f64() * 1e3);
            }
            last_a = now;
            last_b = now;

            // Remaining 4 joined N=2 decode steps.
            for _ in 0..4 {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 2);
                let now = Instant::now();
                if iter >= warmup {
                    joined_n2_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                    joined_n2_b_ms.push(now.duration_since(last_b).as_secs_f64() * 1e3);
                }
                last_a = now;
                last_b = now;
            }
            let _ = ta.cancel_and_finish();
            let _ = tb.cancel_and_finish();
        }

        // ====================================================================
        // Scenario 3: One owner finished early / stalled between steps
        // ====================================================================
        let exit_opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 10,
        };
        let exit_opts_b = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 4,
        };
        let mut exit_before_a_ms = Vec::new();
        let mut exit_boundary_a_ms = Vec::new();
        let mut exit_after_a_ms = Vec::new();

        for iter in 0..(warmup + iters) {
            reset_to_prompt(&mut gen_a, &mut gen_b);
            let mut ta = gen_a.begin_grouped_turn(&hist_a, exit_opts_a, || false);
            let mut tb = gen_b.begin_grouped_turn(&hist_b, exit_opts_b, || false);
            let mut last_a = Instant::now();
            // Steps 0..3: both active at N=2.
            for _ in 0..3 {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 2);
                let now = Instant::now();
                if iter >= warmup {
                    exit_before_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                }
                last_a = now;
            }
            // Step 3: Peer B hits budget (no feedback); Owner A dispatches immediately (N=1).
            let s_exit = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
            assert_eq!(s_exit.dispatched, 1);
            assert!(tb.is_finished());
            let now = Instant::now();
            if iter >= warmup {
                exit_boundary_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
            }
            last_a = now;
            let _ = tb.into_output().unwrap();

            // Steps 4..9: Owner A finishes alone at N=1.
            for _ in 0..5 {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 1);
                let now = Instant::now();
                if iter >= warmup {
                    exit_after_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                }
                last_a = now;
            }
            let _ = ta.cancel_and_finish();
        }

        // Stall subcase: B pauses for 3 steps mid-turn while A keeps advancing at N=1,
        // then B resumes at N=2.
        let mut stall_before_a_ms = Vec::new();
        let mut stall_onset_a_ms = Vec::new();
        let mut stall_during_a_ms = Vec::new();
        let mut stall_resumed_a_ms = Vec::new();

        for iter in 0..(warmup + iters) {
            reset_to_prompt(&mut gen_a, &mut gen_b);
            let mut ta = gen_a.begin_grouped_turn(&hist_a, exit_opts_a, || false);
            let mut tb = gen_b.begin_grouped_turn(&hist_b, exit_opts_a, || false);
            let mut last_a = Instant::now();
            // 2 steps joined (N=2).
            for _ in 0..2 {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 2);
                let now = Instant::now();
                if iter >= warmup {
                    stall_before_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                }
                last_a = now;
            }
            // Peer B stalls: A advances immediately at N=1 for 3 steps.
            for k in 0..3 {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 1);
                let now = Instant::now();
                if iter >= warmup {
                    let dt = now.duration_since(last_a).as_secs_f64() * 1e3;
                    if k == 0 {
                        stall_onset_a_ms.push(dt);
                    } else {
                        stall_during_a_ms.push(dt);
                    }
                }
                last_a = now;
            }
            // Peer B resumes: 2 steps joined again (N=2).
            for _ in 0..2 {
                let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 2);
                let now = Instant::now();
                if iter >= warmup {
                    stall_resumed_a_ms.push(now.duration_since(last_a).as_secs_f64() * 1e3);
                }
                last_a = now;
            }
            let _ = ta.cancel_and_finish();
            let _ = tb.cancel_and_finish();
        }

        println!(
            "GENERATION_GPU_N2_TIMING {}",
            json!({
                "boundary": "Mary Generator boundary on 6-layer synthetic hybrid (not production multi-resident)",
                "allocator": alloc_cfg,
                "trajectories": {
                    "owner_a_emitted_ids": ref_a.emitted_ids,
                    "owner_b_emitted_ids": ref_b.emitted_ids,
                    "distinct": ref_a.emitted_ids != ref_b.emitted_ids,
                },
                "geometry": {
                    "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                    "experts": moe::EXPERTS,
                    "top_k": moe::TOP_K,
                    "vocab_size": config.vocab_size,
                    "capacity": limits.capacity,
                },
                "both_ready": both_ready_orders,
                "late_arrival_prefill": {
                    "iterations": iters,
                    "owner_a_before_arrival_n1_ms": summarize_ms(&before_arrival_a_ms),
                    "peer_b_prefill_shared_stream_ms": summarize_ms(&peer_prefill_ms),
                    "owner_a_across_peer_prefill_ms": summarize_ms(&across_peer_prefill_a_ms),
                    "owner_a_joined_n2_ms": summarize_ms(&joined_n2_a_ms),
                    "owner_b_joined_n2_ms": summarize_ms(&joined_n2_b_ms),
                },
                "peer_early_exit": {
                    "iterations": iters,
                    "owner_a_before_exit_n2_ms": summarize_ms(&exit_before_a_ms),
                    "owner_a_across_exit_boundary_n1_ms": summarize_ms(&exit_boundary_a_ms),
                    "owner_a_after_exit_n1_ms": summarize_ms(&exit_after_a_ms),
                },
                "peer_stall_resume": {
                    "iterations": iters,
                    "owner_a_before_stall_n2_ms": summarize_ms(&stall_before_a_ms),
                    "owner_a_across_stall_onset_n1_ms": summarize_ms(&stall_onset_a_ms),
                    "owner_a_during_stall_n1_ms": summarize_ms(&stall_during_a_ms),
                    "owner_a_after_resume_n2_ms": summarize_ms(&stall_resumed_a_ms),
                },
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    /// Build a deterministic multi-word prompt of approximately `approx_chars`
    /// ASCII bytes (byte-level tokenizer produces ~1 token/byte plus chat template).
    fn long_user_prompt(tag: &str, approx_chars: usize) -> String {
        let mut s = format!("{tag} diagnostic payload:");
        let words = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
            "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu",
        ];
        let mut idx = 0usize;
        while s.len() < approx_chars {
            s.push(' ');
            s.push_str(words[(idx * 7 + tag.len()) % words.len()]);
            idx += 1;
        }
        s.truncate(approx_chars);
        s
    }

    fn run_standalone_chunked<S: BlobStoreGet>(
        generator: &mut Generator<S>,
        history: &History,
        options: TurnOptions,
        chunk_size: usize,
    ) -> (TurnOutput, Vec<usize>) {
        let mut chunk_sizes = Vec::new();
        let mut turn = generator.begin_grouped_turn_chunked(history, options, chunk_size, || false);
        while turn.is_prefilling() {
            match turn.step_prefill_chunk(|| false) {
                PrefillChunkOutcome::Progressed {
                    committed_tokens, ..
                } => {
                    chunk_sizes.push(committed_tokens);
                    assert_eq!(turn.session().status(), Status::Ready);
                }
                PrefillChunkOutcome::ReadyForDecode { committed_tokens } => {
                    if committed_tokens > 0 {
                        chunk_sizes.push(committed_tokens);
                    }
                    assert!(turn.session().last_logits().is_some());
                }
                PrefillChunkOutcome::Finished => break,
            }
        }
        while !turn.is_finished() {
            step_grouped(&mut [turn.as_step()], |_| false).unwrap();
        }
        (turn.into_output().unwrap(), chunk_sizes)
    }

    fn assert_close_logits(label: &str, actual: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(actual.len(), reference.len(), "{label}: logits len");
        let mut max_diff = 0.0f32;
        for (&a, &b) in actual.iter().zip(reference) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d <= 0.02 + 0.02 * b.abs(),
                "{label}: logit drift {d} exceeds tolerance (actual={a}, ref={b})"
            );
        }
        max_diff
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_chunked_prefill_parity_seals_and_interleaving() {
        let HybridModelFixture {
            model,
            limits,
            config,
        } = build_hybrid_generator_model(640);

        let hist_a = text_history(
            "Owner A active decoder",
            "Keep decoding alpha sequence steadily while peer B prefills.",
        );
        // Uneven prompt < MAX_CHUNK (~170 tokens, not divisible by 48).
        let hist_b_short =
            text_history("Owner B short uneven", &long_user_prompt("beta-short", 130));
        // Uneven prompt > MAX_CHUNK (~310 tokens, straddling MAX_CHUNK = 256).
        let hist_b_long = text_history(
            "Owner B long straddling",
            &long_user_prompt("beta-long", 275),
        );

        let opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 10,
        };
        let opts_b = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };

        // Independent serial Generator::turn references.
        let mut ser_a = make_generator(&model, limits);
        let mut ser_b_short = make_generator(&model, limits);
        let mut ser_b_long = make_generator(&model, limits);
        let base_a = ser_a.turn(&hist_a, opts_a, || false);
        let base_b_short = ser_b_short.turn(&hist_b_short, opts_b, || false);
        let base_b_long = ser_b_long.turn(&hist_b_long, opts_b, || false);
        assert_eq!(base_a.emitted_ids.len(), opts_a.max_new_tokens);
        assert_eq!(base_b_short.emitted_ids.len(), opts_b.max_new_tokens);
        assert_eq!(base_b_long.emitted_ids.len(), opts_b.max_new_tokens);
        assert_ne!(
            &base_a.emitted_ids[..opts_b.max_new_tokens],
            base_b_short.emitted_ids.as_slice(),
            "Owner A and B_short must have distinct trajectories"
        );
        assert_ne!(
            &base_a.emitted_ids[..opts_b.max_new_tokens],
            base_b_long.emitted_ids.as_slice(),
            "Owner A and B_long must have distinct trajectories"
        );

        let prompt_b_short_len = ser_b_short
            .preflight(&hist_b_short, opts_b)
            .unwrap()
            .prompt()
            .token_ids
            .len();
        let prompt_b_long_len = ser_b_long
            .preflight(&hist_b_long, opts_b)
            .unwrap()
            .prompt()
            .token_ids
            .len();
        assert!(
            prompt_b_short_len < MAX_CHUNK && prompt_b_short_len % 48 != 0,
            "expected uneven short prompt < MAX_CHUNK, got {prompt_b_short_len}"
        );
        assert!(
            prompt_b_long_len > MAX_CHUNK && prompt_b_long_len % 64 != 0,
            "expected uneven long prompt > MAX_CHUNK, got {prompt_b_long_len}"
        );

        let mut case_reports = Vec::new();
        for (case_name, hist_b, base_b, ser_b, chunk_size) in [
            (
                "short_chunk48",
                &hist_b_short,
                &base_b_short,
                &ser_b_short,
                48usize,
            ),
            (
                "long_straddle_chunk64",
                &hist_b_long,
                &base_b_long,
                &ser_b_long,
                64usize,
            ),
            (
                "long_straddle_chunk256",
                &hist_b_long,
                &base_b_long,
                &ser_b_long,
                256usize,
            ),
        ] {
            // (a) Standalone chunked prefill on B.
            let mut gen_standalone = make_generator(&model, limits);
            let (out_standalone, standalone_chunks) =
                run_standalone_chunked(&mut gen_standalone, hist_b, opts_b, chunk_size);
            let diff_standalone_vs_serial = assert_close_logits(
                &format!("{case_name}_standalone_vs_serial"),
                gen_standalone.session().last_logits().unwrap().values,
                ser_b.session().last_logits().unwrap().values,
            );
            let standalone_state_eq_serial =
                state_bytes(gen_standalone.session()) == state_bytes(ser_b.session());
            assert_eq!(
                out_standalone.emitted_ids, base_b.emitted_ids,
                "{case_name}: standalone chunked emitted_ids vs serial"
            );

            // (b) Interleaved: A actively decodes N=1 while B prefills in chunks,
            //     then B seamlessly joins A in N=2 grouped decode.
            let mut ga = make_generator(&model, limits);
            let mut gb = make_generator(&model, limits);
            let mut interleave_chunks = Vec::new();
            let mut interleave_dispatches = Vec::new();
            let mut nonfinal_logits_skipped = 0usize;
            let (out_a, out_b) = {
                let mut ta = ga.begin_grouped_turn(&hist_a, opts_a, || false);
                // 2 decode steps of A before B arrives.
                for _ in 0..2 {
                    let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                    interleave_dispatches.push(s.dispatched);
                }
                let mut tb = gb.begin_grouped_turn_chunked(hist_b, opts_b, chunk_size, || false);
                assert!(tb.is_prefilling());
                while tb.is_prefilling() {
                    match tb.step_prefill_chunk(|| false) {
                        PrefillChunkOutcome::Progressed {
                            committed_tokens, ..
                        } => {
                            interleave_chunks.push(committed_tokens);
                            assert_eq!(tb.session().status(), Status::Ready);
                            assert!(
                                tb.session().last_logits().is_none(),
                                "{case_name}: non-final chunk should skip lm_head"
                            );
                            nonfinal_logits_skipped += 1;
                            if !ta.is_finished() {
                                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                                interleave_dispatches.push(s.dispatched);
                            }
                        }
                        PrefillChunkOutcome::ReadyForDecode { committed_tokens } => {
                            interleave_chunks.push(committed_tokens);
                            assert!(tb.session().last_logits().is_some());
                        }
                        PrefillChunkOutcome::Finished => {
                            panic!("{case_name}: unexpected finish during prefill");
                        }
                    }
                }
                // Seamless N=2 join until both finish.
                while !ta.is_finished() || !tb.is_finished() {
                    let s = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                    interleave_dispatches.push(s.dispatched);
                }
                (ta.into_output().unwrap(), tb.into_output().unwrap())
            };

            // Owner A matches serial bit-identically (max_abs_diff == 0.0, state bytes equal).
            let diff_a = assert_exact_turn_parity(
                &format!("{case_name}_owner_a"),
                &out_a,
                &base_a,
                &ga,
                &ser_a,
            );
            // Interleaved B matches standalone chunked B bit-identically!
            let diff_b_vs_standalone = assert_exact_turn_parity(
                &format!("{case_name}_b_interleaved_vs_standalone"),
                &out_b,
                &out_standalone,
                &gb,
                &gen_standalone,
            );
            // Interleaved B vs serial Generator::turn.
            let diff_b_vs_serial = assert_close_logits(
                &format!("{case_name}_b_interleaved_vs_serial"),
                gb.session().last_logits().unwrap().values,
                ser_b.session().last_logits().unwrap().values,
            );
            let b_state_eq_serial = state_bytes(gb.session()) == state_bytes(ser_b.session());
            assert_eq!(out_b.emitted_ids, base_b.emitted_ids);
            assert_eq!(interleave_chunks, standalone_chunks);
            assert!(
                interleave_dispatches.contains(&2),
                "{case_name}: B must join A in N=2 grouped decode"
            );

            case_reports.push(json!({
                "case": case_name,
                "chunk_size": chunk_size,
                "chunks": interleave_chunks,
                "nonfinal_logits_skipped": nonfinal_logits_skipped,
                "dispatches": interleave_dispatches,
                "owner_a_max_abs_diff_vs_serial": diff_a,
                "owner_a_state_bytes_equal": true,
                "owner_b_max_abs_diff_interleaved_vs_standalone": diff_b_vs_standalone,
                "owner_b_state_bytes_equal_interleaved_vs_standalone": true,
                "owner_b_max_abs_diff_standalone_vs_serial": diff_standalone_vs_serial,
                "owner_b_max_abs_diff_interleaved_vs_serial": diff_b_vs_serial,
                "owner_b_emitted_equal_vs_serial": out_b.emitted_ids == base_b.emitted_ids,
                "owner_b_state_bytes_equal_vs_serial": b_state_eq_serial,
                "standalone_state_bytes_equal_vs_serial": standalone_state_eq_serial,
            }));
        }

        // (c) Pending seals straddled by chunk_size: seals [50, 110] with chunk_size = 64
        //     (chunk 1 clamps to 50 -> seals Prefix(50) with logits; chunk 2 clamps to 60 ->
        //      seals Prefix(110) with logits; chunk 3 takes remainder) AND [100] with chunk_size = 64
        //     (chunk 1 = 64 skips logits; chunk 2 clamps to 36 -> seals Prefix(100) with logits).
        let short_ids = ser_b_short
            .preflight(&hist_b_short, opts_b)
            .unwrap()
            .prompt()
            .token_ids
            .clone();
        let seal_cases = [(vec![50usize, 110], 64usize), (vec![100usize], 64usize)];
        let mut seal_reports = Vec::new();
        for (seals, chunk_size) in seal_cases {
            let last_seal = *seals.last().unwrap();
            let seeded_sess = Session::from_device_model_seeds(
                model.clone(),
                limits,
                &short_ids[..last_seal],
                &seals,
            )
            .unwrap();
            let mut gb_seed = Generator::new_with_tools(seeded_sess, Tools::exec_only()).unwrap();
            let mut ga_seed = make_generator(&model, limits);

            let mut seal_chunks = Vec::new();
            let mut observed_saved_counts = Vec::new();
            let mut observed_has_logits = Vec::new();
            let (out_a_s, out_b_s) = {
                let mut ta = ga_seed.begin_grouped_turn(&hist_a, opts_a, || false);
                let mut tb =
                    gb_seed.begin_grouped_turn_chunked(&hist_b_short, opts_b, chunk_size, || false);
                while tb.is_prefilling() {
                    match tb.step_prefill_chunk(|| false) {
                        PrefillChunkOutcome::Progressed {
                            committed_tokens, ..
                        } => {
                            seal_chunks.push(committed_tokens);
                            observed_saved_counts.push(tb.session().saved_prefixes().len());
                            observed_has_logits.push(tb.session().last_logits().is_some());
                            if !ta.is_finished() {
                                step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                            }
                        }
                        PrefillChunkOutcome::ReadyForDecode { committed_tokens } => {
                            seal_chunks.push(committed_tokens);
                            observed_saved_counts.push(tb.session().saved_prefixes().len());
                            observed_has_logits.push(tb.session().last_logits().is_some());
                        }
                        PrefillChunkOutcome::Finished => {
                            panic!("unexpected finish during seeded chunked prefill");
                        }
                    }
                }
                while !ta.is_finished() || !tb.is_finished() {
                    step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                }
                (ta.into_output().unwrap(), tb.into_output().unwrap())
            };
            assert_exact_turn_parity("seeded_owner_a", &out_a_s, &base_a, &ga_seed, &ser_a);
            assert_eq!(out_b_s.emitted_ids, base_b_short.emitted_ids);
            assert_eq!(gb_seed.session().saved_prefixes().len(), seals.len());
            let seal_diff = assert_close_logits(
                "seeded_owner_b_vs_serial",
                gb_seed.session().last_logits().unwrap().values,
                ser_b_short.session().last_logits().unwrap().values,
            );
            seal_reports.push(json!({
                "seals": seals,
                "chunk_size": chunk_size,
                "chunks": seal_chunks,
                "saved_prefix_counts_after_chunk": observed_saved_counts,
                "has_logits_after_chunk": observed_has_logits,
                "emitted_equal_vs_serial": out_b_s.emitted_ids == base_b_short.emitted_ids,
                "max_abs_diff_vs_serial": seal_diff,
            }));
        }

        println!(
            "GENERATION_GPU_CHUNKED_PARITY {}",
            json!({
                "geometry": {
                    "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                    "experts": moe::EXPERTS,
                    "top_k": moe::TOP_K,
                    "vocab_size": config.vocab_size,
                    "capacity": limits.capacity,
                },
                "prompt_lengths": {
                    "short": prompt_b_short_len,
                    "long": prompt_b_long_len,
                },
                "cases": case_reports,
                "pending_seals": seal_reports,
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_chunked_prefill_cancel_at_yield_and_followup() {
        let HybridModelFixture { model, limits, .. } = build_hybrid_generator_model(512);

        let hist_a = text_history("Owner A cancel test", "Steady active decode stream alpha.");
        let hist_b = text_history("Owner B cancel test", &long_user_prompt("beta-cancel", 160));
        let hist_b_other = text_history(
            "Owner B fresh prompt",
            "Completely different follow-up prompt after cancel.",
        );
        let opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 8,
        };
        let opts_b = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };

        let mut ser_a = make_generator(&model, limits);
        let mut ser_b = make_generator(&model, limits);
        let mut ser_b_other = make_generator(&model, limits);
        let base_a = ser_a.turn(&hist_a, opts_a, || false);
        let base_b = ser_b.turn(&hist_b, opts_b, || false);
        let base_b_other = ser_b_other.turn(&hist_b_other, opts_b, || false);

        // 1. Cancel B via step_prefill_chunk(|| true) after 2 chunks (96 tokens) while A decodes.
        let mut ga1 = make_generator(&model, limits);
        let mut gb1 = make_generator(&model, limits);
        let (out_a1, out_b1_cancel) = {
            let mut ta = ga1.begin_grouped_turn(&hist_a, opts_a, || false);
            step_grouped(&mut [ta.as_step()], |_| false).unwrap();

            let mut tb = gb1.begin_grouped_turn_chunked(&hist_b, opts_b, 48, || false);
            for _ in 0..2 {
                assert!(matches!(
                    tb.step_prefill_chunk(|| false),
                    PrefillChunkOutcome::Progressed {
                        committed_tokens: 48,
                        ..
                    }
                ));
                assert_eq!(tb.session().status(), Status::Ready);
                assert!(tb.session().last_logits().is_none());
                step_grouped(&mut [ta.as_step()], |_| false).unwrap();
            }
            assert_eq!(
                tb.step_prefill_chunk(|| true),
                PrefillChunkOutcome::Finished
            );
            let out_b = tb.into_output().unwrap();
            while !ta.is_finished() {
                step_grouped(&mut [ta.as_step()], |_| false).unwrap();
            }
            (ta.into_output().unwrap(), out_b)
        };
        assert_exact_turn_parity("cancel_yield_owner_a", &out_a1, &base_a, &ga1, &ser_a);
        assert_eq!(out_b1_cancel.completion.stop, StopReason::Cancelled);
        assert_eq!(out_b1_cancel.session_status, Status::Ready);
        assert_eq!(out_b1_cancel.committed_tokens, 96);
        assert!(out_b1_cancel.emitted_ids.is_empty());
        assert_eq!(gb1.session().committed_ids().len(), 96);
        assert!(gb1.session().last_logits().is_none());
        assert!(Session::from_device_model(model.clone(), limits).is_ok());

        // Exact-length match on logit-less prefix must NOT falsely advertise reuse,
        // while strictly longer full prompt DOES reuse the 96 committed tokens!
        let partial_copy = gb1.session().committed_ids().to_vec();
        let full_b_ids = gb1
            .preflight(&hist_b, opts_b)
            .unwrap()
            .prompt()
            .token_ids
            .clone();
        assert!(!gb1.session().can_reuse_prefix(&partial_copy));
        assert!(gb1.session().can_reuse_prefix(&full_b_ids));

        // Follow-up turn on B with the SAME prompt via ordinary Generator::turn reuses 0..96!
        let out_b1_resume = gb1.turn(&hist_b, opts_b, || false);
        assert_eq!(out_b1_resume.emitted_ids, base_b.emitted_ids);
        assert_eq!(out_b1_resume.session_status, Status::Ready);
        let resume_diff = assert_close_logits(
            "cancel_followup_resume_vs_serial",
            gb1.session().last_logits().unwrap().values,
            ser_b.session().last_logits().unwrap().values,
        );

        // 2. Cancel B via cancel_and_finish() at a yield point, then run a DIFFERENT prompt.
        let mut ga2 = make_generator(&model, limits);
        let mut gb2 = make_generator(&model, limits);
        let (out_a2, out_b2_cancel) = {
            let mut ta = ga2.begin_grouped_turn(&hist_a, opts_a, || false);
            let mut tb = gb2.begin_grouped_turn_chunked(&hist_b, opts_b, 48, || false);
            assert!(matches!(
                tb.step_prefill_chunk(|| false),
                PrefillChunkOutcome::Progressed {
                    committed_tokens: 48,
                    ..
                }
            ));
            step_grouped(&mut [ta.as_step()], |_| false).unwrap();
            let out_b = tb.cancel_and_finish();
            while !ta.is_finished() {
                step_grouped(&mut [ta.as_step()], |_| false).unwrap();
            }
            (ta.into_output().unwrap(), out_b)
        };
        assert_exact_turn_parity("cancel_finish_owner_a", &out_a2, &base_a, &ga2, &ser_a);
        assert_eq!(out_b2_cancel.completion.stop, StopReason::Cancelled);
        assert_eq!(out_b2_cancel.session_status, Status::Ready);
        assert_eq!(out_b2_cancel.committed_tokens, 48);

        let out_b2_other = gb2.turn(&hist_b_other, opts_b, || false);
        assert_exact_turn_parity(
            "cancel_followup_different_prompt",
            &out_b2_other,
            &base_b_other,
            &gb2,
            &ser_b_other,
        );

        // 3. Ordinary uninterrupted begin_grouped_turn regression on the same model.
        let mut ga3 = make_generator(&model, limits);
        let mut gb3 = make_generator(&model, limits);
        let outs_uninterrupted = turn_grouped(
            &mut [
                GroupedTurnRequest {
                    generator: &mut ga3,
                    history: &hist_a,
                    options: opts_a,
                },
                GroupedTurnRequest {
                    generator: &mut gb3,
                    history: &hist_b,
                    options: opts_b,
                },
            ],
            |_| false,
        )
        .unwrap();
        assert_exact_turn_parity(
            "uninterrupted_regression_a",
            &outs_uninterrupted[0],
            &base_a,
            &ga3,
            &ser_a,
        );
        assert_exact_turn_parity(
            "uninterrupted_regression_b",
            &outs_uninterrupted[1],
            &base_b,
            &gb3,
            &ser_b,
        );

        println!(
            "GENERATION_GPU_CHUNKED_CANCEL {}",
            json!({
                "cancel_via_predicate_committed": out_b1_cancel.committed_tokens,
                "cancel_via_predicate_status": format!("{:?}", out_b1_cancel.session_status),
                "followup_same_prompt_reused_prefix": true,
                "followup_same_prompt_max_abs_diff": resume_diff,
                "cancel_via_finish_committed": out_b2_cancel.committed_tokens,
                "followup_different_prompt_exact_parity": true,
                "owner_a_exact_parity_both_cases": true,
                "ordinary_uninterrupted_regression_exact_parity": true,
                "device_model_healthy": true,
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "requires GB10/SM121 CUDA GPU"]
    fn generation_gpu_chunked_prefill_interleaved_timing() {
        let HybridModelFixture {
            model,
            limits,
            config,
        } = build_hybrid_generator_model(768);
        let alloc_cfg =
            std::env::var("CUBECL_MEMORY_CONFIG").unwrap_or_else(|_| "default".to_string());

        let hist_a = text_history(
            "Timing Active Owner A",
            "Decode a continuous alpha sequence across peer B late arrival.",
        );
        // ~512-token prompt for late-arriving Peer B so chunk sizes 32, 64, 128, 256
        // execute 16, 8, 4, and 2 chunks cleanly.
        let hist_b = text_history(
            "Timing Late Peer B",
            &long_user_prompt("beta-512-timing", 475),
        );

        let gen_a = 28usize;
        let gen_b = 8usize;
        let pre_steps_a = 3usize;
        let opts_a = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: gen_a,
        };
        let opts_b = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: gen_b,
        };
        let pre_opts = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 1,
        };

        let mut gen_owner_a = make_generator(&model, limits);
        let mut gen_owner_b = make_generator(&model, limits);

        let prompt_a_len = gen_owner_a
            .preflight(&hist_a, opts_a)
            .unwrap()
            .prompt()
            .token_ids
            .len();
        let prompt_b_len = gen_owner_b
            .preflight(&hist_b, opts_b)
            .unwrap()
            .prompt()
            .token_ids
            .len();
        assert!(
            prompt_b_len >= 500 && prompt_b_len <= 540,
            "expected ~512-token peer B prompt, got {prompt_b_len}"
        );

        // Reference trajectories (must be distinct and hit full token budgets).
        let ref_a = gen_owner_a.turn(&hist_a, opts_a, || false);
        let ref_b = gen_owner_b.turn(&hist_b, opts_b, || false);
        assert_eq!(ref_a.emitted_ids.len(), gen_a);
        assert_eq!(ref_b.emitted_ids.len(), gen_b);
        assert_ne!(
            &ref_a.emitted_ids[..gen_b],
            ref_b.emitted_ids.as_slice(),
            "timing owners A and B must have distinct trajectories"
        );

        let reset_a_ready_b_cold = |ga: &mut Generator<_>, gb: &mut Generator<_>| {
            ga.session_mut().reset().unwrap();
            gb.session_mut().reset().unwrap();
            let _ = ga.turn(&hist_a, pre_opts, || false);
        };

        struct RunSample {
            a_all_gaps_ms: Vec<f64>,
            a_max_gap_ms: f64,
            a_p95_gap_ms: f64,
            b_ttft_ms: f64,
            pair_wall_ms: f64,
            pair_tok_per_s: f64,
            chunks: usize,
        }

        let run_arm = |ga: &mut Generator<_>,
                       gb: &mut Generator<_>,
                       chunk_size: Option<usize>|
         -> RunSample {
            reset_a_ready_b_cold(ga, gb);
            let pair_t0 = Instant::now();
            let mut ta = ga.begin_grouped_turn(&hist_a, opts_a, || false);
            let mut a_emit_ts = Vec::with_capacity(gen_a);

            // Owner A decodes `pre_steps_a` tokens alone before Peer B arrives.
            for _ in 0..pre_steps_a {
                let s = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                assert_eq!(s.dispatched, 1);
                a_emit_ts.push(Instant::now());
            }

            // Peer B arrives now.
            let b_arrive_t = Instant::now();
            let mut chunks = 0usize;
            let mut tb = match chunk_size {
                None => {
                    chunks = 1;
                    gb.begin_grouped_turn(&hist_b, opts_b, || false)
                }
                Some(cs) => {
                    let mut tb = gb.begin_grouped_turn_chunked(&hist_b, opts_b, cs, || false);
                    while tb.is_prefilling() {
                        match tb.step_prefill_chunk(|| false) {
                            PrefillChunkOutcome::Progressed { .. } => {
                                chunks += 1;
                                // Interleave one N=1 decode step for active Owner A!
                                if !ta.is_finished() {
                                    let _ = step_grouped(&mut [ta.as_step()], |_| false).unwrap();
                                    a_emit_ts.push(Instant::now());
                                }
                            }
                            PrefillChunkOutcome::ReadyForDecode { .. } => {
                                chunks += 1;
                            }
                            PrefillChunkOutcome::Finished => {
                                panic!("unexpected finish during timing prefill");
                            }
                        }
                    }
                    tb
                }
            };

            let mut b_first_tok_t: Option<Instant> = None;
            while !ta.is_finished() || !tb.is_finished() {
                let a_before = ta.emitted_ids().len();
                let b_before = tb.emitted_ids().len();
                let _ = step_grouped(&mut [ta.as_step(), tb.as_step()], |_| false).unwrap();
                let now = Instant::now();
                if ta.emitted_ids().len() > a_before {
                    a_emit_ts.push(now);
                }
                if b_first_tok_t.is_none() && tb.emitted_ids().len() > b_before {
                    b_first_tok_t = Some(now);
                }
            }
            let pair_wall_ms = pair_t0.elapsed().as_secs_f64() * 1e3;
            let oa = ta.into_output().unwrap();
            let ob = tb.into_output().unwrap();
            assert_eq!(oa.emitted_ids, ref_a.emitted_ids);
            assert_eq!(ob.emitted_ids, ref_b.emitted_ids);
            assert_eq!(a_emit_ts.len(), gen_a);

            let mut gaps = Vec::with_capacity(gen_a - 1);
            for w in a_emit_ts.windows(2) {
                gaps.push(w[1].duration_since(w[0]).as_secs_f64() * 1e3);
            }
            let mut sorted_gaps = gaps.clone();
            sorted_gaps.sort_by(|a, b| a.total_cmp(b));
            let n = sorted_gaps.len();
            let p95_idx = ((n as f64) * 0.95).ceil() as usize;
            let a_p95_gap_ms = sorted_gaps[p95_idx.saturating_sub(1).min(n - 1)];
            let a_max_gap_ms = sorted_gaps[n - 1];
            let b_ttft_ms = b_first_tok_t
                .expect("B emitted first token")
                .duration_since(b_arrive_t)
                .as_secs_f64()
                * 1e3;
            let pair_tok_per_s = ((gen_a + gen_b) as f64) * 1000.0 / pair_wall_ms;

            RunSample {
                a_all_gaps_ms: gaps,
                a_max_gap_ms,
                a_p95_gap_ms,
                b_ttft_ms,
                pair_wall_ms,
                pair_tok_per_s,
                chunks,
            }
        };

        let arms_forward: [(&str, Option<usize>); 5] = [
            ("sync_baseline", None),
            ("chunk_256", Some(256)),
            ("chunk_128", Some(128)),
            ("chunk_64", Some(64)),
            ("chunk_32", Some(32)),
        ];
        let arms_reverse: [(&str, Option<usize>); 5] = [
            ("chunk_32", Some(32)),
            ("chunk_64", Some(64)),
            ("chunk_128", Some(128)),
            ("chunk_256", Some(256)),
            ("sync_baseline", None),
        ];

        let warmup = 2usize;
        let iters = 8usize;
        for _ in 0..warmup {
            for &(_, cs) in &arms_forward {
                let _ = run_arm(&mut gen_owner_a, &mut gen_owner_b, cs);
            }
        }

        let mut order_reports = Vec::new();
        for (order_name, schedule) in [
            ("sync_to_small", &arms_forward),
            ("small_to_sync", &arms_reverse),
        ] {
            let mut per_arm: Vec<(&str, Option<usize>, Vec<RunSample>)> = schedule
                .iter()
                .map(|&(name, cs)| (name, cs, Vec::with_capacity(iters)))
                .collect();
            for _ in 0..iters {
                for (_, cs, samples) in &mut per_arm {
                    samples.push(run_arm(&mut gen_owner_a, &mut gen_owner_b, *cs));
                }
            }
            let mut arm_json = Vec::new();
            for (name, cs, samples) in per_arm {
                let all_gaps: Vec<f64> = samples
                    .iter()
                    .flat_map(|s| s.a_all_gaps_ms.iter().copied())
                    .collect();
                let max_gaps: Vec<f64> = samples.iter().map(|s| s.a_max_gap_ms).collect();
                let p95_gaps: Vec<f64> = samples.iter().map(|s| s.a_p95_gap_ms).collect();
                let ttfts: Vec<f64> = samples.iter().map(|s| s.b_ttft_ms).collect();
                let walls: Vec<f64> = samples.iter().map(|s| s.pair_wall_ms).collect();
                let tps: Vec<f64> = samples.iter().map(|s| s.pair_tok_per_s).collect();
                let chunks = samples[0].chunks;
                arm_json.push(json!({
                    "arm": name,
                    "chunk_size": cs,
                    "prefill_chunks": chunks,
                    "owner_a_inter_token_gap_all_ms": summarize_ms(&all_gaps),
                    "owner_a_per_iter_max_gap_ms": summarize_ms(&max_gaps),
                    "owner_a_per_iter_p95_gap_ms": summarize_ms(&p95_gaps),
                    "peer_b_ttft_ms": summarize_ms(&ttfts),
                    "pair_wall_ms": summarize_ms(&walls),
                    "pair_decode_tok_per_s": summarize_ms(&tps),
                }));
            }
            order_reports.push(json!({
                "order": order_name,
                "iterations": iters,
                "arms": arm_json,
            }));
        }

        println!(
            "GENERATION_GPU_CHUNKED_TIMING {}",
            json!({
                "boundary": "Mary Generator chunked prefill + grouped decode on 6-layer synthetic hybrid",
                "allocator": alloc_cfg,
                "geometry": {
                    "layers": ["Mamba", "Moe", "Attention", "Mamba", "Moe", "Attention"],
                    "experts": moe::EXPERTS,
                    "top_k": moe::TOP_K,
                    "vocab_size": config.vocab_size,
                    "capacity": limits.capacity,
                },
                "workload": {
                    "prompt_a_tokens": prompt_a_len,
                    "prompt_b_tokens": prompt_b_len,
                    "gen_a_tokens": gen_a,
                    "gen_b_tokens": gen_b,
                    "pre_arrival_steps_a": pre_steps_a,
                    "distinct_trajectories": true,
                    "owner_a_emitted_ids": ref_a.emitted_ids,
                    "owner_b_emitted_ids": ref_b.emitted_ids,
                },
                "orders": order_reports,
                "mem_available_bytes": meminfo_kib("MemAvailable") * 1024,
            })
        );
    }

    #[test]
    #[ignore = "GB10 CUDA GPU verification: lifetime-free in-place Generator crossing turns and guards"]
    fn grouped_gpu_inplace_generator_crossing_turns_and_guards() {
        let fixture = build_hybrid_generator_model(2048);
        let opts_short = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 4,
        };
        let opts_long = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 10,
        };
        let hist_a1 = History {
            system: "resident alpha".into(),
            rendered_system: None,
            messages: vec![Message::User("alpha turn one prompt".into())],
        };
        let hist_a2 = History {
            system: "resident alpha".into(),
            rendered_system: None,
            messages: vec![
                Message::User("alpha turn one prompt".into()),
                Message::Assistant {
                    reasoning: String::new(),
                    answer: "alpha reply one".into(),
                    tool_calls: Vec::new(),
                },
                Message::User("alpha turn two follow up".into()),
            ],
        };
        let hist_b1 = History {
            system: "resident beta".into(),
            rendered_system: None,
            messages: vec![Message::User("beta long prompt ".repeat(40))],
        };

        // Serial reference on independent sessions over the same model.
        let mut ref_gen_a = Generator::new(
            Session::from_device_model(fixture.model.clone(), fixture.limits).unwrap(),
        )
        .unwrap();
        let ref_a1 = ref_gen_a.turn(&hist_a1, opts_short, || false);
        let ref_a2 = ref_gen_a.turn(&hist_a2, opts_short, || false);
        let mut ref_gen_b = Generator::new(
            Session::from_device_model(fixture.model.clone(), fixture.limits).unwrap(),
        )
        .unwrap();
        let ref_b1 = ref_gen_b.turn(&hist_b1, opts_long, || false);
        assert_ne!(ref_a1.emitted_ids, ref_b1.emitted_ids);
        assert_ne!(ref_a1.emitted_ids, ref_a2.emitted_ids);

        // Live Vec<Generator> exercising dynamic late arrival, active-turn guards,
        // crossing non-LIFO turn lifetimes, and clean cancellation.
        let mut gens = vec![
            Generator::new(
                Session::from_device_model(fixture.model.clone(), fixture.limits).unwrap(),
            )
            .unwrap(),
        ];
        assert!(!gens[0].has_active_grouped_turn());
        assert!(gens[0].as_grouped_step().is_none());

        gens[0]
            .start_grouped_turn_chunked(&hist_a1, opts_short, 256, || false)
            .unwrap();
        assert!(gens[0].has_active_grouped_turn());
        assert!(gens[0].is_grouped_turn_prefilling());
        assert!(gens[0].as_grouped_step().is_none());

        // Guard checks while A1 is active: all conflicting entrypoints reject unchanged.
        assert!(
            gens[0]
                .start_grouped_turn_chunked(&hist_a2, opts_short, 256, || false)
                .is_err()
        );
        assert!(matches!(
            gens[0].prepare_history_replacement(&hist_a2, opts_short),
            ReplacementOutcome::RejectedUnchanged { .. }
        ));
        assert!(matches!(
            gens[0].turn(&hist_a2, opts_short, || false).completion.stop,
            StopReason::Error(_)
        ));
        assert!(matches!(
            gens[0]
                .begin_grouped_turn(&hist_a2, opts_short, || false)
                .into_output()
                .unwrap()
                .completion
                .stop,
            StopReason::Error(_)
        ));
        // A1 remained completely intact after all rejected calls.
        assert!(gens[0].is_grouped_turn_prefilling());

        while gens[0].is_grouped_turn_prefilling() {
            gens[0].step_grouped_prefill_chunk(|| false);
        }
        assert!(gens[0].is_grouped_turn_ready_to_decode());

        // Step A1 once, then dynamically append Resident B to `gens` while A1 is mid-decode.
        {
            let mut steps: Vec<_> = gens
                .iter_mut()
                .filter_map(Generator::as_grouped_step)
                .collect();
            assert_eq!(steps.len(), 1);
            step_grouped(&mut steps, |_| false).unwrap();
        }
        gens.push(
            Generator::new(
                Session::from_device_model(fixture.model.clone(), fixture.limits).unwrap(),
            )
            .unwrap(),
        );
        gens[1]
            .start_grouped_turn_chunked(&hist_b1, opts_long, 256, || false)
            .unwrap();
        assert!(gens[1].is_grouped_turn_prefilling());

        // Interleave B1's prefill chunks with A1's decode, then start A2 while B1 is still decoding.
        let mut out_a1 = None;
        let mut out_a2 = None;
        let mut out_b1 = None;
        let mut started_a2 = false;
        let mut n2_dispatches = 0usize;

        while out_a2.is_none() || out_b1.is_none() {
            // Advance at most one prefill chunk per tick, then step all ready turns together.
            if let Some(prefiller) = gens.iter_mut().find(|g| g.is_grouped_turn_prefilling()) {
                prefiller.step_grouped_prefill_chunk(|| false);
            }
            let mut steps: Vec<_> = gens
                .iter_mut()
                .filter_map(Generator::as_grouped_step)
                .collect();
            if !steps.is_empty() {
                let outcome = step_grouped(&mut steps, |_| false).unwrap();
                if outcome.dispatched >= 2 {
                    n2_dispatches += 1;
                }
            }
            if out_a1.is_none() {
                if let Some(out) = gens[0].take_grouped_turn_output() {
                    out_a1 = Some(out);
                    assert!(
                        !gens[1].is_grouped_turn_finished(),
                        "A1 must finish while B1 is still active to exercise crossing lifetimes"
                    );
                    // Start A2 while B1 is STILL decoding.
                    gens[0]
                        .start_grouped_turn_chunked(&hist_a2, opts_short, 256, || false)
                        .unwrap();
                    started_a2 = true;
                }
            } else if started_a2 && out_a2.is_none() {
                if let Some(out) = gens[0].take_grouped_turn_output() {
                    out_a2 = Some(out);
                }
            }
            if out_b1.is_none() {
                if let Some(out) = gens[1].take_grouped_turn_output() {
                    out_b1 = Some(out);
                }
            }
        }

        let out_a1 = out_a1.unwrap();
        let out_a2 = out_a2.unwrap();
        let out_b1 = out_b1.unwrap();
        assert!(n2_dispatches > 0, "must have dispatched grouped N=2 steps");
        assert_eq!(out_a1.emitted_ids, ref_a1.emitted_ids);
        assert_eq!(out_a2.emitted_ids, ref_a2.emitted_ids);
        assert_eq!(out_b1.emitted_ids, ref_b1.emitted_ids);
        assert_eq!(
            out_a1.completion.partial.answer,
            ref_a1.completion.partial.answer
        );
        assert_eq!(
            out_a2.completion.partial.answer,
            ref_a2.completion.partial.answer
        );
        assert_eq!(
            out_b1.completion.partial.answer,
            ref_b1.completion.partial.answer
        );

        // Verify cancel_grouped_turn cleanly cancels an active turn and clears the slot.
        gens[0]
            .start_grouped_turn_chunked(&hist_a1, opts_long, 256, || false)
            .unwrap();
        let cancelled = gens[0].cancel_grouped_turn().unwrap();
        assert_eq!(cancelled.completion.stop, StopReason::Cancelled);
        assert!(!gens[0].has_active_grouped_turn());
        assert_eq!(gens[0].session().status(), Status::Ready);
    }
    #[test]
    #[ignore = "CUDA: paired Generator prefill exact state, seals and completion orders"]
    fn generation_gpu_paired_prefill_exact_state_and_seals() {
        let fixture = build_hybrid_generator_model(2048);
        let options = TurnOptions {
            enable_thinking: false,
            tools_enabled: false,
            max_new_tokens: 6,
        };
        for (a_len, b_len) in [(24, 24), (24, 60), (60, 24)] {
            let histories = [
                text_history("pair", &"alpha ".repeat(a_len)),
                text_history("pair", &"beta! ".repeat(b_len)),
            ];
            let mut serial: Vec<_> = (0..2)
                .map(|_| make_generator(&fixture.model, fixture.limits))
                .collect();
            let prompts: Vec<_> = serial
                .iter()
                .zip(&histories)
                .map(|(g, h)| g.render_prompt(h, options).unwrap().token_ids)
                .collect();
            let seals = [vec![17, 80], vec![29, 96]];
            for (i, g) in serial.iter_mut().enumerate() {
                *g = Generator::new_with_tools(
                    Session::from_device_model_seeds(
                        fixture.model.clone(),
                        fixture.limits,
                        &prompts[i][..seals[i][1]],
                        &seals[i],
                    )
                    .unwrap(),
                    Tools::exec_only(),
                )
                .unwrap();
                g.start_grouped_turn_chunked(&histories[i], options, 64, || false)
                    .unwrap();
            }
            let mut grouped: Vec<_> = (0..2)
                .map(|i| {
                    let mut g = Generator::new_with_tools(
                        Session::from_device_model_seeds(
                            fixture.model.clone(),
                            fixture.limits,
                            &prompts[i][..seals[i][1]],
                            &seals[i],
                        )
                        .unwrap(),
                        Tools::exec_only(),
                    )
                    .unwrap();
                    g.start_grouped_turn_chunked(&histories[i], options, 64, || false)
                        .unwrap();
                    g
                })
                .collect();
            let mut pair_calls = 0;
            while grouped.iter().any(|g| g.is_grouped_turn_prefilling()) {
                let indices: Vec<_> = grouped
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| g.is_grouped_turn_prefilling())
                    .map(|(i, _)| i)
                    .collect();
                let expected: Vec<_> = indices
                    .iter()
                    .map(|&i| serial[i].step_grouped_prefill_chunk(|| false))
                    .collect();
                let mut refs: Vec<_> = grouped
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| indices.contains(i))
                    .map(|(_, g)| g)
                    .collect();
                let actual = step_grouped_prefill(&mut refs, |_| false).unwrap();
                pair_calls += usize::from(actual.dispatched == 2);
                assert_eq!(expected, actual.outcomes);
                for i in 0..2 {
                    assert_eq!(
                        grouped[i].session().committed_ids(),
                        serial[i].session().committed_ids()
                    );
                    assert_eq!(
                        state_bytes(grouped[i].session()),
                        state_bytes(serial[i].session())
                    );
                    assert_eq!(
                        grouped[i].session().saved_prefixes().len(),
                        serial[i].session().saved_prefixes().len()
                    );
                    if let Some(a) = grouped[i].session().last_logits() {
                        assert_eq!(
                            max_abs_diff(
                                a.values,
                                serial[i].session().last_logits().unwrap().values
                            ),
                            0.0
                        );
                    }
                }
            }
            assert!(pair_calls > 0);
            for i in 0..2 {
                let mut a = triblespace::core::blob::MemoryBlobStore::new();
                let mut b = triblespace::core::blob::MemoryBlobStore::new();
                let a = grouped[i]
                    .session()
                    .export_prefix_stack(&mut a, 64)
                    .unwrap();
                let b = serial[i].session().export_prefix_stack(&mut b, 64).unwrap();
                assert_eq!(a.tokens, b.tokens);
                for (x, y) in a.boundaries.iter().zip(&b.boundaries) {
                    assert_eq!(x.position, y.position);
                    assert_eq!(x.last_logits, y.last_logits);
                    use super::super::super::session::PrefixLayer;
                    for (x, y) in x.layers.iter().zip(&y.layers) {
                        match (x, y) {
                            (PrefixLayer::Stateless, PrefixLayer::Stateless) => {}
                            (
                                PrefixLayer::Mamba {
                                    position: a,
                                    conv: b,
                                    recurrent: c,
                                },
                                PrefixLayer::Mamba {
                                    position: x,
                                    conv: y,
                                    recurrent: z,
                                },
                            ) => {
                                assert_eq!(a, x);
                                assert_eq!(b, y);
                                assert_eq!(c, z);
                            }
                            (PrefixLayer::Attention(a), PrefixLayer::Attention(b)) => {
                                assert_eq!(a.len(), b.len());
                                for (a, b) in a.iter().zip(b) {
                                    assert_eq!(a.start, b.start);
                                    assert_eq!(a.rows, b.rows);
                                    assert_eq!(a.keys, b.keys);
                                    assert_eq!(a.values, b.values);
                                }
                            }
                            _ => panic!("checkpoint kind mismatch"),
                        }
                    }
                }
            }
            for gs in [&mut serial, &mut grouped] {
                while gs.iter().any(|g| g.is_grouped_turn_ready_to_decode()) {
                    let mut steps: Vec<_> = gs
                        .iter_mut()
                        .filter_map(Generator::as_grouped_step)
                        .collect();
                    step_grouped(&mut steps, |_| false).unwrap();
                }
            }
            for i in 0..2 {
                let a = grouped[i].take_grouped_turn_output().unwrap();
                let b = serial[i].take_grouped_turn_output().unwrap();
                assert_exact_turn_parity("paired prefill", &a, &b, &grouped[i], &serial[i]);
            }
            println!(
                "PAIRED_GENERATOR_PARITY {}",
                json!({"lengths":[a_len,b_len],"paired_calls":pair_calls,"max_abs_diff":0.0,"state_bytes_equal":true,"sealed_hashes_equal":true})
            );
        }
        // Cancelling one member between chunks leaves the healthy peer on N=1.
        let h = text_history("pair", &"cancel ".repeat(40));
        let mut a = make_generator(&fixture.model, fixture.limits);
        let mut b = make_generator(&fixture.model, fixture.limits);
        for g in [&mut a, &mut b] {
            g.start_grouped_turn_chunked(&h, options, 64, || false)
                .unwrap();
        }
        let out = step_grouped_prefill(&mut [&mut a, &mut b], |i| i == 0).unwrap();
        assert_eq!(out.dispatched, 1);
        assert!(a.session().committed_ids().is_empty());
        assert!(matches!(
            a.take_grouped_turn_output().unwrap().completion.stop,
            StopReason::Cancelled
        ));
        assert_eq!(b.session().committed_ids().len(), 64);
        b.cancel_grouped_turn();
        // Admission rejects arithmetic overflow; turn startup separately rejects
        // a prompt exceeding capacity without sacrificing the healthy peer.
        let mut a = make_generator(&fixture.model, fixture.limits);
        let mut b = make_generator(&fixture.model, fixture.limits);
        assert!(
            a.preflight(
                &h,
                TurnOptions {
                    max_new_tokens: usize::MAX,
                    ..options
                }
            )
            .is_err()
        );
        let oversized = text_history("pair", &"x".repeat(4096));
        a.start_grouped_turn_chunked(&oversized, options, 64, || false)
            .unwrap();
        b.start_grouped_turn_chunked(&h, options, 64, || false)
            .unwrap();
        let out = step_grouped_prefill(&mut [&mut a, &mut b], |_| false).unwrap();
        assert_eq!(out.dispatched, 1);
        assert!(matches!(
            a.take_grouped_turn_output().unwrap().completion.stop,
            StopReason::Error(_)
        ));
        assert_eq!(b.session().committed_ids().len(), 64);
        b.cancel_grouped_turn();
        let mut a = make_generator(&fixture.model, fixture.limits);
        let mut b = make_generator(&fixture.model, fixture.limits);
        for g in [&mut a, &mut b] {
            g.start_grouped_turn_chunked(&h, options, 64, || false)
                .unwrap();
        }
        // Count and model validation leave both queued turns untouched.
        {
            let other = build_hybrid_generator_model(2048);
            let mut foreign = make_generator(&other.model, other.limits);
            foreign
                .start_grouped_turn_chunked(&h, options, 64, || false)
                .unwrap();
            assert!(step_grouped_prefill(&mut [&mut a, &mut b, &mut foreign], |_| false).is_err());
            assert!(step_grouped_prefill(&mut [&mut a, &mut foreign], |_| false).is_err());
            assert!(a.is_grouped_turn_prefilling() && foreign.is_grouped_turn_prefilling());
            assert!(
                a.session().committed_ids().is_empty()
                    && foreign.session().committed_ids().is_empty()
            );
        }
        // A failure after a layer cannot publish either member's staged state.
        inject_error_after_layer(a.session_mut(), 1);
        let out = step_grouped_prefill(&mut [&mut a, &mut b], |_| false).unwrap();
        assert_eq!(out.dispatched, 0);
        for g in [&mut a, &mut b] {
            let out = g.take_grouped_turn_output().unwrap();
            assert!(matches!(out.completion.stop, StopReason::Error(_)));
            assert_eq!(out.session_status, Status::Poisoned);
            assert!(g.session().committed_ids().is_empty());
            assert!(g.session().saved_prefixes().is_empty());
        }
        assert!(Session::from_device_model(fixture.model.clone(), fixture.limits).is_err());
    }
}
