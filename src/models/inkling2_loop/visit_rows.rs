//! Dense rows share weights. Operations that carry history see only the
//! rows belonging to the owner of that history.
use super::attend::{
    AttnShape, Kv, RelProj, attend_grouped_prepped, attend_prepped, attend_prepped_gated_bf16,
};
use super::moe::{Bank, Route};
use super::rows::{self, RowPos};
use super::sliding::{State, conv_step_add};
use crate::models::inkling::seam::{Bk, client_of, tensor_of};
use burn::tensor::Tensor;
use cubecl::prelude::CubeElement;
use cubecl::server::Handle;

type Matrix = Tensor<Bk, 2>;

pub(super) trait VisitRows {
    /// Whether rows belong to distinct owners (`true` for [`Owners`], `false`
    /// for a single [`State`]).
    fn is_grouped(&self) -> bool;

    /// Visit each owner's slice `(row_off, rows, state)` in row order.
    fn for_each(&mut self, total_rows: usize, f: impl FnMut(usize, usize, &mut State));

    /// Prepare Q/Rel/Sink for all rows in one kernel launch.
    #[allow(clippy::too_many_arguments)]
    fn attn_qrs_prep(
        &self,
        packed: &Matrix,
        q_scale: &Tensor<Bk, 3>,
        rel_scale: &Tensor<Bk, 3>,
        rel_off: usize,
        sink_off: usize,
        heads: usize,
        hd: usize,
        d_rel: usize,
        d_rel_pad: usize,
        qk_clip: f32,
        rel_clip: f32,
        origin: usize,
        log_scale: Option<(f32, f32)>,
        q_bf16: bool,
    ) -> (Tensor<Bk, 3>, Handle, usize, Matrix);

    /// Attend over each owner's KV cache from packed `[t, heads, hd]` `q`,
    /// packed BF16 `rel_bf16`, and packed `[t, heads]` `sinks`.
    #[allow(clippy::too_many_arguments)]
    fn attend_prepped(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        query_tile: usize,
    ) -> Matrix;

    /// Attend and apply `bf16(o * sigmoid(packed[:, gate_off..]))`, fusing the
    /// gate into `attend_mma` when single-owner MMA runs without key splits.
    #[allow(clippy::too_many_arguments)]
    fn attend_prepped_gated_bf16(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        packed: &Matrix,
        gate_off: usize,
        query_tile: usize,
    ) -> Matrix;

    /// Apply a static short convolution (`conv_slot` in `{2, 3}`) across all
    /// owners, writing directly into one packed `[t, c]` output buffer without
    /// per-owner slices or `Tensor::cat`.
    fn conv_step(
        &mut self,
        x: &Matrix,
        w: &Matrix,
        scale: f32,
        residual: Option<&Matrix>,
        conv_slot: usize,
    ) -> Matrix;

    /// Fused static K+V short-conv + clip/RMS straight into each owner's BF16
    /// sliding KV cache; returns `true` when handled in batch across owners.
    #[allow(clippy::too_many_arguments)]
    fn try_conv_kv_bf16_grouped(
        &mut self,
        _k_src: &Matrix,
        _k_off: usize,
        _v_src: &Matrix,
        _v_off: usize,
        _k_w: &Matrix,
        _v_w: &Matrix,
        _scale: f32,
        _qk_clip: f32,
        _eps: f32,
        _kvh: usize,
        _hd: usize,
    ) -> bool {
        false
    }

    fn advance(&mut self, rows: usize);
    fn experts(&self, bank: &Bank, x: &Matrix) -> (Matrix, Route);
}

impl VisitRows for State {
    fn is_grouped(&self) -> bool {
        false
    }

    fn for_each(&mut self, total_rows: usize, mut f: impl FnMut(usize, usize, &mut State)) {
        f(0, total_rows, self);
    }

    fn attn_qrs_prep(
        &self,
        packed: &Matrix,
        q_scale: &Tensor<Bk, 3>,
        rel_scale: &Tensor<Bk, 3>,
        rel_off: usize,
        sink_off: usize,
        heads: usize,
        hd: usize,
        d_rel: usize,
        d_rel_pad: usize,
        qk_clip: f32,
        rel_clip: f32,
        origin: usize,
        log_scale: Option<(f32, f32)>,
        q_bf16: bool,
    ) -> (Tensor<Bk, 3>, Handle, usize, Matrix) {
        rows::attn_qrs_prep_with_pos(
            packed,
            q_scale,
            rel_scale,
            rel_off,
            sink_off,
            heads,
            hd,
            d_rel,
            d_rel_pad,
            qk_clip,
            rel_clip,
            RowPos::Consecutive(origin + self.pos),
            log_scale,
            q_bf16,
        )
    }

    fn attend_prepped(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        query_tile: usize,
    ) -> Matrix {
        attend_prepped(
            shape,
            q,
            rel_bf16,
            rel_pad_rows,
            rel_proj,
            sinks,
            &self.kv,
            self.pos,
            query_tile,
        )
    }

    fn attend_prepped_gated_bf16(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        packed: &Matrix,
        gate_off: usize,
        query_tile: usize,
    ) -> Matrix {
        attend_prepped_gated_bf16(
            shape,
            q,
            rel_bf16,
            rel_pad_rows,
            rel_proj,
            sinks,
            packed,
            gate_off,
            &self.kv,
            self.pos,
            query_tile,
        )
    }

    fn conv_step(
        &mut self,
        x: &Matrix,
        w: &Matrix,
        scale: f32,
        residual: Option<&Matrix>,
        conv_slot: usize,
    ) -> Matrix {
        if self.is_recording() {
            self.note_conv(conv_slot, x, 0);
        }
        conv_step_add(
            &mut self.conv[conv_slot],
            x.clone(),
            w,
            scale,
            residual.cloned(),
        )
    }

    fn advance(&mut self, rows: usize) {
        self.pos += rows;
    }

    fn experts(&self, bank: &Bank, x: &Matrix) -> (Matrix, Route) {
        bank.forward(x, self.fault())
    }
}

pub(super) struct Owners<'a>(pub Vec<&'a mut State>);

impl VisitRows for Owners<'_> {
    fn is_grouped(&self) -> bool {
        true
    }

    fn for_each(&mut self, total_rows: usize, mut f: impl FnMut(usize, usize, &mut State)) {
        assert_eq!(total_rows, self.0.len());
        for (i, state) in self.0.iter_mut().enumerate() {
            f(i, 1, state);
        }
    }

    fn attn_qrs_prep(
        &self,
        packed: &Matrix,
        q_scale: &Tensor<Bk, 3>,
        rel_scale: &Tensor<Bk, 3>,
        rel_off: usize,
        sink_off: usize,
        heads: usize,
        hd: usize,
        d_rel: usize,
        d_rel_pad: usize,
        qk_clip: f32,
        rel_clip: f32,
        origin: usize,
        log_scale: Option<(f32, f32)>,
        _q_bf16: bool,
    ) -> (Tensor<Bk, 3>, Handle, usize, Matrix) {
        let pos_h = log_scale.map(|_| {
            let client = client_of(packed);
            let pos: Vec<u32> = self
                .0
                .iter()
                .map(|st| u32::try_from(origin + st.pos).expect("owner position fits u32"))
                .collect();
            client.create_from_slice(u32::as_bytes(&pos))
        });
        let positions = match pos_h.as_ref() {
            Some(h) => RowPos::DeviceBuf(h),
            None => RowPos::Consecutive(0),
        };
        // Grouped decode attends one query per owner via flash_decode_bf16,
        // which always consumes F32 queries regardless of group size N.
        rows::attn_qrs_prep_with_pos(
            packed, q_scale, rel_scale, rel_off, sink_off, heads, hd, d_rel, d_rel_pad, qk_clip,
            rel_clip, positions, log_scale, false,
        )
    }

    fn attend_prepped(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        query_tile: usize,
    ) -> Matrix {
        let owners: Vec<(&Kv, usize)> = self.0.iter().map(|st| (&st.kv, st.pos)).collect();
        attend_grouped_prepped(
            shape,
            q,
            rel_bf16,
            rel_pad_rows,
            rel_proj,
            sinks,
            &owners,
            query_tile,
        )
    }

    fn attend_prepped_gated_bf16(
        &self,
        shape: &AttnShape,
        q: Tensor<Bk, 3>,
        rel_bf16: Handle,
        rel_pad_rows: usize,
        rel_proj: &RelProj,
        sinks: Matrix,
        packed: &Matrix,
        gate_off: usize,
        query_tile: usize,
    ) -> Matrix {
        let o = self.attend_prepped(
            shape,
            q,
            rel_bf16,
            rel_pad_rows,
            rel_proj,
            sinks,
            query_tile,
        );
        rows::gated_sigmoid_to_bf16(o, packed, gate_off)
    }

    fn conv_step(
        &mut self,
        x: &Matrix,
        w: &Matrix,
        scale: f32,
        residual: Option<&Matrix>,
        conv_slot: usize,
    ) -> Matrix {
        let [t, c] = x.dims();
        assert_eq!(t, self.0.len());
        let client = client_of(x);
        let dev = x.device();
        let out_buf = client.empty(t * c * core::mem::size_of::<f32>());
        for (i, st) in self.0.iter_mut().enumerate() {
            st.note_conv_span(conv_slot, x, i, 1, 0);
        }
        if t >= 2 {
            let mut hists: Vec<&mut Tensor<Bk, 2>> =
                self.0.iter_mut().map(|st| &mut st.conv[conv_slot]).collect();
            if rows::conv_step_grouped_into(&mut hists, x, w, scale, residual, &out_buf) {
                return tensor_of(client, dev, out_buf, t, c);
            }
        }
        for (i, st) in self.0.iter_mut().enumerate() {
            let ok = rows::conv_step_strided_into(
                &mut st.conv[conv_slot],
                x,
                i,
                1,
                0,
                c,
                w,
                scale,
                residual,
                i,
                &out_buf,
                t,
                i,
            );
            if !ok {
                assert_eq!(
                    i, 0,
                    "conv_step_strided_into refused mid-group at owner {i}"
                );
                let outs: Vec<_> = self
                    .0
                    .iter_mut()
                    .enumerate()
                    .map(|(j, st)| {
                        let rows = x.clone().slice([j..j + 1, 0..c]);
                        let res = residual.map(|r| r.clone().slice([j..j + 1, 0..c]));
                        conv_step_add(&mut st.conv[conv_slot], rows, w, scale, res)
                    })
                    .collect();
                return Tensor::cat(outs, 0);
            }
        }
        tensor_of(client, dev, out_buf, t, c)
    }

    fn try_conv_kv_bf16_grouped(
        &mut self,
        k_src: &Matrix,
        k_off: usize,
        v_src: &Matrix,
        v_off: usize,
        k_w: &Matrix,
        v_w: &Matrix,
        scale: f32,
        qk_clip: f32,
        eps: f32,
        kvh: usize,
        hd: usize,
    ) -> bool {
        let t = self.0.len();
        if t < 2
            || !self
                .0
                .iter()
                .all(|st| st.kv.kv_elem() == crate::models::inkling::flash::KvElem::Bf16)
        {
            return false;
        }
        let kv_dim = kvh * hd;
        let client = client_of(k_src);
        let dev = k_src.device();
        let mut reserved: Vec<(Handle, Handle, usize, usize)> = Vec::with_capacity(t);
        for (i, st) in self.0.iter_mut().enumerate() {
            st.note_conv_span(0, k_src, i, 1, k_off);
            st.note_conv_span(1, v_src, i, 1, v_off);
            let res = st
                .kv
                .try_reserve_single_segment(1, kv_dim, &client, &dev)
                .expect("sliding grouped BF16 single-row reserve");
            reserved.push(res);
        }
        let k_targets: Vec<(&Handle, usize, usize)> = reserved
            .iter()
            .map(|(kh, _, cap, off)| (kh, *cap, *off))
            .collect();
        let v_targets: Vec<(&Handle, usize, usize)> = reserved
            .iter()
            .map(|(_, vh, cap, off)| (vh, *cap, *off))
            .collect();
        let ok_k = {
            let mut khists: Vec<&mut Tensor<Bk, 2>> =
                self.0.iter_mut().map(|st| &mut st.conv[0]).collect();
            rows::conv_step_into_kv_bf16_grouped(
                &mut khists,
                k_src,
                k_off,
                k_w,
                &k_targets,
                scale,
                qk_clip,
                kvh,
                hd,
                true,
            )
        };
        let ok_v = {
            let mut vhists: Vec<&mut Tensor<Bk, 2>> =
                self.0.iter_mut().map(|st| &mut st.conv[1]).collect();
            rows::conv_step_into_kv_bf16_grouped(
                &mut vhists,
                v_src,
                v_off,
                v_w,
                &v_targets,
                scale,
                eps,
                kvh,
                hd,
                false,
            )
        };
        assert!(
            ok_k && ok_v,
            "conv_step_into_kv_bf16_grouped refused after reservation"
        );
        true
    }

    fn advance(&mut self, rows: usize) {
        assert_eq!(rows, self.0.len());
        for state in &mut self.0 {
            state.pos += 1;
        }
    }

    fn experts(&self, bank: &Bank, x: &Matrix) -> (Matrix, Route) {
        let faults: Vec<_> = self.0.iter().map(|state| state.fault()).collect();
        bank.packed_rows(x, &faults)
    }
}
