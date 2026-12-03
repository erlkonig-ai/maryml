//! Dense rows share weights. Operations that carry history see only the
//! rows belonging to the owner of that history.
use super::moe::{Bank, Route};
use super::sliding::State;
use crate::models::inkling::seam::Bk;
use burn::tensor::Tensor;

type Matrix = Tensor<Bk, 2>;

#[derive(Clone, Copy)]
pub(super) enum Span {
    Whole,
    Row(usize),
}

impl Span {
    pub(super) fn rows(self, x: &Matrix) -> Matrix {
        match self {
            Self::Whole => x.clone(),
            Self::Row(i) => x.clone().slice([i..i + 1, 0..x.dims()[1]]),
        }
    }

    pub(super) fn split_streams(self, streams: &[Matrix; 3]) -> [Matrix; 3] {
        std::array::from_fn(|i| self.rows(&streams[i]))
    }
}

pub(super) trait VisitRows {
    fn map(&mut self, f: impl FnMut(Span, &mut State) -> Matrix) -> Matrix;
    fn advance(&mut self, rows: usize);
    fn experts(&self, bank: &Bank, x: &Matrix) -> (Matrix, Route);
}

impl VisitRows for State {
    fn map(&mut self, mut f: impl FnMut(Span, &mut State) -> Matrix) -> Matrix {
        f(Span::Whole, self)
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
    fn map(&mut self, mut f: impl FnMut(Span, &mut State) -> Matrix) -> Matrix {
        Tensor::cat(
            self.0
                .iter_mut()
                .enumerate()
                .map(|(i, state)| f(Span::Row(i), state))
                .collect(),
            0,
        )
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
