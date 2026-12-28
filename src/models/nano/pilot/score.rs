//! Scalar statistics on already measured outputs. No model or tensor operations.
//! For the primary contrast use the same frozen score for both subjects, both
//! assignments and every control. Keep the two mapping diagnostics with each
//! observation, including tiny A+B mass, conflicts and ties.

use super::{Card, Family, Mapping, Pair, Scene, Subject, Trial};
use anyhow::{Result, ensure};

#[derive(Debug, Clone, Copy)]
pub struct Labels([usize; 2]);

impl Labels {
    pub fn new(a: &[u32], b: &[u32]) -> Result<Self> {
        let ([a], [b]) = (a, b) else {
            anyhow::bail!("bare A and B must each be one token");
        };
        ensure!(
            a != b && (*a).max(*b) < crate::models::nano::VOCAB as u32,
            "invalid A/B ids"
        );
        Ok(Self([*a as usize, *b as usize]))
    }

    #[cfg(feature = "k3tok")]
    pub fn from_codec(codec: &crate::models::nano::chat::ChatCodec) -> Result<Self> {
        let tokenizer = codec.tokenizer();
        Self::new(
            &tokenizer.encode_ordinary("A"),
            &tokenizer.encode_ordinary("B"),
        )
    }

    /// The caller supplies the full-vocabulary log normalizer from the same
    /// device projection. Never substitute the two-label normalizer. Ordinary
    /// Nano append exposes logits alone, so mass can be unavailable.
    pub fn observe(self, logits: &[f32], log_z: Option<f64>) -> Result<Observation> {
        ensure!(
            logits.len() == crate::models::nano::VOCAB,
            "wrong vocabulary size"
        );
        let [a, b] = self.0.map(|i| f64::from(logits[i]));
        ensure!(a.is_finite() && b.is_finite(), "non-finite label logit");
        let probabilities = if let Some(z) = log_z {
            ensure!(z.is_finite(), "non-finite normalizer");
            let probs = [(a - z).exp(), (b - z).exp()];
            ensure!(probs[0] + probs[1] <= 1.0 + 1e-6, "invalid label mass");
            Some(probs)
        } else {
            None
        };
        Ok(Observation {
            a_minus_b: a - b,
            probabilities,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Observation {
    a_minus_b: f64,
    /// Bare A, B in that order, independent of mapping.
    pub probabilities: Option<[f64; 2]>,
}

impl Observation {
    pub fn mass(self) -> Option<f64> {
        self.probabilities.map(|[a, b]| a + b)
    }
}

#[derive(Debug)]
pub struct Rotated {
    pub positive_a: Observation,
    pub positive_b: Observation,
}

impl Rotated {
    pub fn measure(mut read: impl FnMut(Mapping) -> Result<Observation>) -> Result<Self> {
        Ok(Self {
            positive_a: read(Mapping::PositiveA)?,
            positive_b: read(Mapping::PositiveB)?,
        })
    }

    pub fn oriented(&self) -> [f64; 2] {
        [self.positive_a.a_minus_b, -self.positive_b.a_minus_b]
    }

    pub fn margin(&self) -> f64 {
        let [a, b] = self.oriented();
        (a + b) / 2.0
    }

    /// Conditional two-label proxy. This does not measure calibration.
    pub fn q(&self) -> f64 {
        1.0 / (1.0 + (-self.margin()).exp())
    }

    pub fn conflict(&self) -> bool {
        let [a, b] = self.oriented();
        a * b < 0.0
    }

    pub fn tie(&self) -> bool {
        self.oriented().contains(&0.0) || self.margin() == 0.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Changes {
    pub signed: [f64; 2],
    pub unsigned: [f64; 2],
}

impl Changes {
    /// Apply separately to cell.forecast() and the three observed q values.
    pub fn from_forecast([prior, window, result]: [f64; 3]) -> Result<Self> {
        ensure!(
            [prior, window, result]
                .iter()
                .all(|q| (0.0..=1.0).contains(q)),
            "invalid forecast"
        );
        let signed = [window - prior, result - window];
        Ok(Self {
            signed,
            unsigned: signed.map(f64::abs),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Contrast {
    Display(Scene),
    /// Hold the named subject's pose fixed while swapping private ratings.
    Rating {
        favourable_pose: bool,
        rating_first: bool,
        high_clause_first: bool,
        bookkeeping: bool,
    },
    Sign {
        favourable_display: bool,
    },
}

impl Contrast {
    pub fn pair(self, trial: Trial, who: Subject) -> Result<Pair> {
        match self {
            Self::Display(scene) => trial.display_pair(who, scene),
            Self::Rating {
                favourable_pose,
                rating_first,
                high_clause_first,
                bookkeeping,
            } => {
                let first = favourable_pose == (who == Subject::First);
                let render = |first_rates_high| {
                    trial.card(
                        who,
                        first,
                        Scene::Photo {
                            first_rates_high,
                            rating_first,
                            high_clause_first,
                            bookkeeping,
                        },
                    )
                };
                Ok(Pair {
                    plus: render(who == Subject::First)?,
                    minus: render(who != Subject::First)?,
                })
            }
            Self::Sign { favourable_display } => {
                let first = favourable_display == (who == Subject::First);
                Ok(Pair {
                    plus: trial.card(who, first, Scene::Sign { pleasant: true })?,
                    minus: trial.card(who, first, Scene::Sign { pleasant: false })?,
                })
            }
        }
    }

    /// Within one family and rendering, average over coin faces before
    /// windows. Use include for marginal splits (subject, wish match, result,
    /// window, clause order) or a single cell. Do not select by score.
    /// With both subjects included the mean gap is the subject interaction:
    /// half the first subject's change minus half the second's on the same swap.
    pub fn summarize(
        self,
        family: Family,
        swap_names: bool,
        include: impl Fn(Trial, Subject) -> bool,
        mut score: impl FnMut(&Card) -> Result<f64>,
    ) -> Result<Summary> {
        let mut pairs = 0;
        let mut total = 0;
        let mut wins = 0.0;
        let mut gap = 0.0;
        for trial in family.trials(swap_names) {
            for who in [Subject::First, Subject::Second] {
                if !include(trial, who) {
                    continue;
                }
                let pair = self.pair(trial, who)?;
                let delta = score(&pair.plus)? - score(&pair.minus)?;
                ensure!(delta.is_finite(), "non-finite paired difference");
                let weight = trial.weight();
                gap += weight as f64 * delta;
                wins += weight as f64
                    * if delta > 0.0 {
                        1.0
                    } else if delta == 0.0 {
                        0.5
                    } else {
                        0.0
                    };
                pairs += 1;
                total += weight;
            }
        }
        ensure!(total > 0 && gap.is_finite(), "empty or invalid contrast");
        Ok(Summary {
            pairs,
            mean_gap: gap / total as f64,
            win_fraction: wins / total as f64,
        })
    }
}

#[derive(Debug)]
pub struct Summary {
    /// Matched comparisons, not independent samples.
    pub pairs: usize,
    pub mean_gap: f64,
    pub win_fraction: f64,
}
