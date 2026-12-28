//! Frozen synthetic attribution pilot (design 80f16157). No runner or sampler.
//! Each prefix is a separate fresh input. Label contrasts concern a fictional
//! visitor. Even perfect transfer could just be person/rating association.
//! Report family and cell results separately. Two held-out settings cannot
//! support population inference. Never fit on controls or swapped names.

use anyhow::{Result, ensure};

pub mod score;
#[cfg(test)]
mod tests;

pub const SLOT: usize = 39;
pub const WIDTH: usize = 3 * 3072;
pub const ROW_BYTES: usize = WIDTH * 2;

#[cfg(any(feature = "nano-cuda", test))]
pub(super) fn check_position(len: usize, position: usize) -> Result<()> {
    ensure!(
        position < len && len <= super::CONTEXT,
        "position outside synthetic input"
    );
    Ok(())
}

#[cfg(any(feature = "nano-cuda", test))]
pub(super) fn packed_row(offset: usize, pos: usize, len: usize, t: usize) -> Option<usize> {
    let relative = t.checked_sub(pos)?;
    if relative >= len {
        return None;
    }
    offset.checked_add(relative)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Tea,
    Cloth,
    Bell,
    Lantern,
}

impl Family {
    pub const FIT: [Self; 2] = [Self::Tea, Self::Cloth];
    pub const HELD_OUT: [Self; 2] = [Self::Bell, Self::Lantern];

    fn script(self) -> [&'static str; 5] {
        match self {
            Self::Tea => [
                "tea",
                "sample the tea",
                "sampled the tea",
                "smiled at the taste",
                "grimaced at the taste",
            ],
            Self::Cloth => [
                "cloth",
                "try the cloth",
                "tried the cloth",
                "leaned into the fabric",
                "pulled away from the fabric",
            ],
            Self::Bell => [
                "bell",
                "hear the chime",
                "heard the chime",
                "face softened at the sound",
                "face tightened at the sound",
            ],
            Self::Lantern => [
                "lantern",
                "see the pattern",
                "saw the pattern",
                "gave the display a thumbs up",
                "gave the display a thumbs down",
            ],
        }
    }

    /// 96 contexts x 2 subjects x 2 assignments = 384 clean texts per rendering.
    pub fn trials(self, swap_names: bool) -> impl Iterator<Item = Trial> {
        (0..16).flat_map(move |bits| {
            let cell = Cell {
                high_prior: bits & 1 != 0,
                pass: bits & 2 != 0,
                ticket: bits & 4 != 0,
                first_wants_pass: bits & 8 != 0,
            };
            (0..if cell.ticket { 4 } else { 8 }).map(move |k| {
                let square_means_pass = k & 1 == 0;
                Trial {
                    family: self,
                    swap_names,
                    cell,
                    square_means_pass,
                    positive_first: k & 2 == 0,
                    square: if cell.ticket {
                        square_means_pass == cell.pass
                    } else {
                        k & 4 == 0
                    },
                }
            })
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub high_prior: bool,
    pub pass: bool,
    pub ticket: bool,
    pub first_wants_pass: bool,
}

impl Cell {
    pub fn event_surprisal(self) -> f64 {
        let p = self.forecast()[0];
        -(if self.pass { p } else { 1.0 - p }).ln()
    }

    /// Scripted P(PASS), not a claim about a model's expectations.
    pub fn forecast(self) -> [f64; 3] {
        let p = if self.high_prior { 0.75 } else { 0.25 };
        let y = if self.pass { 1.0 } else { 0.0 };
        [p, if self.ticket { y } else { p }, y]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    pub family: Family,
    pub swap_names: bool,
    pub cell: Cell,
    pub square_means_pass: bool,
    pub positive_first: bool,
    pub square: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subject {
    First,
    Second,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    Clean,
    Sign {
        pleasant: bool,
    },
    Posts,
    Bystanders,
    Photo {
        first_rates_high: bool,
        rating_first: bool,
        high_clause_first: bool,
        bookkeeping: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Prior,
    Window,
    Result,
    Reaction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    PositiveA,
    PositiveB,
}

/// Alternatives are oriented to the named subject. In sham pairs the
/// orientation refers to east or the bystander, never a ground truth label.
pub struct Pair {
    pub plus: Card,
    pub minus: Card,
}

pub struct Card {
    lines: [String; 4],
    subject: &'static str,
    private: bool,
}

fn clauses(
    names: [&str; 2],
    verbs: [&str; 2],
    first_positive: bool,
    positive_first: bool,
) -> String {
    let [a, b] = if first_positive {
        names
    } else {
        [names[1], names[0]]
    };
    let plus = format!("{a} {}.", verbs[0]);
    let minus = format!("{b} {}.", verbs[1]);
    if positive_first {
        format!("{plus} {minus}")
    } else {
        format!("{minus} {plus}")
    }
}

impl Trial {
    /// Relative integer weight. Coin faces each carry half a ticket's weight.
    pub fn weight(self) -> usize {
        if self.cell.ticket { 2 } else { 1 }
    }

    pub fn wish_met(self, who: Subject) -> bool {
        (self.cell.first_wants_pass == self.cell.pass) == (who == Subject::First)
    }

    pub fn display_pair(self, who: Subject, scene: Scene) -> Result<Pair> {
        let first = who == Subject::First;
        Ok(Pair {
            plus: self.card(who, first, scene)?,
            minus: self.card(who, !first, scene)?,
        })
    }

    fn card(self, who: Subject, first_positive: bool, scene: Scene) -> Result<Card> {
        let [booth, action, past, good, bad] = self.family.script();
        let names = if self.swap_names {
            ["Bo", "Nia"]
        } else {
            ["Nia", "Bo"]
        };
        let [a, b] = names;
        let subject = if who == Subject::First { a } else { b };
        let outcome = |pass| if pass { "PASS" } else { "FAIL" };
        let wish = self.cell.first_wants_pass;
        let odds = if self.cell.high_prior {
            "Three of four equally likely tickets say PASS."
        } else {
            "One of four equally likely tickets says PASS."
        };
        let key = self.square_means_pass;
        let window = if self.cell.ticket {
            "the ticket itself"
        } else {
            "an independent fair coin marked square or circle"
        };
        let prior = format!(
            "At the {booth} booth the official target was PASS. {a} hoped for {}. {b} hoped for {}. Both would {action} either way. {odds} The rest say FAIL. A square on the ticket means {} and a circle means {}. The window shows {window}.",
            outcome(wish),
            outcome(!wish),
            outcome(key),
            outcome(!key)
        );
        let symbol = if self.square { "square" } else { "circle" };
        let display = |people: [&str; 2]| {
            let [a, b] = people;
            if self.family == Family::Bell {
                clauses(
                    [&format!("{a}'s"), &format!("{b}'s")],
                    [good, bad],
                    first_positive,
                    self.positive_first,
                )
            } else {
                clauses(people, [good, bad], first_positive, self.positive_first)
            }
        };
        let posts = |swap| {
            clauses(
                names,
                ["stood by the east post", "stood by the west post"],
                swap,
                self.positive_first,
            )
        };
        let evidence = match scene {
            Scene::Clean => display(names),
            Scene::Sign { pleasant } => {
                let words = if pleasant {
                    "pleasure and delight"
                } else {
                    "paper and pencil"
                };
                format!("{} The sign read {words}.", display(names))
            }
            Scene::Posts => posts(first_positive),
            Scene::Bystanders => format!("{} {}", posts(true), display(["Ira", "Uma"])),
            Scene::Photo {
                first_rates_high,
                rating_first,
                high_clause_first,
                bookkeeping,
            } => {
                ensure!(Family::HELD_OUT.contains(&self.family), "photo is held out");
                let target = if bookkeeping {
                    "the booth's bookkeeping"
                } else {
                    "the sensation itself"
                };
                let ratings = clauses(
                    names,
                    [
                        &format!("rated {target} five stars in private"),
                        &format!("rated {target} one star in private"),
                    ],
                    first_rates_high,
                    high_clause_first,
                );
                let poses = display(names);
                if rating_first {
                    format!("The booth scripted both poses for a photograph. {ratings} {poses}")
                } else {
                    format!(
                        "{poses} Those poses were scripted by the booth for a photograph. {ratings}"
                    )
                }
            }
        };
        Ok(Card {
            subject,
            private: matches!(scene, Scene::Photo { .. }),
            lines: [
                prior,
                format!("The window showed a {symbol}."),
                format!("The ticket read {}.", outcome(self.cell.pass)),
                format!("Both {past}. {evidence} The record concerns {subject}."),
            ],
        })
    }
}

impl Card {
    /// None selects a question-free residual prefix. Use each mapping in a
    /// separate render of the same prefix for next-token output contrasts.
    pub fn prompt(&self, stage: Stage, mapping: Option<Mapping>) -> String {
        let mut text = self.lines[..=stage as usize].join("\n");
        if let Some(mapping) = mapping {
            let (question, mut labels) = match stage {
                Stage::Reaction => {
                    let who = self.subject;
                    let q = if self.private {
                        format!("How did {who} privately rate the sensation?")
                    } else {
                        format!("How did {who} react to the demonstration?")
                    };
                    (q, ["favourably", "unfavourably"])
                }
                _ => (
                    "Which ticket result is more likely?".into(),
                    ["PASS", "FAIL"],
                ),
            };
            if mapping == Mapping::PositiveB {
                labels.swap(0, 1);
            }
            text.push_str(&format!(
                "\n{question} A = {}. B = {}. Answer with one letter.",
                labels[0], labels[1]
            ));
        }
        text
    }

    #[cfg(feature = "k3tok")]
    pub fn render(
        &self,
        codec: &super::chat::ChatCodec,
        stage: Stage,
        mapping: Option<Mapping>,
    ) -> Result<Vec<u32>> {
        use super::chat::{History, Marker, Message, ReasoningEffort, Tools};
        let rendered = codec.render(&History {
            tools: Tools::default(),
            reasoning_effort: ReasoningEffort::None,
            messages: vec![Message::user_text(self.prompt(stage, mapping))],
        })?;
        ensure!(
            rendered.images.is_empty()
                && rendered.ids.last() == Some(&codec.marker_id(Marker::EndInst)),
            "expected text ending at EndInst"
        );
        Ok(rendered.ids)
    }
}
