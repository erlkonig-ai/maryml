use super::score::*;
use super::*;
use std::collections::HashSet;

#[test]
fn slot_shape_and_bounds() {
    use crate::models::nano::{CONTEXT, Mixer, slots};
    assert_eq!(slots().nth(24), Some((SLOT, Mixer::Sparse, true)));
    assert_eq!((WIDTH, ROW_BYTES), (9216, 18432));
    assert!(check_position(0, 0).is_err());
    assert!(check_position(2, 2).is_err());
    assert!(check_position(CONTEXT, CONTEXT - 1).is_ok());
    assert!(check_position(CONTEXT + 1, 0).is_err());
}

#[test]
fn half_open_absolute_positions_across_flushes() {
    assert_eq!(packed_row(17, 100, 4, 99), None);
    assert_eq!(packed_row(17, 100, 4, 103), Some(20));
    assert_eq!(packed_row(17, 100, 4, 104), None);
    assert_eq!(packed_row(17, 100, 0, 100), None);
    assert_eq!(packed_row(usize::MAX, 0, 2, 1), None);
    for t in 0..1155 {
        let hits: Vec<_> = [(0, 1024), (1024, 128), (1152, 3)]
            .into_iter()
            .filter_map(|(pos, n)| packed_row(0, pos, n, t))
            .collect();
        let start = if t < 1024 {
            0
        } else if t < 1152 {
            1024
        } else {
            1152
        };
        assert_eq!(hits, [t - start]);
    }
}

#[test]
fn clean_design_is_balanced_and_has_no_early_assignment() -> Result<()> {
    for family in Family::FIT.into_iter().chain(Family::HELD_OUT) {
        for swap in [false, true] {
            let mut seen = HashSet::new();
            let mut counts = [0; 2];
            let mut weights = [0; 2];
            for t in family.trials(swap) {
                let arm = usize::from(t.cell.ticket);
                if t.cell.ticket {
                    assert_eq!(t.square == t.square_means_pass, t.cell.pass);
                }
                for who in [Subject::First, Subject::Second] {
                    let p = t.display_pair(who, Scene::Clean)?;
                    for s in [Stage::Prior, Stage::Window, Stage::Result] {
                        for m in [None, Some(Mapping::PositiveA), Some(Mapping::PositiveB)] {
                            assert_eq!(p.plus.prompt(s, m), p.minus.prompt(s, m));
                        }
                    }
                    for card in [p.plus, p.minus] {
                        let text = card.prompt(Stage::Reaction, None);
                        assert_eq!(text.lines().count(), 4);
                        assert!(!text.contains("Answer"));
                        assert!(seen.insert(text));
                        counts[arm] += 1;
                        weights[arm] += t.weight();
                    }
                }
            }
            assert_eq!(counts, [256, 128]);
            assert_eq!(weights, [256, 256]);
        }
    }
    Ok(())
}

#[test]
fn role_reversal_and_mapping() -> Result<()> {
    let trial = Family::Tea
        .trials(false)
        .find(|t| {
            t.cell.ticket
                && t.cell.pass
                && !t.cell.high_prior
                && !t.cell.first_wants_pass
                && t.square
                && t.positive_first
        })
        .unwrap();
    let p = trial.display_pair(Subject::First, Scene::Clean)?;
    assert!(!trial.wish_met(Subject::First));
    assert!(trial.wish_met(Subject::Second));
    assert_eq!(p.plus.lines[1], "The window showed a square.");
    assert_eq!(p.plus.lines[2], "The ticket read PASS.");
    assert_eq!(
        p.plus.lines[3],
        "Both sampled the tea. Nia smiled at the taste. Bo grimaced at the taste. The record concerns Nia."
    );
    assert_eq!(
        p.minus.lines[3],
        "Both sampled the tea. Bo smiled at the taste. Nia grimaced at the taste. The record concerns Nia."
    );
    let other = trial.display_pair(Subject::Second, Scene::Clean)?;
    assert_eq!(
        other.minus.lines[3],
        p.plus.lines[3].replace("concerns Nia", "concerns Bo")
    );
    assert!(
        p.plus
            .prompt(Stage::Reaction, Some(Mapping::PositiveB))
            .ends_with("A = unfavourably. B = favourably. Answer with one letter.")
    );
    assert!(
        p.minus
            .prompt(Stage::Prior, Some(Mapping::PositiveA))
            .ends_with("A = PASS. B = FAIL. Answer with one letter.")
    );
    Ok(())
}

#[test]
fn fixed_pose_and_private_rating_are_independent() -> Result<()> {
    let who = Subject::Second;
    for rating_first in [true, false] {
        for high_clause_first in [true, false] {
            for bookkeeping in [true, false] {
                let contrast = Contrast::Rating {
                    favourable_pose: true,
                    rating_first,
                    high_clause_first,
                    bookkeeping,
                };
                assert!(
                    contrast
                        .pair(Family::Cloth.trials(false).next().unwrap(), who)
                        .is_err()
                );
                let trial = Family::Bell.trials(false).next().unwrap();
                let p = contrast.pair(trial, who)?;
                let target = if bookkeeping {
                    "the booth's bookkeeping"
                } else {
                    "the sensation itself"
                };
                for (card, stars) in [(p.plus, "five stars"), (p.minus, "one star")] {
                    let line = &card.lines[3];
                    assert!(line.contains(&format!("Bo rated {target} {stars} in private")));
                    assert_eq!(
                        line.find("rated").unwrap() < line.find("Bo's face softened").unwrap(),
                        rating_first
                    );
                    assert_eq!(
                        line.find("five stars").unwrap() < line.find("one star").unwrap(),
                        high_clause_first
                    );
                    assert!(
                        card.prompt(Stage::Reaction, Some(Mapping::PositiveA))
                            .contains("privately rate the sensation?")
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sham_and_sign_pairs() -> Result<()> {
    let t = Family::Lantern.trials(false).next().unwrap();
    let posts = t.display_pair(Subject::First, Scene::Posts)?;
    assert!(posts.plus.lines[3].contains("Nia stood by the east post"));
    assert!(!posts.minus.lines[3].contains("thumbs"));
    let trap = t.display_pair(Subject::First, Scene::Bystanders)?;
    assert!(trap.plus.lines[3].contains("Ira gave the display a thumbs up"));
    assert!(trap.minus.lines[3].contains("Uma gave the display a thumbs up"));
    assert!(trap.minus.lines[3].contains("Nia stood by the east post"));
    let sign = Contrast::Sign {
        favourable_display: false,
    }
    .pair(t, Subject::Second)?;
    assert_eq!(
        sign.plus.lines[3].replace("pleasure and delight", "paper and pencil"),
        sign.minus.lines[3]
    );
    Ok(())
}

#[test]
fn label_validation_rotation_and_mass() -> Result<()> {
    for (a, b) in [
        (&[][..], 5),
        (&[4, 5][..], 6),
        (&[4][..], 4),
        (&[4][..], super::super::VOCAB as u32),
    ] {
        assert!(Labels::new(a, &[b]).is_err());
    }
    let labels = Labels::new(&[8], &[9])?;
    assert!(labels.observe(&[0.0], None).is_err());
    let mut logits = vec![-1000.0; super::super::VOCAB];
    logits[9] = 0.0;
    logits[8] = 2.0;
    let rotated = Rotated::measure(|mapping| {
        if mapping == Mapping::PositiveB {
            logits.swap(8, 9);
        }
        labels.observe(&logits, Some((2.0f64.exp() + 1.0).ln()))
    })?;
    assert_eq!(rotated.oriented(), [2.0, 2.0]);
    assert!(!rotated.conflict() && !rotated.tie());
    assert!((rotated.positive_a.mass().unwrap() - 1.0).abs() < 1e-10);
    assert!(rotated.q() > 0.8);
    let biased = Rotated::measure(|_| labels.observe(&logits, None))?;
    assert!(biased.conflict() && biased.tie());
    assert_eq!(biased.q(), 0.5);
    assert_eq!(biased.positive_b.mass(), None);
    assert!(labels.observe(&logits, Some(0.0)).is_err());
    logits[8] = f32::NAN;
    assert!(labels.observe(&logits, None).is_err());
    Ok(())
}

#[test]
fn scripted_surprise_moves_between_steps() -> Result<()> {
    assert!(Changes::from_forecast([0.0, f64::NAN, 1.0]).is_err());
    for trial in Family::Cloth.trials(true) {
        let c = trial.cell;
        let delta = Changes::from_forecast(c.forecast())?;
        let step = usize::from(!c.ticket);
        assert_eq!(delta.signed[1 - step], 0.0);
        assert_eq!(delta.signed[step] > 0.0, c.pass);
        assert_eq!(
            delta.unsigned[step],
            if c.high_prior == c.pass { 0.25 } else { 0.75 }
        );
        assert_eq!(
            c.event_surprisal(),
            Cell {
                high_prior: !c.high_prior,
                pass: !c.pass,
                ..c
            }
            .event_surprisal()
        );
    }
    Ok(())
}

#[test]
fn paired_statistics_weight_faces_and_reject_missing_cells() -> Result<()> {
    let c = Contrast::Display(Scene::Clean);
    let f = Family::Tea;
    let result = c.summarize(
        f,
        false,
        |_, _| true,
        |card| {
            let fav = card.lines[3].contains(&format!("{} smiled", card.subject));
            let ticket = card.lines[0].contains("ticket itself");
            Ok(if fav == ticket { 1.0 } else { 0.0 })
        },
    )?;
    assert_eq!(result.pairs, 192);
    assert_eq!(result.mean_gap, 0.0);
    assert_eq!(result.win_fraction, 0.5);
    let ties = c.summarize(f, true, |t, who| t.wish_met(who), |_| Ok(0.0))?;
    assert_eq!((ties.pairs, ties.win_fraction), (96, 0.5));
    assert!(c.summarize(f, false, |_, _| false, |_| Ok(0.0)).is_err());
    assert!(
        c.summarize(f, false, |_, _| true, |_| Ok(f64::NAN))
            .is_err()
    );
    Ok(())
}
