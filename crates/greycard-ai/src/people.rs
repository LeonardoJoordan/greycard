//! People: each person EoMT-S finds in a picture, apart, for the
//! export's focus review (§775). The Sky shape's model and its logits
//! ([`crate::sky::Sky::logits`]), read for COCO's first class.
//!
//! Mask2Former's panoptic rule, as the Sky's prior has it: a query is
//! kept where its best class, "no object" aside, has a probability of
//! [`KEEP`] or more; each cell of the mask grid goes to the kept query
//! of the highest class probability times mask, and is its only where
//! that query's own mask is at a half or more. So a runner in front
//! takes the cells he hides of the one behind.

use crate::sky::{CLASSES, Logits, MASK_SIDE, QUERIES, SIZE};

/// COCO's "person", the first of its classes.
pub const PERSON_CLASS: usize = 0;

/// The class probability a query is kept at.
pub const KEEP: f32 = 0.5;

/// One person: the cells of the mask grid that are theirs, over the
/// picture's part of the square, and the share of the picture they
/// cover.
#[derive(Debug, Clone, PartialEq)]
pub struct Person {
    pub cells: Vec<bool>,
    pub share: f32,
}

/// The people of one picture, the largest first, on a grid of
/// `width` by `height` cells over the picture.
#[derive(Debug, Clone, PartialEq)]
pub struct People {
    pub width: usize,
    pub height: usize,
    pub persons: Vec<Person>,
}

/// The people in `logits`, the picture taking `content` (its width and
/// height in the model's square, [`crate::sky::letterbox`]'s).
pub fn people(logits: &Logits, content: (usize, usize)) -> People {
    let width = (content.0 * MASK_SIDE).div_ceil(SIZE).clamp(1, MASK_SIDE);
    let height = (content.1 * MASK_SIDE).div_ceil(SIZE).clamp(1, MASK_SIDE);
    let kept: Vec<(usize, usize, f32)> = (0..QUERIES)
        .filter_map(|q| {
            let class = &logits.class[q * CLASSES..(q + 1) * CLASSES];
            let max = class.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = class.iter().map(|l| (l - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let (best, p) = exp[..CLASSES - 1]
                .iter()
                .enumerate()
                .fold((0, 0.0f32), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            let p = p / sum;
            (p >= KEEP).then_some((q, best, p))
        })
        .collect();
    let sigmoid = |q: usize, x: usize, y: usize| {
        let l = logits.masks[q * MASK_SIDE * MASK_SIDE + y * MASK_SIDE + x];
        1.0 / (1.0 + (-l).exp())
    };
    let mut cells: Vec<Vec<bool>> = vec![Vec::new(); kept.len()];
    let mut counts = vec![0usize; kept.len()];
    for y in 0..height {
        for x in 0..width {
            let mut best: Option<(usize, f32)> = None;
            for (k, &(q, _, p)) in kept.iter().enumerate() {
                let v = p * sigmoid(q, x, y);
                if best.is_none_or(|(_, b)| v > b) {
                    best = Some((k, v));
                }
            }
            if let Some((k, _)) = best
                && kept[k].1 == PERSON_CLASS
                && sigmoid(kept[k].0, x, y) >= 0.5
            {
                if cells[k].is_empty() {
                    cells[k] = vec![false; width * height];
                }
                cells[k][y * width + x] = true;
                counts[k] += 1;
            }
        }
    }
    let total = (width * height) as f32;
    let mut persons: Vec<Person> = cells
        .into_iter()
        .zip(counts)
        .filter(|(_, n)| *n > 0)
        .map(|(cells, n)| Person {
            cells,
            share: n as f32 / total,
        })
        .collect();
    persons.sort_by(|a, b| b.share.total_cmp(&a.share));
    People {
        width,
        height,
        persons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Logits where every query says "no object" and has no mask.
    fn empty() -> Logits {
        let mut class = vec![0.0f32; QUERIES * CLASSES];
        for q in 0..QUERIES {
            class[q * CLASSES + CLASSES - 1] = 10.0;
        }
        Logits {
            class,
            masks: vec![-10.0; QUERIES * MASK_SIDE * MASK_SIDE],
        }
    }

    /// Query `q` sure of `class`, its mask on the cells `x0..x1`, `y0..y1`.
    fn claim(
        l: &mut Logits,
        q: usize,
        class: usize,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
    ) {
        let c = &mut l.class[q * CLASSES..(q + 1) * CLASSES];
        c.fill(0.0);
        c[class] = 10.0;
        for y in y0..y1 {
            for x in x0..x1 {
                l.masks[q * MASK_SIDE * MASK_SIDE + y * MASK_SIDE + x] = 10.0;
            }
        }
    }

    #[test]
    fn each_person_apart_the_largest_first_and_no_other_class() {
        let mut l = empty();
        claim(&mut l, 3, PERSON_CLASS, (10, 10, 20, 30)); // 200 cells
        claim(&mut l, 7, PERSON_CLASS, (50, 20, 90, 70)); // 2000 cells
        claim(&mut l, 9, 2, (100, 0, 160, 50)); // a car
        let found = people(&l, (SIZE, SIZE));
        assert_eq!((found.width, found.height), (MASK_SIDE, MASK_SIDE));
        assert_eq!(found.persons.len(), 2);
        let total = (MASK_SIDE * MASK_SIDE) as f32;
        assert_eq!(found.persons[0].share, 2000.0 / total);
        assert_eq!(found.persons[1].share, 200.0 / total);
        assert!(found.persons[0].cells[30 * MASK_SIDE + 60]);
        assert!(!found.persons[0].cells[15 * MASK_SIDE + 15]);
    }

    /// Where two overlap the surer takes the cells, and a query the
    /// model is not sure of is left out.
    #[test]
    fn the_one_in_front_takes_the_cells_and_a_doubt_is_no_one() {
        let mut l = empty();
        claim(&mut l, 0, PERSON_CLASS, (0, 0, 40, 40));
        claim(&mut l, 1, PERSON_CLASS, (20, 20, 60, 60));
        // Query 1's mask is surer where the two overlap.
        for y in 20..40 {
            for x in 20..40 {
                l.masks[MASK_SIDE * MASK_SIDE + y * MASK_SIDE + x] = 12.0;
            }
        }
        // A third, at a probability far under a half.
        let c = &mut l.class[2 * CLASSES..3 * CLASSES];
        c.fill(0.0);
        c[PERSON_CLASS] = 1.0;
        c[CLASSES - 1] = 1.5;
        for y in 100..150 {
            for x in 100..150 {
                l.masks[2 * MASK_SIDE * MASK_SIDE + y * MASK_SIDE + x] = 10.0;
            }
        }
        let found = people(&l, (SIZE, SIZE));
        assert_eq!(found.persons.len(), 2);
        let front = &found.persons[0];
        assert_eq!(front.share, 1600.0 / (MASK_SIDE * MASK_SIDE) as f32);
        assert!(front.cells[30 * MASK_SIDE + 30]);
        assert_eq!(
            found.persons[1].share,
            1200.0 / (MASK_SIDE * MASK_SIDE) as f32
        );
    }

    /// Only the picture's part of the square counts: a landscape frame
    /// letterboxed to 640 by 427 has a grid 160 by 107.
    #[test]
    fn the_grid_is_the_pictures_part_of_the_square() {
        let mut l = empty();
        claim(&mut l, 4, PERSON_CLASS, (0, 100, 10, 160));
        let found = people(&l, (640, 427));
        assert_eq!((found.width, found.height), (160, 107));
        let person = &found.persons[0];
        assert_eq!(person.cells.len(), 160 * 107);
        assert_eq!(person.share, 70.0 / (160.0 * 107.0));
        assert!(people(&empty(), (640, 427)).persons.is_empty());
    }
}
