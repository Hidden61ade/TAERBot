//! A deliberately small turn model, driven exclusively by visible previews.
//! Branches consume a hand slot, never a hidden draw. A beam keeps the
//! projection bounded when the number of target combinations is high.
use crate::frame::Frame;

const FOES: usize = 32;
const WIDTH: usize = 8;

#[derive(Clone, Default)]
pub struct State {
    pub energy: i32,
    pub incoming: i32,
    pub guard: i32,
    pub dealt: i32,
    pub kills: i32,
    remaining: [i32; FOES],
    threats: [i32; FOES],
    used: u64,
    stopped: bool,
}

#[derive(Default, Clone, Copy)]
pub struct Move {
    pub verb: i32,
    pub target: usize,
    pub cost: i32,
    pub damage: i32,
    pub guard: i32,
    pub draw: i32,
    pub uncertain: bool,
    pub source: i32,
    slot: u64,
}

impl Move {
    pub fn read(f: &Frame, row: usize) -> Self {
        let t = &f.tables;
        let action = |col| t[15].at(row, col);
        let source = action(3);
        let target = action(4);
        let mut m = Self {
            verb: action(0),
            target: target as usize,
            source,
            ..Self::default()
        };
        if action(2) != 1 || source < 0 || source as usize >= t[1].len() {
            return m;
        }
        let card = |col| t[1].at(source as usize, col);
        let pos = card(2);
        if m.verb == 3 && card(0) == 1 && (0..64).contains(&pos) {
            m.slot = 1u64 << pos;
        }
        m.cost = card(6).clamp(0, 99);
        m.uncertain = card(6) < 0 || card(17) > 0;
        let vars = t[2];
        let start = card(20).max(0) as usize;
        let end = (start + card(21).max(0) as usize).min(vars.len());
        let mut targeted = None;
        for i in start..end {
            if vars.at(i, 1) != source {
                continue;
            }
            let who = vars.at(i, 2);
            if who >= 0 && who != target {
                continue;
            }
            let amount = vars.at(i, 4).clamp(0, 9999);
            // IDs are for the checked v0.115.0 SpireHost vocabulary.
            match vars.at(i, 3) {
                87 | 43 if who >= 0 => targeted = Some(amount),
                87 | 43 => m.damage = amount,
                27 | 40 => m.guard = amount,
                59 => m.draw = amount,
                _ => m.uncertain = true,
            }
        }
        m.damage = targeted.unwrap_or(m.damage);
        m.uncertain |= m.draw > 0 || (m.damage > 0 && m.target >= FOES) || m.damage + m.guard == 0;
        m
    }
}

impl State {
    pub fn new(f: &Frame) -> Self {
        let t = &f.tables;
        let mut s = Self {
            energy: t[0].at(0, 10).clamp(0, 100),
            incoming: t[17].at(0, 7).clamp(0, 100_000),
            ..Self::default()
        };
        for i in 0..t[18].len() {
            let id = t[18].at(i, 0) as usize;
            if id < FOES {
                s.remaining[id] = t[18].at(i, 1).clamp(0, 100_000);
                s.threats[id] = t[18].at(i, 3).clamp(0, 100_000);
            }
        }
        s
    }
    pub fn loss(&self) -> i32 {
        (self.incoming - self.guard).max(0)
    }

    pub fn play(&self, m: Move) -> Option<Self> {
        if self.stopped || m.cost > self.energy || self.used & m.slot != 0 {
            return None;
        }
        let mut s = self.clone();
        if m.verb != 3 || m.slot == 0 {
            s.stopped = true;
            return Some(s);
        }
        s.used |= m.slot;
        s.energy -= m.cost;
        s.guard += m.guard;
        if m.damage > 0 && m.target < FOES {
            let hp = &mut s.remaining[m.target];
            if *hp == 0 {
                return None;
            }
            let hit = (*hp).min(m.damage);
            *hp -= hit;
            s.dealt += hit;
            if *hp == 0 {
                s.kills += 1;
                s.incoming = (s.incoming - s.threats[m.target]).max(0);
            }
        }
        Some(s)
    }

    fn score(&self) -> i32 {
        4 * self.dealt + 24 * self.kills - 9 * self.loss()
    }

    /// Return the immediate projection and the best continuation up to two more cards.
    pub fn project(&self, first: Move, available: &[Move]) -> (Self, Self) {
        let Some(now) = self.play(first) else {
            return (self.clone(), self.clone());
        };
        let mut best = now.clone();
        let mut beam = vec![now.clone()];
        for _ in 0..2 {
            let mut children = Vec::new();
            for branch in beam {
                for m in available
                    .iter()
                    .filter(|m| m.verb == 3 && m.slot != 0)
                    .take(64)
                {
                    if let Some(child) = branch.play(*m) {
                        if child.score() > best.score() {
                            best = child.clone();
                        }
                        children.push(child);
                    }
                }
            }
            if children.is_empty() {
                break;
            }
            children.sort_by_key(|s| std::cmp::Reverse(s.score()));
            children.truncate(WIDTH);
            beam = children;
        }
        (now, best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spend_once_and_remove_only_dead_threats() {
        let mut s = State {
            energy: 2,
            incoming: 11,
            ..State::default()
        };
        s.remaining[1] = 6;
        s.threats[1] = 8;
        let hit = Move {
            verb: 3,
            target: 1,
            cost: 1,
            damage: 10,
            slot: 1,
            ..Move::default()
        };
        let block = Move {
            verb: 3,
            cost: 1,
            guard: 4,
            slot: 2,
            ..Move::default()
        };
        let (now, best) = s.project(hit, &[hit, block]);
        assert_eq!(
            (now.dealt, now.loss(), best.loss(), best.energy),
            (6, 3, 0, 0)
        );
        assert!(now.play(hit).is_none());
        assert!(now.play(Move { slot: 4, ..hit }).is_none());
        assert!(best.play(Move { slot: 8, ..block }).is_none());
        assert_eq!(s.loss(), 11);
    }

    #[test]
    fn end_turn_excludes_later_plays() {
        let s = State {
            energy: 2,
            incoming: 5,
            ..State::default()
        };
        let (_, best) = s.project(
            Move {
                verb: 1,
                ..Move::default()
            },
            &[Move {
                verb: 3,
                slot: 1,
                guard: 8,
                ..Move::default()
            }],
        );
        assert_eq!(best.loss(), 5);
    }
}
