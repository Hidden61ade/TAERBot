//! Portable forward pass for the 49,010-parameter risk adapter.
//! Weights are exported in row-major PyTorch order, no pickle runtime needed.
use crate::Features;

const DIM: usize = 48;
const COUNT: usize = 49_010;
type Tokens = [[f32; DIM]; 4];

pub struct Policy {
    weights: Vec<f32>,
    pub limit: f32,
    pub scale: f32,
}

struct Reader<'a>(&'a [f32]);

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> &[f32] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }

    fn linear<const N: usize, const INPUT: usize, const OUTPUT: usize>(
        &mut self,
        x: &[[f32; INPUT]; N],
    ) -> [[f32; OUTPUT]; N] {
        let p = self.take((INPUT + 1) * OUTPUT);
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                dot(&x[i], &p[j * INPUT..(j + 1) * INPUT]) + p[INPUT * OUTPUT + j]
            })
        })
    }

    fn norm(&mut self, x: &Tokens) -> Tokens {
        let p = self.take(2 * DIM);
        x.map(|row| {
            let avg = row.iter().sum::<f32>() / DIM as f32;
            let var = row.iter().map(|x| (x - avg).powi(2)).sum::<f32>() / DIM as f32;
            let inv = (var + 1e-5).sqrt().recip();
            std::array::from_fn(|i| (row[i] - avg) * inv * p[i] + p[DIM + i])
        })
    }

    fn block(&mut self, x: Tokens) -> Tokens {
        let z = self.norm(&x);
        let qkv: [[f32; 144]; 4] = self.linear(&z);
        let mut joined = [[0.; DIM]; 4];
        for i in 0..4 {
            for h in (0..DIM).step_by(12) {
                let q = &qkv[i][h..h + 12];
                let mut logits = qkv.map(|row| dot(q, &row[DIM + h..DIM + h + 12]) / 12f32.sqrt());
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                logits = logits.map(|l| (l - max).exp());
                let denom = logits.iter().sum::<f32>();
                for col in h..h + 12 {
                    joined[i][col] = (0..4)
                        .map(|j| logits[j] * qkv[j][2 * DIM + col])
                        .sum::<f32>()
                        / denom;
                }
            }
        }
        let y = add(x, self.linear(&joined));
        let z = self.norm(&y);
        let mut ff: [[f32; 96]; 4] = self.linear(&z);
        for v in ff.iter_mut().flatten() {
            *v = gelu(*v);
        }
        add(y, self.linear(&ff))
    }
}

// Normal CDF via the standard polynomial erf approximation.
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * z);
    let poly =
        ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296) * t;
    0.5 * x * (1. + x.signum() * (1. - poly * (-z * z).exp()))
}

fn add(a: Tokens, b: Tokens) -> Tokens {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

fn pack(x: &Tokens) -> [[f32; 96]; 2] {
    std::array::from_fn(|i| std::array::from_fn(|j| x[2 * i + j / DIM][j % DIM]))
}

impl Policy {
    pub fn read(data: &[u8]) -> Result<Self, &'static str> {
        if data.len() != 8 + 4 * (2 + COUNT) || &data[..8] != b"TAERv001" {
            return Err("bad risk file");
        }
        let vals: Vec<_> = data[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if !vals.iter().all(|v| v.is_finite()) || !(0.0..=1.5).contains(&vals[0]) || vals[1] <= 0. {
            return Err("invalid model parameters");
        }
        Ok(Self {
            weights: vals[2..].to_vec(),
            limit: vals[0],
            scale: vals[1],
        })
    }

    pub fn score(&self, features: &Features) -> [f32; 2] {
        let mut r = Reader(&self.weights);
        let x: Tokens = r.linear(features);
        let shared: [[f32; DIM]; 2] = r.linear(&pack(&x));
        let x = add(x, [shared[0], shared[0], shared[1], shared[1]]);
        let x = r.block(x);
        let x = r.block(x);
        let y = r.norm(&x);
        let mut head: [[f32; DIM]; 2] = r.linear(&pack(&y));
        for v in head.iter_mut().flatten() {
            *v /= 1. + (-*v).exp();
        }
        let logits: [[f32; 2]; 2] = r.linear(&head);
        debug_assert!(r.0.is_empty());
        logits.map(|[value, risk]| value - 0.55 / (1. + (-risk).exp()))
    }

    pub fn choose(&self, x: &Features, gap: f32) -> usize {
        if !gap.is_finite() || gap > self.limit || x[..2] == x[2..] {
            return 0;
        }
        let [a, b] = self.score(x);
        usize::from((b - a) * self.scale > gap + 0.045)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_and_zero_weights() {
        let zero = Policy {
            weights: vec![0.; COUNT],
            limit: 0.6,
            scale: 4.,
        };
        let x = [[0.; 32]; 4];
        assert_eq!(zero.score(&x), [-0.275; 2]);
        assert_eq!(zero.choose(&x, 0.), 0);
        assert!(Policy::read(b"TAERv001").is_err());
    }
}
