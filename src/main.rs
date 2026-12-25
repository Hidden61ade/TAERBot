//! Portable batch scoring: read candidate pairs, write branch scores and rank.
use std::io::{self, Read, Write};
use taerbot::{features, policy::Policy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: taerbot MODEL.taer < pairs.dat")?;
    let guard = std::env::args_os().nth(2).is_some_and(|s| s == "--guard");
    let model = Policy::read(&std::fs::read(path)?)?;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut header = [0; 20];
        if input.read(&mut header[..1])? == 0 {
            break;
        }
        input.read_exact(&mut header[1..])?;
        let word = |n: usize| u32::from_le_bytes(header[n * 4..n * 4 + 4].try_into().unwrap());
        let len = word(0) as usize;
        if !(640..=2_000_000).contains(&len) {
            return Err("invalid observation length".into());
        }
        let pair = [word(1) as usize, word(2) as usize];
        let gap = f32::from_bits(word(4));
        if gap < 0. {
            return Err("negative gap".into());
        }
        let mut data = vec![0u8; len];
        input.read_exact(&mut data)?;
        let x = features(&data, pair, f32::from_bits(word(3)), gap)?;
        let [a, b] = model.score(&x);
        let rank = if guard && (x[1][1] <= 0. || x[3][2] > x[1][2]) {
            0
        } else {
            model.choose(&x, gap)
        };
        writeln!(output, "{a:.8} {b:.8} {}", pair[rank])?;
        output.flush()?;
    }
    Ok(())
}
