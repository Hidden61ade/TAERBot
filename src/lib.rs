//! Turn public observations into two action/afterstate pairs for the risk network.
mod frame;
pub mod policy;
mod shadow;
use frame::Frame;
use shadow::{Move, State};

pub type Features = [[f32; 32]; 4];

pub fn features(
    bytes: &[u8],
    picks: [usize; 2],
    win: f32,
    gap: f32,
) -> Result<Features, &'static str> {
    let f = Frame::read(bytes)?;
    let t = &f.tables;
    if picks[0] == picks[1]
        || picks.iter().any(|&a| a >= t[15].len())
        || !win.is_finite()
        || !gap.is_finite()
    {
        return Err("invalid action pair");
    }
    let mut out = [[0.0; 32]; 4];
    let moves: Vec<_> = (0..t[15].len()).map(|i| Move::read(&f, i)).collect();
    let start = State::new(&f);
    let seat = |i| t[0].at(0, i) as f32;
    let hp = seat(5).max(1.0);
    let turn = |i| t[17].at(0, i) as f32;
    let g = |i| f.global(i) as f32;
    let orb_sum = |id| {
        (0..t[8].len())
            .filter(|&i| t[8].at(i, 2) == id)
            .map(|i| t[8].at(i, 3) as f32)
            .sum::<f32>()
    };
    for (k, &index) in picks.iter().enumerate() {
        let m = moves[index];
        let (immediate, best) = start.project(m, &moves);
        let threat = t[18].find(m.target as i32);
        let enemy = |col| threat.map_or(0., |i| t[18].at(i, col) as f32);
        let mut action = [0.; 32];
        action[0] = 1.;
        for (i, v) in [1, 3, 4, 5, 6, 10, 11, 12, 13].iter().enumerate() {
            if m.verb == *v {
                action[i + 1] = 1.;
            }
        }
        action[10..].copy_from_slice(&[
            m.cost as f32 / 3.,
            m.damage as f32 / 20.,
            m.guard as f32 / 15.,
            m.draw as f32 / 3.,
            u8::from(m.uncertain) as f32,
            enemy(1) / 50.,
            enemy(2) / 50.,
            enemy(3) / 20.,
            g(6) / 10.,
            g(11) / 55.,
            hp / seat(6).max(1.),
            seat(7) / 20.,
            seat(8) / 300.,
            seat(10) / 4.,
            seat(14) / 10.,
            seat(15) / 20.,
            seat(18) / 30.,
            seat(13) / 5.,
            orb_sum(3) / 15.,
            orb_sum(5) / 15.,
            win.clamp(-8., 8.) / 4.,
            gap,
        ]);
        out[2 * k] = action;
        let mut projected = [0.; 32];
        projected[0] = -1.;
        projected[1..18].copy_from_slice(&[
            start.loss() as f32 / 20.,
            immediate.loss() as f32 / 20.,
            best.loss() as f32 / 20.,
            best.loss() as f32 / hp,
            best.dealt as f32 / 40.,
            best.kills as f32 / 3.,
            immediate.dealt as f32 / 25.,
            immediate.kills as f32 / 3.,
            best.guard as f32 / 20.,
            immediate.energy as f32 / 4.,
            turn(3) / 30.,
            turn(9) / 20.,
            g(20) / 8.,
            seat(31) / 5.,
            t[7].len() as f32 / 4.,
            t[8].len() as f32 / 5.,
            seat(24) / 5.,
        ]);
        if m.verb == 6 && m.source >= 0 {
            projected[18] = t[10].at(m.source as usize, 2) as f32 / 10.;
            if let Some(row) = t[19].find(m.source) {
                for j in 1..=11 {
                    projected[18 + j] = t[19].at(row, j) as f32 / 8.;
                }
            }
        }
        projected[30] = g(0) / 10.;
        projected[31] = g(8) / 3.;
        out[2 * k + 1] = projected;
    }
    for v in out.iter_mut().flatten() {
        *v = v.clamp(-4., 4.);
    }
    Ok(out)
}

/// C ABI, returns 0 on success. This function never retains caller data.
///
/// # Safety
/// `data` must address `len` readable bytes. `out` must address 128 writable,
/// aligned floats, not overlapping `data`. Both buffers must live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn taer_features(
    data: *const u8,
    len: usize,
    first: usize,
    second: usize,
    win: f32,
    gap: f32,
    out: *mut f32,
) -> i32 {
    if data.is_null() || out.is_null() || len > 2_000_000 {
        return -1;
    }
    let input = unsafe { std::slice::from_raw_parts(data, len) };
    match std::panic::catch_unwind(|| features(input, [first, second], win, gap)) {
        Ok(Ok(rows)) => {
            unsafe {
                std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<f32>(), out, 128);
            }
            0
        }
        Ok(Err(_)) => -2,
        Err(_) => -3,
    }
}
