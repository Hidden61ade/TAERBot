//! Synthetic public frame. No game files or Python dependency.
use taerbot::{features, policy::Policy};

fn fixture() -> Vec<u8> {
    let cols = [
        32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7, 17, 11, 5, 12, 7,
    ];
    let mut words = vec![0i32; 160];
    words[..5].copy_from_slice(&[0x424f5053, 1, 1, -730061003, 435026937]);
    words[8] = 21;
    words[9] = 64;
    words[12] = 2;
    words[16] = 2;
    words[18] = 1;
    words[22] = 10;
    for (id, width) in cols.into_iter().enumerate() {
        let n = match id {
            0 | 17 | 1 | 2 => 1,
            15 => 2,
            _ => 0,
        };
        let dir = if id < 16 {
            80 + id * 5
        } else {
            let s = words.len();
            words.extend([0; 5]);
            s
        };
        let start = words.len();
        words[dir..dir + 4].copy_from_slice(&[id as i32, n as i32, width as i32, 4 * start as i32]);
        words.resize(start + n * width, 0);
        let t = &mut words[start..];
        match id {
            0 => {
                t[1] = 2;
                t[5] = 35;
                t[6] = 65;
                t[10] = 1;
            }
            1 => {
                t[0] = 1;
                t[6] = 1;
                t[21] = 1;
            }
            2 => t.copy_from_slice(&[1, 0, -1, 27, 7, 7, 7, 0]),
            15 => t.copy_from_slice(&[1, 0, -1, -1, -1, 0, 0, 3, 0, 1, 0, -1, 0, 0]),
            17 => t[7] = 10,
            _ => {}
        }
    }
    words[7] = (words.len() * 4) as i32;
    words.into_iter().flat_map(i32::to_le_bytes).collect()
}

#[test]
fn switching_action_order_swaps_projections_and_network_output() {
    let data = fixture();
    let first = features(&data, [0, 1], 0.1, 0.3).unwrap();
    let swapped = features(&data, [1, 0], 0.1, 0.3).unwrap();
    assert_eq!(first[1][2], 0.5);
    assert_eq!(first[3][2], 0.15);
    assert_eq!(first[0..2], swapped[2..4]);
    assert_eq!(first[2..4], swapped[0..2]);
    let net = Policy::read(include_bytes!("../models/risk-v1.taer")).unwrap();
    let scores = net.score(&first);
    let other = net.score(&swapped);
    assert!((scores[0] - other[1]).abs() < 1e-5);
    assert!((scores[1] - other[0]).abs() < 1e-5);
    assert_eq!(net.choose(&first, 1.), 0);
}

#[test]
fn invalid_mask_and_frame_shapes_are_rejected() {
    let data = fixture();
    assert!(features(&data, [0, 0], 0., 0.).is_err());
    assert!(features(&data, [1, 2], 0., 0.).is_err());
    assert!(features(&data, [1, 0], f32::NAN, 0.).is_err());
    for (i, bad) in [(8, 22), (10, 2), (10, 4), (18, 2), (82, 31), (83, -1)] {
        let mut malformed = data.clone();
        malformed[4 * i..4 * i + 4].copy_from_slice(&i32::to_le_bytes(bad));
        assert!(features(&malformed, [0, 1], 0., 0.).is_err());
    }
}
