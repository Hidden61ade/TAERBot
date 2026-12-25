//! Checked read-only view of the SpireHost v1 public, single-seat wire format.
const VOCAB: i32 = -730061003;
const CATALOG: i32 = 435026937;
const BASE: usize = 640;
const COLS: [usize; 21] = [
    32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7, 17, 11, 5, 12, 7,
];

#[derive(Clone, Copy, Default)]
pub struct Table<'a> {
    bytes: &'a [u8],
    cols: usize,
}

fn i32_at(data: &[u8], word: usize) -> i32 {
    i32::from_le_bytes(data[word * 4..word * 4 + 4].try_into().unwrap())
}

impl Table<'_> {
    pub fn len(self) -> usize {
        self.bytes.len() / (4 * self.cols.max(1))
    }

    pub fn at(self, row: usize, col: usize) -> i32 {
        if row >= self.len() || col >= self.cols {
            return 0;
        }
        i32_at(self.bytes, row * self.cols + col)
    }

    pub fn find(self, owner: i32) -> Option<usize> {
        (0..self.len()).find(|&i| self.at(i, 0) == owner)
    }
}

pub struct Frame<'a> {
    pub tables: [Table<'a>; 21],
    globals: &'a [u8],
}

impl<'a> Frame<'a> {
    pub fn read(data: &'a [u8]) -> Result<Self, &'static str> {
        if !(BASE..=2_000_000).contains(&data.len()) || !data.len().is_multiple_of(4) {
            return Err("bad frame size");
        }
        let h = |i| i32_at(data, i);
        if h(0) != 0x424f5053
            || h(1) != 1
            || h(2) != 1
            || h(7) as usize != data.len()
            || h(9) != 64
            || h(3) != VOCAB
            || h(4) != CATALOG
            || h(10) & 7 != 0
            || h(11) != 0
            || h(18) != 1
            || h(8) != 21
        {
            return Err(
                "expected a public v0.115.0 single-player observation with forecast, calc and structured tables",
            );
        }
        let mut tables = [Table::default(); 21];
        let mut cursor = BASE;
        for (id, table) in tables.iter_mut().enumerate() {
            let index = if id < 16 {
                80 + id * 5
            } else {
                if cursor + 20 > data.len() {
                    return Err("missing extension");
                }
                cursor += 20;
                cursor / 4 - 5
            };
            let rows = h(index + 1) as usize;
            let cols = h(index + 2) as usize;
            if h(index) != id as i32
                || rows > 4096
                || cols != COLS[id]
                || h(index + 3) as usize != cursor
                || cursor + rows * cols * 4 > data.len()
            {
                return Err("invalid public directory");
            }
            let end = cursor + rows * cols * 4;
            *table = Table {
                bytes: &data[cursor..end],
                cols,
            };
            cursor = end;
        }
        if cursor != data.len()
            || tables[0].len() != 1
            || tables[0].at(0, 1) != 2
            || tables[15].len() != h(12) as usize
            || tables[15].len() > 1024
        {
            return Err("expected one Defect and a complete legal action set");
        }
        Ok(Self {
            tables,
            globals: &data[64..320],
        })
    }

    pub fn global(&self, col: usize) -> i32 {
        i32_at(self.globals, col)
    }
}

#[test]
fn reject_short_and_untrusted() {
    for n in [0, 16, 639, 640, 900] {
        assert!(Frame::read(&vec![0; n]).is_err());
    }
}
