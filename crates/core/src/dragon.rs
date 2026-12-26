//! Time folded into the plane along the Heighway dragon: slice k ↦ cell(k) is a bijection between 2ⁿ
//! slices of time and 2ⁿ equal cells, neighbours stay neighbours, and mass goes to equal mass.

pub struct Dragon {
    pub order: u32,
    pub cells: Vec<[i32; 2]>,
    /// Bounding box, inclusive.
    pub min: [i32; 2],
    pub max: [i32; 2],
}

/// Turn after edge k ≥ 1 of the paper-folding sequence: true is left.
pub fn turns_left(k: u32) -> bool {
    ((k & k.wrapping_neg()) << 1) & k == 0
}

pub fn dragon(order: u32) -> Dragon {
    assert!(order <= 24, "order 0..24");
    let (mut x, mut y, mut d) = (0i32, 0i32, 0u32);
    let (mut min, mut max) = ([i32::MAX; 2], [i32::MIN; 2]);
    let cells = (0..1u32 << order)
        .map(|k| {
            if k > 0 {
                d = (d + if turns_left(k) { 1 } else { 3 }) & 3;
            }
            let [dx, dy] = [[1, 0], [0, 1], [-1, 0], [0, -1]][d as usize];
            // twice the edge midpoint has one odd and one even coordinate: sum and difference are odd
            let (sx, sy) = (2 * x + dx, 2 * y + dy);
            let cell = [(sx + sy - 1) / 2, (sx - sy - 1) / 2];
            for i in 0..2 {
                min[i] = min[i].min(cell[i]);
                max[i] = max[i].max(cell[i]);
            }
            x += dx;
            y += dy;
            cell
        })
        .collect();
    Dragon { order, cells, min, max }
}
