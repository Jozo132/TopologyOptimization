//! Rigid-mode checks per face-connected component; no floating solid is silently verified.
use crate::{Boundary, Grid, Result};
fn rank(mut gram: [[f64; 6]; 6], n: usize) -> usize {
    let scale = std::array::from_fn::<_, 6, _>(|i| gram[i][i].max(0.).sqrt());
    for i in 0..n {
        for j in 0..n {
            gram[i][j] = if scale[i] > 0. && scale[j] > 0. {
                gram[i][j] / scale[i] / scale[j]
            } else {
                0.
            };
        }
    }
    let mut rank = 0;
    for col in 0..n {
        let pivot = (rank..n).max_by(|a, b| gram[*a][col].abs().total_cmp(&gram[*b][col].abs()));
        let Some(pivot) = pivot else { break };
        if gram[pivot][col].abs() < 1e-8 {
            continue;
        }
        gram.swap(rank, pivot);
        let value = gram[rank][col];
        for entry in gram[rank].iter_mut().take(n).skip(col) {
            *entry /= value;
        }
        let pivot_row = gram[rank];
        for (i, row) in gram.iter_mut().enumerate().take(n) {
            if i != rank {
                let value = row[col];
                for (entry, pivot) in row.iter_mut().zip(pivot_row).take(n).skip(col) {
                    *entry -= value * pivot;
                }
            }
        }
        rank += 1;
        if rank == n {
            break;
        }
    }
    rank
}
fn inspect(
    grid: &Grid,
    active: &mut [bool],
    bc: &Boundary,
    force: Option<&[f64]>,
) -> Result<usize> {
    let mut visited = vec![false; active.len()];
    let mut node_marks = vec![usize::MAX; grid.node_count()];
    let mut queue = Vec::new();
    let mut pruned = 0;
    let mut component = 0;
    for start in 0..active.len() {
        if !active[start] || visited[start] {
            continue;
        }
        queue.clear();
        queue.push(start);
        visited[start] = true;
        let origin = grid.position(grid.cell_nodes(start)[0]);
        let mut gram = [[0.; 6]; 6];
        let mut has_bc = false;
        let mut loaded = false;
        let mut at = 0;
        while at < queue.len() {
            let cell = queue[at];
            at += 1;
            let c = grid.cell_xyz(cell);
            for axis in 0..grid.dimension {
                for sign in [false, true] {
                    let mut next = c;
                    if sign {
                        if next[axis] + 1 >= grid.cells[axis] {
                            continue;
                        }
                        next[axis] += 1;
                    } else {
                        if next[axis] == 0 {
                            continue;
                        }
                        next[axis] -= 1;
                    }
                    let neighbor = grid.cell(next);
                    if active[neighbor] && !visited[neighbor] {
                        visited[neighbor] = true;
                        queue.push(neighbor);
                    }
                }
            }
            for &node in grid.cell_nodes(cell).iter().take(grid.corners()) {
                if node_marks[node] == component {
                    continue;
                }
                node_marks[node] = component;
                if let Some(force) = force {
                    loaded |= force[node * grid.dimension..(node + 1) * grid.dimension]
                        .iter()
                        .any(|v| v.abs() > 1e-20);
                }
                if bc.ids[node] == 0 {
                    continue;
                }
                has_bc = true;
                let p = bc.p(node);
                let position = grid.position(node);
                let r = std::array::from_fn::<_, 3, _>(|a| position[a] - origin[a]);
                for col in 0..grid.dimension {
                    let normal = std::array::from_fn::<_, 3, _>(
                        |a| if a == col { 1. } else { 0. } - p[a * 3 + col],
                    );
                    let mut row = [0.; 6];
                    row[..grid.dimension].copy_from_slice(&normal[..grid.dimension]);
                    if grid.dimension == 3 {
                        row[3] = r[1] * normal[2] - r[2] * normal[1];
                        row[4] = r[2] * normal[0] - r[0] * normal[2];
                        row[5] = r[0] * normal[1] - r[1] * normal[0];
                    } else {
                        row[2] = r[0] * normal[1] - r[1] * normal[0];
                    }
                    let n = if grid.dimension == 3 { 6 } else { 3 };
                    for i in 0..n {
                        for j in 0..n {
                            gram[i][j] += row[i] * row[j];
                        }
                    }
                }
            }
        }
        if force.is_some() && !has_bc && !loaded {
            for cell in &queue {
                active[*cell] = false;
            }
            pruned += queue.len();
        } else {
            let needed = if grid.dimension == 3 { 6 } else { 3 };
            let held = rank(gram, needed);
            if held < needed {
                return Err(format!(
                    "a {}-cell component restrains only {held}/{needed} rigid modes; add fixtures or reconnect its solid cells",
                    queue.len()
                ));
            }
        }
        component += 1;
    }
    Ok(pruned)
}
pub(crate) fn validate(grid: &Grid, active: &[bool], bc: &Boundary) -> Result<()> {
    inspect(grid, &mut active.to_vec(), bc, None).map(|_| ())
}
pub(crate) fn prune(
    grid: &Grid,
    active: &mut [bool],
    bc: &Boundary,
    force: &[f64],
) -> Result<usize> {
    inspect(grid, active, bc, Some(force))
}
