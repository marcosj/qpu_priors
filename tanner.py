from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix


@dataclass(frozen=True)
class TannerModel:
    H: csc_matrix                     # parity-check matrix, shape (num_det, num_errors)
    obs_vec: np.ndarray               # observable flip mask, shape (num_errors,)
    endpoints: list[tuple[int, int]]  # DEM: error -> (u, v) detector pairs (v == -1 for boundary)


def build_tanner_graph(d: int, r: int) -> TannerModel:
    """Build the space-time Tanner graph for a distance-d, r-round repetition code.

    Constructs the parity-check matrix `H` over `(r + 1) * (d - 1)` detectors
    (`r` syndrome rounds plus final data readout) with space-like data-flip,
    time-like measurement-flip, and mid-cycle CX hook error edges. The logical
    observable tracks flips on data qubit 0 (left boundary).

    Args:
        d: Code distance (number of data qubits, `d >= 2`).
        r: Number of noisy syndrome-measurement rounds (`r >= 1`).

    Returns:
        TannerModel containing sparse `H`, logical `obs_vec`, and `endpoints`.
    """
    num_anc = d - 1
    layers = r + 1
    num_det = layers * num_anc      # (r + 1) * (d - 1)

    rows, cols, data = [], [], []
    endpoints = []
    obs_indices = []

    e_idx = 0
    for layer in range(layers):
        for i in range(num_anc):
            u = layer * num_anc + i

            # Left boundary edge (flips logical observable)
            if i == 0:
                rows.append(u)
                cols.append(e_idx)
                data.append(1)
                endpoints.append((u, -1))
                obs_indices.append(e_idx)   # Z_L = Z_0
                e_idx += 1

            # d * (r + 1) space-like edges (data qubit flip) or right boundary edge
            rows.append(u)
            cols.append(e_idx)
            data.append(1)
            if i < num_anc - 1:
                v = u + 1
                rows.append(v)
                cols.append(e_idx)
                data.append(1)
                endpoints.append((u, v))
            else:
                endpoints.append((u, -1))
            e_idx += 1

            # (d - 1) * r time-like edges (measurement flip)
            if layer < layers - 1:
                v = (layer + 1) * num_anc + i
                rows.extend([u, v])
                cols.extend([e_idx, e_idx])
                data.extend([1, 1])
                endpoints.append((u, v))
                e_idx += 1

                # (d - 2) * r diagonal space-time edges (CX hook errors on data qubit i+1)
                if i < num_anc - 1:
                    v_diag = (layer + 1) * num_anc + (i + 1)
                    rows.extend([u, v_diag])
                    cols.extend([e_idx, e_idx])
                    data.extend([1, 1])
                    endpoints.append((u, v_diag))
                    e_idx += 1

    H = csc_matrix((data, (rows, cols)), shape=(num_det, e_idx), dtype=np.uint8)
    obs_vec = np.zeros(e_idx, dtype=np.uint8)
    obs_vec[obs_indices] = 1
    return TannerModel(H, obs_vec, endpoints)


def chunk_stats(
    dets: np.ndarray, endpoints: list[tuple[int, int]]
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute sufficient spin-correlation statistics for one detector chunk.

    Converts binary detectors into `x = 1 - 2 * dets` (`+1` / `-1`) and accumulates
    the sums needed to calibrate edge error rates across multiple chunks.

    Returns:
        Tuple `(num_shots, sum_x, sum_xx)` where `sum_x` has shape `(num_det,)`
        and `sum_xx` has shape `(num_errors,)` (`0.0` on boundary edges).
    """
    x = 1.0 - 2.0 * dets.astype(np.float64)     # 0 -> +1, 1 -> -1
    sum_x = x.sum(axis=0)
    sum_xx = np.array(
        [np.dot(x[:, u], x[:, v]) if v != -1 else 0.0 for u, v in endpoints],
        dtype=np.float64,
    )
    return len(dets), sum_x, sum_xx


def calibrate_from_stats(
    stats_list: list[tuple[int, np.ndarray, np.ndarray]],
    model: TannerModel,
    p_min: float = 1e-6,
    p_max: float = 0.49,
) -> np.ndarray:
    """Estimate per-edge error probabilities from pooled `chunk_stats` outputs.

    Pools shot counts and spin sums across chunks, solves
    `(1 - 2 * p_uv)^2 = <x_u><x_v> / <x_u x_v>` for internal edges, and recovers
    boundary-edge probabilities from the remaining `<x_u>` factor.

    Returns:
        Array of calibrated error probabilities of shape `(num_errors,)`, clipped
        to `[p_min, p_max]`.
    """
    total_shots = sum(s[0] for s in stats_list)
    if total_shots == 0:
        raise ValueError("Cannot calibrate from zero shots")
    mean_x = sum(s[1] for s in stats_list) / total_shots
    mean_xx = sum(s[2] for s in stats_list) / total_shots

    num_det = model.H.shape[0]
    if len(mean_x) != num_det:
        raise ValueError(f"Graph mismatch: stats has {len(mean_x)} dets, model has {num_det}")
    c_edges = np.ones(len(model.endpoints), dtype=np.float64)
    prod_c_internal = np.ones(num_det, dtype=np.float64)
    bnd_edges_at_u = [[] for _ in range(num_det)]

    for e_idx, (u, v) in enumerate(model.endpoints):
        if v == -1:
            bnd_edges_at_u[u].append(e_idx)
            continue
        ratio = (mean_x[u] * mean_x[v]) / max(mean_xx[e_idx], 1e-9)
        c_uv = np.sqrt(np.clip(ratio, 1e-6, 1.0))
        c_edges[e_idx] = c_uv
        prod_c_internal[u] *= c_uv
        prod_c_internal[v] *= c_uv

    for u, b_list in enumerate(bnd_edges_at_u):
        if not b_list:
            continue
        c_bnd_total = np.clip(mean_x[u] / max(prod_c_internal[u], 1e-6), 1e-6, 1.0)
        c_each = c_bnd_total ** (1.0 / len(b_list))
        for e_idx in b_list:
            c_edges[e_idx] = c_each

    return np.clip(0.5 * (1.0 - c_edges), p_min, p_max)
