"""ViLGOD++ postprocessing for a complete Waymo sequence."""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from .proposals import propose
from .rays import surface, ground_box, rays, vote

CLASSES = ["Vehicle", "Pedestrian", "Cyclist"]
REF = np.array([[4.5, 1.95, 1.7], [0.88, 0.75, 1.72], [1.95, 0.8, 1.7]])


def load_calibration(root, info):
    """Read the TOP LiDAR extrinsic and beam inclinations from Waymo v2."""
    import pyarrow.parquet as pq

    context = info["metadata"]["context_name"]
    path = root / "lidar_calibration" / (context + ".parquet")
    if not path.is_file():
        raise FileNotFoundError(f"ViLGOD++ requires the Waymo calibration file {path}")
    table = pq.read_table(path, use_threads=False)
    top = np.flatnonzero(table["key.laser_name"].to_numpy() == 1).item()
    extrinsic = table["[LiDARCalibrationComponent].extrinsic.transform"][top].as_py()
    beams = table["[LiDARCalibrationComponent].beam_inclination.values"][top].as_py()
    return np.array(extrinsic).reshape(4, 4), beams


def geometry_score(dims, labels):
    error = np.abs(np.log(np.maximum(0.05, dims) / REF[labels])).mean(1)
    return np.exp(-1.35 * error)


def extent(obj, ego):
    # Refit the instantaneous extent before track-wide size propagation.
    xyz = obj.cluster_points[:, :3]
    rotation = Rotation.from_euler("z", obj.bounding_box[6]).as_matrix()
    center = np.median(xyz, axis=0)
    local = (xyz - center) @ rotation
    lo, hi = local.min(0), local.max(0)
    corners = np.array([[hi[0], lo[1]], [lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]]], np.float32)
    corners = corners @ rotation[:2, :2].T + center[:2]
    # Keep the nearest corner and the measured roof fixed when changing size.
    nearest = np.argmin(np.linalg.norm(corners @ ego[:2, :2].T + ego[:2, 3], axis=1))
    signs = np.array([[-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1]])
    shift = ego[:3, :3] @ rotation * signs[nearest] * 0.5
    dims = [np.linalg.norm(corners[0] - corners[1]) + 0.30,
            np.linalg.norm(corners[0] - corners[3]) + 0.30, np.ptp(xyz[:, 2])]
    return dims, shift


def propagate(boxes, observations, frames, f, labels, tid, points, moving):
    indices = np.flatnonzero(moving)
    if not len(indices):
        return [], np.empty(0)
    fits = [extent(observations[i], frames[f[i]].transform_to_ego) for i in indices]
    dims, shift = map(np.asarray, zip(*fits))
    quality = np.sqrt(points[moving]) * geometry_score(dims, labels[moving])
    ids = tid[moving]
    order = np.argsort(ids, kind="stable")
    groups = [ix for ix in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1) if len(ix) >= 3]
    previous = boxes[moving, 3:6]
    updated = previous.copy()
    for ix in groups:
        top = ix[np.argsort(quality[ix])[-3:]]
        median = np.median(dims[top], axis=0)
        if (median > 0).all():
            updated[ix] = median
    boxes[moving, :3] += np.einsum("ijk,ik->ij", shift, updated - previous)
    boxes[moving, 3:6] = updated
    return groups, quality


def smooth(boxes, poses, frame, moving, groups, quality):
    """Penalize changes in velocity in a common frame with robust residual weights."""
    if not groups:
        return
    f = frame[moving]
    transform = np.linalg.inv(poses[0]) @ poses[f]
    rotation, offset = transform[:, :3, :3], transform[:, :3, 3]
    pos = (rotation @ boxes[moving, :3, None])[:, :, 0] + offset
    for ix in groups:
        dt = np.diff(f[ix]).astype(float)
        a, c = 1 / dt[:-1], 1 / dt[1:]
        b = -a - c
        z = 16 / (dt[1:] + dt[:-1])
        # Lower bands of the weighted second-difference normal matrix.
        penalty = np.zeros((3, len(ix)))
        penalty[0, :-2] += z * a * a
        penalty[0, 1:-1] += z * b * b
        penalty[0, 2:] += z * c * c
        penalty[1, :-2] += z * a * b
        penalty[1, 1:-1] += z * b * c
        penalty[2, :-2] += z * a * c
        weights = np.clip(quality[ix] / quality[ix].mean(), 0.1, 3)
        h = weights
        for _ in range(4):
            band = penalty.copy()
            band[0] += h
            x = solveh_banded(band, pos[ix] * h[:, None], lower=True)
            h = weights / np.maximum(1, np.linalg.norm(x - pos[ix], axis=1) / 0.18)
        pos[ix] = x
    boxes[moving, :3] = np.linalg.solve(rotation, (pos - offset)[:, :, None])[:, :, 0]


def shapes(b, c, t, pts):
    # Pool the upper envelope of observed extents over each predicted track.
    if not len(b):
        return b.copy()
    dims = b[:, 3:6]
    v, p, cy = c == 0, c == 1, c == 2
    key = t * 3 + c
    # Size of most densely observed view. Break ties deterministically.
    idx = np.lexsort((pts, key))
    anchors = idx[np.r_[key[idx[1:]] != key[idx[:-1]], True]]
    peak = dims[anchors][np.searchsorted(key[anchors], key)]
    d = dims + 0.7 * np.maximum(0, np.minimum(peak - dims, [1.8, 0.65, 0.6]))
    # Geometric support for partially visible cars and human-sized clusters.
    car = v & (dims[:, 0] < 6) & (dims[:, 1] < 2.7) & (dims[:, 0] > 1.45)
    d[car] = np.maximum(d[car], [4.15, 1.8, 1.47])
    d[p] = np.clip(
        0.65 * d[p] + 0.35 * np.array([0.85, 0.76, 1.72]),
        [0.68, 0.58, 1.5],
        [1.14, 0.94, 2.1],
    )
    d[cy] = np.clip(d[cy], [1.75, 0.65, 1.5], [2.5, 1.05, 2.15])
    # Bias additional horizontal extent away from LiDAR, along observable faces.
    ang = b[:, 6]
    cs = np.cos(ang)
    sn = np.sin(ang)
    x, y = b[:, :2].T
    r = np.hypot(x, y).clip(min=1)
    align = np.stack([(x * cs + y * sn) / r, (-x * sn + y * cs) / r], 1)
    dl, dw = (
        0.48 * np.maximum(d[:, :2] - dims[:, :2], 0) * np.clip(align * 1.65, -1, 1)
    ).T
    a = b.copy()
    a[:, 0] += dl * cs - dw * sn
    a[:, 1] += dl * sn + dw * cs
    a[:, 2] -= 0.18 * np.maximum(0, d[:, 2] - dims[:, 2])
    a[:, 3:6] = d
    return a


def transform(x, T):
    return np.einsum("ijk,ik->ij", T[:, :3, :3], x) + T[:, :3, 3]


def gaps(b, c, t, f, s, poses, moving):
    idx = np.lexsort((f, t))
    a, k = idx[:-1], idx[1:]
    delta = f[k] - f[a]
    ok = (
        (t[a] == t[k])
        & (delta > 1)
        & (delta <= 4)
        & (c[a] == c[k])
        & (np.minimum(s[a], s[k]) >= 0.35)
    )
    a, k = a[ok], k[ok]
    yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
    glob = transform(b[:, :3], poses[f])
    phi = b[:, 6] + yaw[f]
    diff = (phi[k] - phi[a] + np.pi / 2) % np.pi - np.pi / 2
    ratio = b[k, 3:6] / np.maximum(0.05, b[a, 3:6])
    eligible = (
        (np.abs(diff) < 0.55)
        & (ratio.min(1) > 0.55)
        & (ratio.max(1) < 1.8)
        & (
            np.linalg.norm(glob[a] - glob[k], axis=1)
            < np.where(moving[a], 4 * (f[k] - f[a]), 0.65)
        )
    )
    additions = []
    for gap in (1, 2, 3):
        q = eligible & (f[a] + gap < f[k])
        l = a[q]
        h = k[q]
        j = f[l] + gap
        alpha = gap / (f[h] - f[l])
        box = b[l] + (b[h] - b[l]) * alpha[:, None]
        box[:, :3] = transform(
            glob[l] + (glob[h] - glob[l]) * alpha[:, None], np.linalg.inv(poses[j])
        )
        box[:, 6] = (phi[l] + alpha * diff[q] - yaw[j] + np.pi) % (2 * np.pi) - np.pi
        additions.extend(zip(j, box, c[l], 0.75 * np.minimum(s[l], s[h]), moving[l]))
    first = np.searchsorted(f, np.arange(len(poses) + 1))
    out = [[] for _ in poses]
    for j, x, label, score, move in additions:
        others = b[first[j] : first[j + 1], :2]
        if len(out[j]):
            others = np.vstack([others, [v[0][:2] for v in out[j]]])
        dist2 = np.sum((others - x[:2]) ** 2, axis=1)
        if np.all(dist2 > max(0.48, x[4] * 0.68) ** 2):
            out[j].append((x, label, score, move))
    return out


def stack_gaps(rows):
    return np.array(
        [[j, *x, c, s, m] for j, row in enumerate(rows) for x, c, s, m in row], float
    ).reshape(-1, 11)


def calibrate(b, tid, f, moving, poses, frames, calibration):
    """Vote on motion using TOP returns in nearby frames and adjust box bottoms."""
    extr, beam = calibration
    inv = np.linalg.inv(np.asarray(extr, float))
    beams = np.sort(np.asarray(beam, float))
    if len(beams) != 64:
        raise ValueError("Expected TOP calibration")
    before = np.searchsorted(f, np.arange(len(poses) + 1))
    counts = np.zeros((len(f), 3), np.int64)
    floor = b.copy()
    # Keep a rolling +/-10 frame window, with timestamps in frame units.
    buf = {}
    it = iter(frames)
    for k in range(len(poses) + 10):
        if k < len(poses):
            xyz, num, idx, clusters = next(it)
            xyz = np.ascontiguousarray(xyz[:, :3])
            g = np.zeros(len(xyz), np.uint8)
            g[idx] = 1
            buf[k] = (xyz, num, g, clusters, rays(xyz[:num], inv, beams))
        j = k - 10
        if j < 0:
            continue
        xyz, num, g, clusters, _ = buf[j]
        sl = slice(before[j], before[j + 1])
        if len(clusters) != len(b[sl]):
            raise ValueError("Cluster order differs")
        if len(clusters):
            ng = np.flatnonzero(g == 0)
            both = surface(xyz, g)
            floor[sl] = ground_box(xyz, both, b[sl])
            cl = np.full(len(xyz), -1, np.int32)
            for u, ids in enumerate(clusters):
                cl[ng[ids]] = before[j] + u
            for h in [j - 10, j - 5, j + 5, j + 10]:
                if h in buf:
                    vote(
                        xyz[:num],
                        cl[:num],
                        buf[h][4],
                        inv @ np.linalg.solve(poses[h], poses[j]),
                        beams,
                        counts,
                    )
        buf.pop(j - 10, None)
    free, same, _ = counts.T
    total = free + same
    good = total >= 10
    vis = np.where(good, free / np.maximum(1, total) > 0.4, moving)
    support = np.bincount(tid, weights=good)[tid]
    rate = np.bincount(tid, weights=good & vis)[tid] / np.maximum(1, support)
    dynamic = np.where(support >= 4, rate > 0.25, moving)
    return floor, dynamic


def refine(detector, calibration):
    frames = detector.lidar_frame_list
    info = detector.dataset.sequence_infos
    poses = np.array([frame.pose for frame in frames], float)
    key = detector.cls_key
    owners = {}
    for track in detector.tracker.tracks:
        real = [obj for obj in track.detections if not obj.track_prediction]
        for obj in real:
            owners[id(obj)] = (track.track_id, len(real), len(track))

    # Match the order of evaluate_sequence, excluding synthetic track predictions.
    rows = detector.detection_3d_result_list
    observations = []
    clusters = []
    for frame, row in zip(frames, rows):
        objects = [obj for obj in frame.detections if id(obj) in owners and obj.valid
                   and obj.object_class[key] in CLASSES]
        if [obj.object_class[key] for obj in objects] != list(row["name"]):
            raise ValueError("ViLGOD++ requires the standard Waymo detection pipeline")
        observations.extend(objects)
        clusters.append([obj.cluster_points_index for obj in objects])

    def clouds():
        for frame, meta, ids in zip(frames, info, clusters):
            yield frame.points[:, :3], meta["num_points_of_each_lidar"][0], frame._ground_point_indices, ids

    def cat(field):
        return np.concatenate([row[field] for row in rows])

    f = np.repeat(np.arange(len(rows)), [len(ids) for ids in clusters])
    boxes = cat("boxes_lidar").astype(float)
    labels = np.array([CLASSES.index(name) for name in cat("name")], int)
    score = cat("score").astype(float)
    moving = cat("moving").astype(bool)
    tid, seen, length = np.array([owners[id(obj)] for obj in observations], int).reshape(-1, 3).T
    points = np.array([len(obj.cluster_points) for obj in observations], int)

    # Rank from the original geometry, before resizing or completing any boxes.
    support = np.minimum(1, seen / 12) * (seen / length)
    rank = score * (0.55 + 0.45 * support) * geometry_score(boxes[:, 3:6], labels)
    rank *= np.where(moving, 1.0, 0.88)
    groups, quality = propagate(boxes, observations, frames, f, labels, tid, points, moving)
    fused, dynamic = calibrate(boxes, tid, f, moving, poses, clouds(), calibration)
    shape = shapes(boxes, labels, tid, points)
    use = dynamic & moving
    fused[use, :2] = shape[use, :2]
    fused[use, 3:5] = shape[use, 3:5]
    rank *= np.where(dynamic, 1.0, 0.88)

    gap = stack_gaps(gaps(fused, labels, tid, f, rank, poses, dynamic))
    extra = propose(frames, poses, owners, key, f, boxes, tid, labels, score, moving)
    # Suppress recovered candidates near existing boxes or interpolated gaps.
    z = np.r_[f, gap[:, 0].astype(int)]
    order = np.argsort(z)
    xy = np.vstack([fused[:, :2], gap[:, 1:3]])[order]
    bounds = np.searchsorted(z[order], np.arange(len(frames) + 1))
    keep = np.ones(len(extra), bool)
    for j, row in enumerate(extra):
        i = int(row[0])
        prev = xy[bounds[i]:bounds[i + 1]]
        keep[j] = np.all(np.sum((prev - row[1:3]) ** 2, axis=1) >= 0.5**2)
    extra[:, 9] *= 0.55

    # Smooth only measured moving centers, leaving additions and scores unchanged.
    smooth(fused, poses, f, moving, groups, quality)
    q = np.vstack([gap, extra[keep]])
    f = np.r_[f, q[:, 0].astype(int)]
    order = np.argsort(f, kind="stable")
    bounds = np.searchsorted(f[order], np.arange(len(frames) + 1))
    result = dict(boxes_lidar=np.vstack([fused, q[:, 1:8]]),
                  name=np.array(CLASSES)[np.r_[labels, q[:, 8].astype(int)]],
                  score=np.r_[rank, q[:, 9]], moving=np.r_[dynamic, q[:, 10].astype(bool)])
    return [{k: v[order[lo:hi]] for k, v in result.items()} for lo, hi in zip(bounds, bounds[1:])]
