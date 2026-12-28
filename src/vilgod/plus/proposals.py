"""Inference-only proposal recovery and splitting. Use adjacent frames for support."""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit(cache=True)
def segment(x, pp, idx, offset, R, keep, weighted):
    # Split on compact space-motion modes. Enforce body-height, density-valley and footprint checks.
    nc = len(keep)
    features = np.zeros((nc, 14))
    split = np.zeros(nc, np.bool_)
    piece = np.zeros(len(idx), np.int32)
    for k in range(nc):
        start, end = offset[k], offset[k + 1]
        l = end - start
        mx = 0.0
        my = 0.0
        xx = 0.0
        xy = 0.0
        yy = 0.0
        lo = 1e5
        hi = -1e5
        zmin = 1e5
        zmax = -1e5
        ep = 0.0
        for j in range(start, end):
            i = idx[j]
            u, v, w = x[i]
            mx += u
            my += v
            xx += u * u
            xy += u * v
            yy += v * v
            ep += pp[i]
            z = R[0] * u + R[1] * v + R[2] * w
            lo = min(z, lo)
            hi = max(z, hi)
            zmin = min(w, zmin)
            zmax = max(w, zmax)
        mx /= l
        my /= l
        ep /= l
        ang = 0.5 * np.arctan2(
            2 * (xy - l * mx * my), xx - yy - l * (mx * mx - my * my)
        )
        c = np.cos(ang)
        s = np.sin(ang)
        amin = 1e5
        amax = -1e5
        bmin = 1e5
        bmax = -1e5
        for j in range(start, end):
            u, v, w = x[idx[j]]
            a = (u - mx) * c + (v - my) * s
            b = -(u - mx) * s + (v - my) * c
            amin = min(amin, a)
            amax = max(amax, a)
            bmin = min(bmin, b)
            bmax = max(bmax, b)
        length = amax - amin
        width = bmax - bmin
        features[k, :] = np.array(
            [mx, my, zmin, zmax, hi - lo, length, width, ep, ang, 0.0, 0.0, 0.0, 0.0, l]
        )
        if (
            not keep[k]
            or l < 22
            or length < 0.85
            or length > 3.1
            or width > 1.55
            or hi - lo < 1.10
            or hi - lo > 2.32
            or abs(mx) > 53
            or abs(my) > 23
        ):
            continue
        # 2-means initialized along the principal axis. PP supplies a motion coordinate.
        center = np.array(
            [
                [mx - 0.3 * length * c, my - 0.3 * length * s, ep],
                [mx + 0.3 * length * c, my + 0.3 * length * s, ep],
            ]
        )
        sums = np.zeros((2, 4))
        pmin = np.zeros(2)
        pmax = np.zeros(2)
        for it in range(7):
            sums[:] = 0
            pmin[:] = 100
            pmax[:] = -100
            for j in range(start, end):
                i = idx[j]
                u, v, w = x[i]
                d0 = (
                    (u - center[0, 0]) ** 2
                    + (v - center[0, 1]) ** 2
                    + weighted * (pp[i] - center[0, 2]) ** 2
                )
                d1 = (
                    (u - center[1, 0]) ** 2
                    + (v - center[1, 1]) ** 2
                    + weighted * (pp[i] - center[1, 2]) ** 2
                )
                a = int(d1 < d0)
                piece[j] = a
                sums[a, 0] += u
                sums[a, 1] += v
                sums[a, 2] += pp[i]
                sums[a, 3] += 1
                pmin[a] = min(pmin[a], w)
                pmax[a] = max(pmax[a], w)
            if np.min(sums[:, 3]) < 6:
                break
            for a in range(2):
                center[a] = sums[a, :3] / sums[a, 3]
        if (
            np.min(sums[:, 3]) < max(8, l * 0.12)
            or np.min(pmax - pmin) < 0.88
            or abs(pmin[1] - pmin[0]) > 0.65
        ):
            continue
        dx, dy = center[1, :2] - center[0, :2]
        dist = np.hypot(dx, dy)
        if dist < 0.59 or dist > 2.15:
            continue
        sep = abs(center[0, 2] - center[1, 2])
        valley = 0
        spread = np.zeros(2)
        for j in range(start, end):
            i = idx[j]
            u, v, w = x[i]
            a = piece[j]
            if (
                abs(
                    (u - center[0, 0]) * dx
                    + (v - center[0, 1]) * dy
                    - 0.5 * dist * dist
                )
                < 0.1 * dist * dist
            ):
                valley += 1
            spread[a] += (u - center[a, 0]) ** 2 + (v - center[a, 1]) ** 2
        if np.max(spread / sums[:, 3]) > 0.155:
            continue
        if valley > 0.1 * l and not (weighted > 0 and sep > 0.32):
            continue
        features[k, 9:13] = center[:, :2].copy().reshape(4)
        split[k] = True
    return features, split


def neighbors(feats, poses, j):
    a = feats[j]
    xy = a[:, :2]
    near = np.zeros(len(xy), int)
    for k in (j - 1, j + 1):
        if k < 0 or k == len(feats):
            continue
        T = np.linalg.solve(poses[j], poses[k])
        u = feats[k]
        valid = (u[:, 4] > 0.18) & (u[:, 13] >= 5)
        if not np.any(valid):
            continue
        other = u[valid]
        pts = (
            np.c_[other[:, :2], 0.5 * (other[:, 2] + other[:, 3])] @ T[:2, :3].T
            + T[:2, 3]
        )
        d, ix = cKDTree(pts).query(xy)
        near += (d < np.where(a[:, 7] < 0.65, 0.85, 0.48)) & (
            np.abs(other[ix, 4] - a[:, 4]) < 0.85
        )
    return near


def additions(frame, features, poses, observations, keep, split, emitted, boxes,
              track_ids, labels, score, moving, key):
    # Recover rejected clusters between two observations of the same track.
    new = []
    splitrows = []
    f = features[frame]
    near = neighbors(features, poses, frame) > 0
    plausible = (
        (f[:, 4] > 0.22) & (f[:, 4] < 3.6)
        & (f[:, 5] < 7) & (f[:, 6] < 3)
        & (f[:, 3] > 0.3) & (f[:, 2] < 1.9) & (f[:, 13] >= 6)
    )
    ix = np.flatnonzero(plausible & near & ~keep)
    anchors = []
    for j in [frame - 1, frame + 1]:
        if not 0 <= j < len(poses):
            continue
        q = emitted[j]
        if not len(q):
            continue
        box = boxes[q].copy()
        T = np.linalg.solve(poses[frame], poses[j])
        box[:, :3] = box[:, :3] @ T[:3, :3].T + T[:3, 3]
        box[:, 6] += np.arctan2(T[1, 0], T[0, 0])
        anchors.append((box, q))
    live = boxes[emitted[frame], :2]
    exist = set(track_ids[emitted[frame]])
    if len(anchors) == 2 and len(ix):
        links = [cKDTree(box[:, :2]).query(f[ix, :2]) for box, q in anchors]
        d, u = links[0]
        e, v = links[1]
        left = anchors[0][1][u]
        right = anchors[1][1][v]
        ok = (
            (d < 1.25)
            & (e < 1.25)
            & (track_ids[left] == track_ids[right])
            & (labels[left] == labels[right])
        )
        for z in np.flatnonzero(ok):
            l, r = left[z], right[z]
            tid = track_ids[l]
            if tid in exist:
                continue
            x = anchors[0][0][u[z]].copy()
            x[:6] = 0.5 * (x[:6] + anchors[1][0][v[z], :6])
            if np.any(np.linalg.norm(live - x[:2], axis=1) < 0.55):
                continue
            new.append(
                [frame, *x, labels[l], 0.8 * min(score[l], score[r]), moving[l]]
            )
            exist.add(tid)
    # Split a compact non-vehicle cluster into two pedestrian candidates.
    for k in np.flatnonzero(split & near):
        obj = observations[k]
        if not obj.valid or obj.object_class[key] == "Vehicle":
            continue
        confidence = 0.28 if obj.object_class[key] == "Background" else 0.65 * np.float32(obj.object_class_score[key])
        for center in f[k, 9:13].reshape(2, 2):
            if np.any(np.linalg.norm(live - center, axis=1) < 0.52):
                continue
            x = np.array(
                [
                    *center,
                    0.5 * (f[k, 2] + f[k, 3]),
                    0.85,
                    0.75,
                    np.clip(f[k, 4] + 0.1, 1.52, 2.1),
                    f[k, 8],
                ]
            )
            # A static track can leave the per-detection motion flag unset.
            is_moving = obj.static_track is not None and not obj.static_track
            splitrows.append([frame, *x, 1, confidence, is_moving])
            live = np.vstack([live, center])
    return new, splitrows


def propose(frames, poses, owners, key, frame_ids, boxes, track_ids, labels, score, moving):
    """Use track membership to recover the filter mask before label propagation."""
    ref = np.linalg.inv(poses[0])
    feats = []
    masks = []
    for j, frame in enumerate(frames):
        obs = frame.detections
        keep = np.array([id(obj) in owners for obj in obs], bool)
        indices = [obj.cluster_points_index for obj in obs]
        idx = np.concatenate(indices).astype(np.int32) if indices else np.empty(0, np.int32)
        off = np.r_[0, np.cumsum([len(x) for x in indices])].astype(int)
        vertical = (ref @ poses[j])[2, :3].copy()
        xyz = frame.points[frame.non_ground_mask, :3]
        f, split = segment(xyz, frame.entropy_scores, idx, off, vertical, keep, 0.64)
        masks.append((keep, split))
        feats.append(f)

    emitted = np.split(np.arange(len(boxes)), np.searchsorted(frame_ids, np.arange(1, len(frames))))
    score = score.astype(np.float32)
    recovered, separated = [], []
    for j, (keep, split) in enumerate(masks):
        rows, pairs = additions(j, feats, poses, frames[j].detections, keep, split, emitted, boxes,
                                track_ids, labels, score, moving, key)
        recovered.extend(rows)
        separated.extend(pairs)
    return np.array(recovered + separated, float).reshape(-1, 11)
