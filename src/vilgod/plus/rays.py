"""Local floor correction, range projection and visibility votes."""

import numpy as np
from numba import njit


@njit(cache=True)
def surface(xyz, g):
    # Local floor samples from Patchwork++, one low sample per cell.
    # Ignore isolated minima by taking a neighborhood median.
    a = np.full((204, 204), 1000.0)
    n = np.zeros((204, 204), np.int32)
    for k in range(len(xyz)):
        if not g[k]:
            continue
        x, y, z = xyz[k]
        i = int(np.floor(x)) + 102
        j = int(np.floor(y)) + 102
        if 0 <= i < 204 and 0 <= j < 204:
            n[i, j] += 1
            if z < a[i, j]:
                a[i, j] = z
    z0 = np.full_like(a, 1000.0)
    buf = np.empty(9)
    for i in range(1, 203):
        for j in range(1, 203):
            t = 0
            for u in range(i - 1, i + 2):
                for v in range(j - 1, j + 2):
                    if n[u, v] >= 2:
                        buf[t] = a[u, v]
                        t += 1
            if t < 4:
                continue
            ar = np.sort(buf[:t])
            if ar[t - 2] - ar[1] > 0.22:
                continue
            h = ar[t // 2]
            if n[i, j] >= 2 and abs(a[i, j] - h) < 0.12:
                h = 0.55 * a[i, j] + 0.45 * h
            z0[i, j] = h
    both = g.copy()
    for k in range(len(xyz)):
        x, y, z = xyz[k]
        i = int(np.floor(x)) + 102
        j = int(np.floor(y)) + 102
        if not (1 <= i < 203 and 1 <= j < 203) or z0[i, j] > 900:
            continue
        r = np.sqrt(x * x + y * y)
        h = z - z0[i, j]
        if g[k] and h > max(0.13, 0.22 - 0.00125 * r):
            both[k] = 0
        if not g[k] and abs(h - 0.02) < 0.045 and n[i, j] >= 3:
            both[k] = 1
    return both


@njit(cache=True)
def project(x, y, z, A, beams):
    u = x * A[0, 0] + y * A[0, 1] + z * A[0, 2] + A[0, 3]
    v = x * A[1, 0] + y * A[1, 1] + z * A[1, 2] + A[1, 3]
    w = x * A[2, 0] + y * A[2, 1] + z * A[2, 2] + A[2, 3]
    rr = u * u + v * v
    ang = np.arctan2(w, np.sqrt(rr))
    if ang < beams[0] - 0.004 or ang > beams[-1] + 0.004:
        return -1, 0, 0.0
    k = np.searchsorted(beams, ang)
    if k == len(beams) or (k > 0 and ang - beams[k - 1] < beams[k] - ang):
        k -= 1
    if abs(ang - beams[k]) > 0.0035:
        return -1, 0, 0.0
    ix = int((np.arctan2(v, u) / np.pi + 1) * 1325) % 2650
    return k, ix, np.sqrt(rr + w * w)


@njit(cache=True)
def rays(xyz, A, beams):
    im = np.full((64, 2650), 999.0, np.float32)
    for x, y, z in xyz:
        i, j, r = project(x, y, z, A, beams)
        if i >= 0 and r < im[i, j]:
            im[i, j] = r
    return im


@njit(cache=True)
def vote(xyz, cl, im, A, beams, counts):
    for k in range(len(xyz)):
        q = cl[k]
        if q < 0 or k % 2:
            continue
        x, y, z = xyz[k]
        i, j, r = project(x, y, z, A, beams)
        if i < 0 or r < 2:
            continue
        lo = 999.0
        hi = 0.0
        n = 0
        for jj in range(j - 1, j + 2):
            a = im[i, jj % 2650]
            if a < 990:
                lo = min(lo, a)
                hi = max(hi, a)
                n += 1
        if n < 2 or hi - lo > 0.65 + 0.018 * r:
            continue
        tol = 0.19 + 0.004 * r
        if lo > r + tol:
            counts[q, 0] += 1
        elif lo >= r - tol and hi <= r + tol:
            counts[q, 1] += 1
        else:
            counts[q, 2] += 1


@njit(cache=True)
def ground_box(xyz, mask, b):
    # Local cells close to the visible footprint, robust median of per-cell means.
    floor = np.zeros((204, 204))
    n = np.zeros((204, 204), np.int32)
    for k in range(len(xyz)):
        if not mask[k]:
            continue
        x, y, z = xyz[k]
        i = int(np.floor(x)) + 102
        j = int(np.floor(y)) + 102
        if 0 <= i < 204 and 0 <= j < 204:
            n[i, j] += 1
            floor[i, j] += z
    ret = b.copy()
    for k in range(len(b)):
        x, y, z, l, w, h, yaw = b[k]
        i = int(np.floor(x)) + 102
        j = int(np.floor(y)) + 102
        if not (4 <= i < 200 and 4 <= j < 200):
            continue
        v = np.empty(81)
        t = 0
        for u in range(i - 3, i + 4):
            for r in range(j - 3, j + 4):
                if n[u, r] < 3 or (i - u) ** 2 + (j - r) ** 2 > max(
                    4.0, min(10.0, l * l * 0.25 + 2)
                ):
                    continue
                v[t] = floor[u, r] / n[u, r]
                t += 1
        if t < 4:
            continue
        vals = np.sort(v[:t])
        if vals[int(t * 0.8)] - vals[int(t * 0.2)] > 0.24:
            continue
        plane = vals[t // 2]
        delta = z - 0.5 * h - plane
        if 0.025 < delta < 0.68:
            # Keep the observed roof and allow a small clearance.
            dz = min(0.5, delta - 0.02)
            ret[k, 2] -= 0.5 * dz
            ret[k, 5] += dz
    return ret
