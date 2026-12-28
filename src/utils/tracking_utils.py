import torch
import numpy as np
from numba import njit

from scipy import spatial
from scipy.optimize import linear_sum_assignment
from pcdet.ops.iou3d_nms import iou3d_nms_utils


def box_iou(boxes1, boxes2):
    try:
        boxes1_tensor = torch.tensor(boxes1[:, 0:7], dtype=torch.float).cuda()
        boxes2_tensor = torch.tensor(boxes2[:, 0:7], dtype=torch.float).cuda()
        iou_matrix = iou3d_nms_utils.boxes_iou3d_gpu(boxes1_tensor, boxes2_tensor)
        iou_matrix = iou_matrix.detach().cpu().numpy()
    except:
        boxes1_tensor = torch.tensor(boxes1[:, 0:7], dtype=torch.float).cuda()
        boxes2_tensor = torch.tensor(boxes2[:, 0:7], dtype=torch.float).cuda()
        iou_matrix = iou3d_nms_utils.boxes_iou3d_gpu(boxes1_tensor, boxes2_tensor)
        iou_matrix = iou_matrix.detach().cpu().numpy()
    return iou_matrix


def assign_detections_hungarian(detections, boxes, det_overlap_threshold=None, max_distance=None, weights=None, **kwargs):
    if len(detections) == 0 or len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])
    
    if det_overlap_threshold is not None:
        iou_matrix = box_iou(detections, boxes)
        cost_matrix = np.array(-iou_matrix)
    elif max_distance is not None:
        cost_matrix = spatial.distance.cdist(detections[:, 0:2], boxes[:, 0:2], 'euclidean')
        cost_matrix[cost_matrix > max_distance] = 1e7
    
    if weights is not None:
        cost_matrix = cost_matrix * weights
        
    matched_row_idx, matched_column_idx = linear_sum_assignment(cost_matrix)
    matched_indices = np.hstack((matched_row_idx[None].T, matched_column_idx[None].T))
    matched_indices = np.array(matched_indices)
    overlap = np.zeros(len(detections))
    
    if det_overlap_threshold is not None:
        overlap[matched_indices[..., 0]] = iou_matrix[matched_indices[..., 0], matched_indices[..., 1]]
        mask = overlap >= det_overlap_threshold
    elif max_distance is not None:
        overlap[matched_indices[..., 0]] = cost_matrix[matched_indices[..., 0], matched_indices[..., 1]]
        mask = overlap < max_distance
    
    # np.max(iou_matrix, axis=1) >= det_overlap_threshold

    return matched_indices, mask, overlap


@njit(cache=True)
def _greedy_pairs(order, n_detections, n_tracks):
    used_d = np.zeros(n_detections, np.bool_)
    used_t = np.zeros(n_tracks, np.bool_)
    pairs = np.empty((min(n_detections, n_tracks), 2), np.int64)
    count = 0
    for index in order:
        d, t = index // n_tracks, index % n_tracks
        if not used_d[d] and not used_t[t]:
            used_d[d] = used_t[t] = True
            pairs[count, 0], pairs[count, 1] = d, t
            count += 1
            if count == len(pairs):
                break
    return pairs[:count]


def assign_detections_greedy(detections, boxes, det_overlap_threshold=None, max_distance=None,
                             candidate_radius=None, **kwargs):
    """ Greedy implementation adapted from
        https://github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking
    """

    if det_overlap_threshold is not None:
        raise NotImplementedError
    
    if len(detections) == 0 or len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    cost = spatial.distance.cdist(detections[:, :2], boxes[:, :2])
    flat = cost.ravel()
    if candidate_radius is None:
        order = np.argsort(flat)
    else:
        # Keep every shorter edge, even if a later check rejects the match.
        candidates = np.flatnonzero(flat <= candidate_radius)
        order = candidates[np.argsort(flat[candidates])]
        distances = flat[order]
        # Sorting a subset can change the original quicksort order of ties.
        if np.any(distances[1:] == distances[:-1]):
            order = np.argsort(flat)

    pairs = _greedy_pairs(order, *cost.shape)
    overlap = np.full(len(detections), max_distance + 1, dtype=float)
    d, t = pairs.T
    overlap[d] = cost[d, t]
    return pairs, overlap < max_distance, overlap
