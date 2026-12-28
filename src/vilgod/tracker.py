import numpy as np

from src.dataclass.objects import Detection, Track
from src.utils import tracking_utils


class Tracker():
    def __init__(self, name, track_cfg) -> None:
        self.name = name
        self.cfg = track_cfg
        self.tracks: list[Track] = []
        self.mode = self.cfg.mode
        self.assignment_fn = getattr(tracking_utils, self.cfg.assignment.method)
        self.next_tid = 0        
        
    def __len__(self):
        return len(self.tracks)

    def next_track_id(self):
        tid_ = self.next_tid
        self.next_tid += 1
        return tid_
    
    @property
    def tracks_active(self):
        return [track for track in self.tracks if track.active]

    @property
    def tracks_valid(self):
        return [track for track in self.tracks if track.valid]
    
    def next(self, detection_list: 'list[Detection]', frame_index: int):      
        active = self.tracks_active
        for track in active:
            track.predict()

        assigned = np.full(len(active), -1, dtype=int)
        claimed = np.zeros(len(detection_list), dtype=bool)
        if active and len(detection_list):
            previous = [track.detections[-1] for track in active]
            last = np.array([d.cluster_mass_center for d in previous])
            centers = np.array([d.cluster_mass_center for d in detection_list])
            tracks = np.array([track.current_prediction for track in active])
            detections = centers
            radius = None
            if self.mode == 'bounding_box':
                detections = np.array([d.bounding_box for d in detection_list])
            elif self.assignment_fn is tracking_utils.assign_detections_greedy:
                # The 5 m fallback is relative to the last cluster, not the forecast.
                shift = np.linalg.norm(last[:, :2].astype(float) - tracks[:, :2], axis=1)
                radius = max(self.cfg.assignment.max_distance, 5.0001 + shift.max())

            pairs, mask, _ = self.assignment_fn(detections, tracks, candidate_radius=radius,
                                                **self.cfg.assignment)
            d, t = pairs.T
            a = np.array([len(det.cluster_points) for det in detection_list])[d]
            b = np.array([len(det.cluster_points) for det in previous])[t]
            similar = np.minimum(a, b) / np.maximum(a, b) > 0.7
            delta = centers[d] - last[t]
            distance = np.linalg.norm(delta, axis=1)
            # Match the scalar norm's rounding at the strict fallback boundary.
            for k in np.flatnonzero(np.abs(distance - 5) < 1e-4):
                distance[k] = np.linalg.norm(delta[k])
            accepted = mask[d] | (similar & (distance < 5))
            assigned[t[accepted]] = d[accepted]
            claimed[d[accepted]] = True

        for track, idx in zip(active, assigned):
            if idx >= 0:
                track.update(detection_list[idx], frame_index)
            else:
                self._miss(track, frame_index)

        for idx in np.flatnonzero(~claimed):
            track = Track(self.next_track_id(), self.mode)
            track.init(detection_list[idx], frame_index)
            self.tracks.append(track)

    def _miss(self, track, frame_index):
        if track.n_missed >= self.cfg.max_missed:
            track.finalize()
        else:
            track.update(None, frame_index)

    def finish(self):
        for track in self.tracks_active:
            track.finalize(self.cfg)