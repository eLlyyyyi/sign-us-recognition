"""Landmark ordering and frame features for the KSL/ASL rel144 models."""

import numpy as np


POSE_POINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
FACE_POINTS = (105, 334, 33, 133, 362, 263, 61, 291, 13, 14)
FACE_OFFSETS_291 = (1, 4, 6, 7, 10, 11, 14, 15, 16, 17)
POINT_COUNT = 61
FEATURE_COUNT = 144
ANGLE_COUNT = 34
N, LS, RS, LE, RE, LW, RW, LH, RH = range(42, 51)
ARM_ANGLES = ((LS, LE, LW), (RS, RE, RW), (LH, LS, LE), (RH, RS, RE))
HAND_CHAINS = [(0, first, first + 1, first + 2, first + 3) for first in (1, 5, 9, 13, 17)]
HAND_ANGLES = [chain[i:i + 3] for chain in HAND_CHAINS for i in range(3)]


def select_landmarks(sequence):
    """Accept selected (T, 183) landmarks or the original (T, 291) layout."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2 or not len(sequence) or sequence.shape[1] not in (183, 291):
        raise ValueError("Expected a nonempty (frames, 183) or (frames, 291) array.")
    if not np.isfinite(sequence).all():
        raise ValueError("Landmark coordinates must be finite.")
    if sequence.shape[1] == 183:
        return sequence
    indices = [*range(42), *(42 + i for i in POSE_POINTS), *(75 + i for i in FACE_OFFSETS_291)]
    return sequence.reshape(-1, 97, 3)[:, indices].reshape(-1, 183)


def from_holistic(result):
    """Select one frame from a MediaPipe Holistic result, zeroing missing groups."""
    groups = (
        (result.left_hand_landmarks, range(21)),
        (result.right_hand_landmarks, range(21)),
        (result.pose_landmarks, POSE_POINTS),
        (result.face_landmarks, FACE_POINTS),
    )
    return np.asarray([
        (group.landmark[i].x, group.landmark[i].y, group.landmark[i].z) if group else (0, 0, 0)
        for group, indices in groups for i in indices
    ], dtype=np.float32).reshape(-1)


def _joint_angles(points, triples):
    a, b, c = points[:, triples].transpose(2, 0, 1, 3)
    u, v = a - b, c - b
    u_norm, v_norm = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    valid = np.any(b != 0, axis=-1) & (u_norm != 0) & (v_norm != 0)
    dot = np.sum(u * v, axis=-1)
    cosines = dot / np.where(valid, u_norm * v_norm, 1.0)
    return np.where(valid, np.arccos(np.clip(cosines, -1, 1)), 0.0)


def frame_features(sequence):
    """Return (T, 144) features and whether fold-specific shoulder scaling is needed."""
    points = select_landmarks(sequence).reshape(-1, POINT_COUNT, 3)
    xy = points[..., :2]
    left_shoulder, right_shoulder = xy[:, LS], xy[:, RS]
    center = (left_shoulder + right_shoulder) / 2
    width = np.linalg.norm(left_shoulder - right_shoulder, axis=-1)
    valid = (left_shoulder != 0).all(axis=-1) & (right_shoulder != 0).all(axis=-1) & (width > 0.001)
    needs_fallback = not valid.any()
    scale = np.where(valid, width, 1.0 if needs_fallback else np.median(width[valid]))[:, None, None]

    left = points[:, :21]
    right = points[:, 21:42]
    angles = (
        _joint_angles(left, HAND_ANGLES),
        _joint_angles(right, HAND_ANGLES),
        _joint_angles(points, ARM_ANGLES),
    )
    hand_detected = [np.any(hand != 0, axis=(1, 2)) for hand in (left, right)]
    upper_body = xy[:, [LW, RW, 12, 33, N]] - center[:, None]
    upper_valid = np.column_stack((
        np.any(points[:, LW] != 0, axis=-1), np.any(points[:, RW] != 0, axis=-1),
        *hand_detected, np.any(points[:, N] != 0, axis=-1),
    ))
    face = xy[:, 51:] - xy[:, N:N + 1]
    face_valid = np.any(points[:, 51:] != 0, axis=-1)
    hands = [
        np.where(detected[:, None, None], hand[:, 1:, :2] - hand[:, :1, :2], 0)
        for hand, detected in zip((left, right), hand_detected)
    ]
    offsets = np.concatenate((np.where(upper_valid[..., None], upper_body, 0),
                              np.where(face_valid[..., None], face, 0), *hands), axis=1)
    normalized = (offsets / scale).reshape(len(points), -1)
    return np.concatenate((*angles, normalized), axis=1).astype(np.float32), needs_fallback


def prepare_input(features, max_frames, fallback_width=None):
    """Keep the last max_frames and right-pad with zero; scale only relative XY."""
    tail = features[-max_frames:]
    padded = np.zeros((max_frames, FEATURE_COUNT), dtype=np.float32)
    padded[:len(tail)] = tail
    if fallback_width is not None:
        padded[:len(tail), ANGLE_COUNT:] /= fallback_width
    return padded
