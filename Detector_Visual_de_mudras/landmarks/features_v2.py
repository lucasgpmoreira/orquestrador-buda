"""
Richer, noise-robust geometric features built from raw hand landmarks.

Why this beats raw normalized coordinates:
  - Joint ANGLES (finger curl) and DISTANCE RATIOS are invariant to position,
    scale and in-plane rotation, and they degrade gracefully when MediaPipe
    mis-places a landmark (a 5px jitter barely moves an angle).
  - INTER-HAND features (cross fingertip distances, palm distance/orientation)
    give the classifier a direct signal for two-handed mudras such as
    Dhyana vs Uttarabodhi, which the per-hand-only layout could not express.

Each hand -> a fixed per-hand feature block. Two slots (Right, Left) are
concatenated, then a small inter-hand block is appended. Absent hands -> zeros.
"""

import numpy as np

MID_MCP = 9
WRIST = 0
TIPS = [4, 8, 12, 16, 20]          # thumb, index, middle, ring, pinky tips
MCPS = [1, 5, 9, 13, 17]
PIPS = [2, 6, 10, 14, 18]
DIPS = [3, 7, 11, 15, 19]

# Joints at which to measure curl: (a, b, c) -> angle at b between b->a and b->c.
FINGER_JOINTS = []
for tip, dip, pip, mcp in zip(TIPS, DIPS, PIPS, MCPS):
    FINGER_JOINTS.append((mcp, pip, dip))   # PIP joint curl
    FINGER_JOINTS.append((pip, dip, tip))   # DIP joint curl


def _angle(a, b, c):
    """Angle (rad) at vertex b, formed by b->a and b->c. 3D."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos))


def hand_block(lm):
    """lm: (21,3) raw landmarks -> per-hand feature vector.

    Block = normalized coords (63) + curl angles (10) + tip->wrist dists (5)
            + adjacent-tip spread (4) + thumb-index pinch (1)  = 83 values.
    """
    rel = lm - lm[WRIST]
    scale = np.linalg.norm(rel[MID_MCP])
    if scale < 1e-6:
        scale = 1.0
    reln = rel / scale

    coords = reln.flatten()                                   # 63

    angles = np.array([_angle(lm[a], lm[b], lm[c])
                       for a, b, c in FINGER_JOINTS], dtype=np.float32)  # 10

    tip_wrist = np.array([np.linalg.norm(reln[t]) for t in TIPS],
                         dtype=np.float32)                    # 5

    spread = np.array([np.linalg.norm(reln[TIPS[i]] - reln[TIPS[i + 1]])
                       for i in range(4)], dtype=np.float32)  # 4

    pinch = np.array([np.linalg.norm(reln[4] - reln[8])], dtype=np.float32)  # 1

    return np.concatenate([coords, angles, tip_wrist, spread, pinch]).astype(np.float32)


PER_HAND = 63 + 10 + 5 + 4 + 1          # 83
INTER_DIM = 1 + 1 + 5                    # present-pair, center dist, 5 cross-tip dists
FEAT_DIM = PER_HAND * 2 + INTER_DIM      # 173


def build(coords, present, centers):
    """coords (2,21,3), present (2,), centers (2,2) -> feature vector (FEAT_DIM)."""
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    for slot in range(2):
        if present[slot]:
            feat[slot * PER_HAND:(slot + 1) * PER_HAND] = hand_block(coords[slot])

    inter = np.zeros(INTER_DIM, dtype=np.float32)
    if present[0] and present[1]:
        inter[0] = 1.0
        # distance between the two hand centers, scaled by mean hand size
        c_dist = np.linalg.norm(centers[0] - centers[1])
        # hand size proxy = wrist->mid_mcp in image space, averaged
        s0 = np.linalg.norm(coords[0][MID_MCP, :2] - coords[0][WRIST, :2])
        s1 = np.linalg.norm(coords[1][MID_MCP, :2] - coords[1][WRIST, :2])
        s = max((s0 + s1) / 2, 1e-6)
        inter[1] = c_dist / s
        # cross fingertip distances (right tip vs same left tip), image-space, scaled
        for i, t in enumerate(TIPS):
            d = np.linalg.norm(coords[0][t, :2] - coords[1][t, :2])
            inter[2 + i] = d / s
    feat[PER_HAND * 2:] = inter
    return feat


def build_dataset(npz):
    """npz with coords/present/centers -> X (N, FEAT_DIM)."""
    coords = npz["coords"]
    present = npz["present"]
    centers = npz["centers"]
    X = np.array([build(coords[i], present[i], centers[i])
                  for i in range(len(coords))], dtype=np.float32)
    return X
