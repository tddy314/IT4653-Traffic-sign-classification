"""Nhóm cảnh gần nhau rồi tìm validation cân bằng, không đọc test."""

from collections import defaultdict

import numpy as np

from .utils import group, size_group


def near_groups(thumbs):
    # Tương quan độ sáng toàn cảnh và sai khác tuyệt đối, xét cả ID không liền kề.
    flat = np.asarray(thumbs, np.float32).reshape(len(thumbs), -1)
    centered = flat - flat.mean(axis=1, keepdims=True)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)
    pairs = []
    parent = list(range(len(flat)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in np.argwhere(np.triu(unit @ unit.T > 0.94, k=1)).tolist():
        mad = float(np.abs(flat[i] - flat[j]).mean())
        if mad <= 12:
            pairs.append([i, j, round(mad, 3)])
            parent[root(j)] = root(i)
    groups = defaultdict(list)
    for i in range(len(parent)):
        groups[root(i)].append(i)
    return list(groups.values()), pairs


def features(row):
    anns = row["annotations"]
    return [
        int(not anns),
        int(any(size_group(a["box"]) == "small" for a in anns)),
        len(anns),
        *(
            sum(group(a["class_id"]) == g for a in anns)
            for g in ("prohibitory", "danger", "mandatory", "other")
        ),
        *(sum(a["class_id"] == k for a in anns) for k in range(43)),
    ]


def choose_validation(rows, groups, seed=42):
    rng = np.random.default_rng(seed)
    matrix = np.array([features(r) for r in rows])
    target = matrix.sum(0) * 0.1
    best, chosen = np.inf, None
    for _ in range(5000):
        ids = []
        for i in rng.permutation(len(groups)):
            if len(ids) + len(groups[i]) <= 60:
                ids.extend(groups[i])
            if len(ids) == 60:
                break
        if len(ids) != 60:
            continue
        delta = (matrix[ids].sum(0) - target) ** 2 / np.maximum(target, 1)
        score = delta[:7].sum() + 0.03 * delta[7:].sum()
        if score < best:
            best, chosen = score, set(ids)
    if chosen is None:
        raise ValueError("Không tìm được 60 ảnh nguyên nhóm")
    return chosen
