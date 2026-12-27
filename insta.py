"""Reference-based wedding style matching and representative selection."""
import cv2
import numpy as np


def unit(x):
    x = x.ravel()
    return x / max(float(np.linalg.norm(x)), 1e-6)


def features(rgb, boxes):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    grad = cv2.magnitude(cv2.Sobel(light, cv2.CV_32F, 1, 0),
                         cv2.Sobel(light, cv2.CV_32F, 0, 1))
    grid = cv2.resize(light, (16, 16), interpolation=cv2.INTER_AREA)
    edges = cv2.resize(grad, (8, 8), interpolation=cv2.INTER_AREA)
    faces = sorted(((x / w + a / (2*w), y / h + b / (2*h),
                     np.sqrt(max(0, a*b/(w*h)))) for x, y, a, b, *_ in boxes),
                   key=lambda f: -f[2])[:2]
    faces = sorted(faces)
    # Fixed scales keep a one-photo profile usable. Two faces ordered left to right.
    tone = np.percentile(lab, [10, 50, 90], axis=(0, 1)) / [45, 15, 18]
    layout = cv2.resize(light, (3, 3), interpolation=cv2.INTER_AREA)
    face_grid = np.zeros((2, 3))
    for idx, face in enumerate(faces):
        face_grid[idx] = face
    style = np.r_[tone.ravel(), ((layout-light.mean())/55).ravel(),
                  np.clip(np.log(w/h), -2, 2)*2, np.log1p(grad.mean()),
                  (face_grid/[.32, .32, .18]).ravel()]
    return dict(style=style, light_map=unit(grid-grid.mean()), edges=unit(edges),
                faces=face_grid, aspect=w/h, gray_grid=grid)


def fit(samples):
    bank = np.asarray(samples, dtype=float)
    if (bank.ndim != 2 or bank.shape[1] != 26 or not 1 <= len(bank) <= 50
            or not np.isfinite(bank).all() or np.max(np.abs(bank)) > 100):
        raise ValueError("잘못된 스타일 프로필")
    return np.unique(bank, axis=0)


def match(style, bank):
    # Nearest exemplars preserve distinct bright and dark looks in one profile.
    distances = np.mean((bank-style)**2, axis=1)
    best = np.sort(distances)[:3]
    return float(100 * (.7*np.exp(-best[0]) + .3*np.exp(-best).mean()))


def similar(a, b, strength):
    if abs(np.log(a['aspect']/b['aspect'])) > .22:
        return False
    if np.max(abs(a['gray_grid']-b['gray_grid'])) < 2:
        return True
    light = float(a['light_map'] @ b['light_map'])
    edge = float(a['edges'] @ b['edges'])
    if light > .95 and edge > .87:
        return True
    same_faces = (a['faces'][0, 2] > 0 and b['faces'][0, 2] > 0
                  and np.max(abs(a['faces']-b['faces'])) < .11)
    cutoff = (.93, .85, .76)[strength]
    return .6*light + .4*edge >= cutoff - (.09 if same_faces else 0)


def pick(records, count, strength):
    ranked = sorted(records, key=lambda r: (-r['score'], -r['style_score'], r['filename']))
    winners = []
    for row in ranked:
        winner = next((r for r in winners if similar(r, row, strength)), None)
        if winner is not None:
            row.update(result="유사 후보(검토)", representative=winner['filename'])
        else:
            winners.append(row)
            row.update(result="추천" if len(winners) <= count else "추천 수량 초과",
                       representative=row['filename'])
    return ranked, winners[:count]
