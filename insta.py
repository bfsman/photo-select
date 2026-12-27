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
    presets, colors = preset_scores(lab, grid, w/h)
    return dict(presets=presets, colors=colors, style=style, light_map=unit(grid-grid.mean()), edges=unit(edges),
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


PRESETS = {
    "화이트톤 청순": "밝고 부드러운 빛과 옅은 색감",
    "필름·빈티지": "따뜻한 색감과 부드러운 그림자",
    "호텔 웨딩": "금빛 조명과 좌우 균형, 뚜렷한 명암",
    "자연광 야외": "맑은 밝기와 초록빛 또는 푸른 배경",
    "시네마틱": "깊은 그림자와 강한 명암, 가로 구도",
    "흑백 화보": "무채색과 풍부한 명암",
}


def preset_scores(lab, grid, aspect):
    """Visual heuristics only. No venue detection or image editing."""
    l, a, b = cv2.split(lab)
    a, b = a-128, b-128
    lo, mid, hi = np.percentile(l, [10, 50, 90])
    chroma = np.hypot(a, b).mean()
    outdoors = np.mean((a < -7) | ((b < -9) & (a < 6)))
    imbalance = np.abs(grid-grid[:, ::-1]).mean()

    def near(value, target, width):
        return float(np.exp(-.5*((value-target)/width)**2))

    warm = near(b.mean(), 13, 10)
    strong = near(hi-lo, 175, 65)
    soft = near(hi-lo, 95, 55)
    scores = {
        "화이트톤 청순": .45*near(mid, 208, 42) + .30*near(chroma, 6, 13) + .25*soft,
        "필름·빈티지": .4*warm + .25*near(lo, 65, 38) + .2*soft + .15*near(chroma, 18, 14),
        "호텔 웨딩": .3*warm + .25*near(imbalance, 0, 36) + .25*strong + .2*near(mid, 115, 47),
        "자연광 야외": .4*min(1, outdoors/.25) + .35*near(mid, 175, 48) + .25*near(hi, 230, 36),
        "시네마틱": .35*near(lo, 20, 30) + .3*strong + .2*near(mid, 92, 45) + .15*min(1, aspect/1.78),
        "흑백 화보": .65*near(chroma, 0, 5) + .35*strong,
    }
    colors = dict(zip(PRESETS, [near(chroma,6,13), .6*warm+.4*near(chroma,18,14),
                                warm, min(1,outdoors/.25), near(chroma,18,16), near(chroma,0,5)]))
    return {name: round(float(score)*100, 2) for name, score in scores.items()}, colors


DEFAULT_MIX = [40, 30, 0, 0, 20, 10]


def allocate(weights, count):
    """Largest remainder with ties resolved in display order."""
    if (len(weights) != len(PRESETS) or any(type(w) is not int or w < 0 for w in weights)
            or sum(weights) != 100):
        raise ValueError("감성 비율의 합은 100%여야 합니다.")
    parts = [w*count // 100 for w in weights]
    order = sorted(range(len(weights)), key=lambda i: -(weights[i]*count % 100))
    for i in order[:count-sum(parts)]:
        parts[i] += 1
    return parts


def pick_mix(records, count, strength, weights):
    from scipy.optimize import linear_sum_assignment

    # Merge overlapping matches so no similar pair can occupy two slots.
    groups = []
    for row in sorted(records, key=lambda r: r['filename']):
        merged, remaining = [row], []
        for group in groups:
            if any(similar(row, other, strength) for other in group):
                merged.extend(group)
            else:
                remaining.append(group)
        groups = remaining + [merged]

    quotas = allocate(weights, min(count, len(groups)))
    slots = [name for name, n in zip(PRESETS, quotas) for _ in range(n)]
    if not slots:
        return [], []

    def score(row, name):
        return row['cards'][name]['score']

    candidates = [{name: max(group, key=lambda r: (score(r, name), r['cards'][name]['style_score']))
                   for name in set(slots)} for group in groups]
    values = [[score(best[name], name) for name in slots] for best in candidates]
    rows, cols = linear_sum_assignment(values, maximize=True)
    assignments = dict(zip(rows, cols))
    for i, group in enumerate(groups):
        selected = i in assignments
        name = slots[assignments[i] if selected else int(np.argmax(values[i]))]
        winner = candidates[i][name]
        for row in group:
            result = "추천" if selected else "추천 수량 초과"
            if row is not winner:
                result = "유사 후보(검토)"
            row.update(row['cards'][name], preset=name,
                       result=result, representative=winner['filename'])
    ranked = sorted(records, key=lambda r: (-r['score'], r['filename']))
    return ranked, [r for r in ranked if r['result'] == '추천']
