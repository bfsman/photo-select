"""Wedding scoring. All model outputs are measurements or proxies, not labels."""
from pathlib import Path
import hashlib
import tempfile
import urllib.request
import cv2
import numpy as np

MODELS = {
    'face_landmarker': '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
    'pose_landmarker_lite': '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a',
}
CAPS = {
    '인물': {'눈 상태':10,'표정 균형':10,'얼굴 각도':5,'신체 비율':5,'얼굴 선명도':5},
    '감성': {'선호 감성':15,'색감':10,'참고 사진':5},
    '구도': {'인물 배치':5,'배경 정돈':5,'포즈':5,'잘림·가림':5},
    '품질': {'선명도':5,'노출':5,'대비':5},
}
FIELDS = [k for group in CAPS.values() for k in group]


def model_bytes(name):
    path = Path(tempfile.gettempdir()) / (name + '.task')
    digest = MODELS[name]
    if path.exists() and path.stat().st_size < 12_000_000:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
    family = name.removesuffix('_lite')
    url = f'https://storage.googleapis.com/mediapipe-models/{family}/{name}/float16/1/{name}.task'
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(12_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f'{name} 모델 파일을 확인해주세요.')
    path.write_bytes(data)
    return data


class Landmarks:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        def base(name):
            return mp.tasks.BaseOptions(model_asset_buffer=model_bytes(name))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base('face_landmarker'), num_faces=2, output_face_blendshapes=True))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base('pose_landmarker_lite'), num_poses=2, output_segmentation_masks=True))

    def measure(self, rgb, gray, boxes):
        # Float mask rows must be aligned for MediaPipe contiguous access.
        pad = (-rgb.shape[1]) % 16
        rgb = cv2.copyMakeBorder(rgb, 0, 0, 0, pad, cv2.BORDER_REPLICATE)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        faces = self.face.detect(image)
        poses = self.pose.detect(image)
        return measurements(gray, boxes, faces, poses, pad)


def clip(x):
    return float(np.clip(x, 0, 1))


def mean(values):
    return float(np.mean(values)) if values else None


def measurements(gray, boxes, faces, poses, pad=0):
    h,w = gray.shape
    centers, mouths, eyes, expressions, angles, focus, cuts = [],[],[],[],[],[],[]
    for landmarks, shapes in zip(faces.face_landmarks, faces.face_blendshapes):
        p = np.array([(v.x*(w+pad),v.y*h) for v in landmarks])
        x,y = p.min(axis=0)
        right,bottom = p.max(axis=0)
        width = right-x
        centers.append(((x+right)/(2*w),(y+bottom)/(2*h)))
        mouths.append((p[13],width))
        cuts.append(float(x>1 and y>1 and right<w-1 and bottom<h-1))
        if width < 32:
            continue
        face = gray[max(0,int(y)):int(bottom),max(0,int(x)):int(right)]
        if face.size:
            focus.append(clip(np.log1p(cv2.Laplacian(cv2.resize(face,(96,96)),cv2.CV_64F).var())/np.log1p(450)))
        s = {c.category_name:c.score for c in shapes}
        eye_line = p[263]-p[33]
        yaw = abs(p[1,0]-(p[33,0]+p[263,0])/2)/max(1,width)
        roll = abs(eye_line[1])/max(1,np.linalg.norm(eye_line))
        angles.append(clip(1-max(0,yaw-.12)*1.6-max(0,roll-.25)*.8))
        if yaw < .27:
            blink = (s['eyeBlinkLeft']+s['eyeBlinkRight'])/2
            eyes.append(clip((.65-blink)/.5))
            asym = abs(s['mouthSmileLeft']-s['mouthSmileRight'])
            expressions.append(clip(1-.55*asym-.35*s['mouthShrugUpper']-.3*s['mouthFunnel']))
    if not centers:
        centers = [((x+a/2)/w,(y+b/2)/h) for x,y,a,b,*_ in
                   sorted(boxes,key=lambda b:-b[2]*b[3])[:2]]
    close = len(mouths)==2 and np.linalg.norm(mouths[0][0]-mouths[1][0]) < .4*mean([v[1] for v in mouths])
    bodies, proportions, stance, backs = [],[],[],[]
    for lm in poses.pose_landmarks:
        for point in lm:
            point.x *= (w+pad)/w
        def visible(i):
            v = lm[i]
            return v.visibility>.55 and v.presence>.55 and 0<v.x<1 and 0<v.y<1
        def mid(i):
            return np.array([(lm[i].x+lm[i+1].x)/2,(lm[i].y+lm[i+1].y)/2])
        if not (visible(11) and visible(12)):
            continue
        shoulder = mid(11)
        bodies.append(shoulder)
        backs.append(lm[11].x < lm[12].x)
        if visible(23) and visible(24):
            hip = mid(23)
            stance.append(clip(1-max(0,abs(hip[0]-shoulder[0])-.06)*3))
            if visible(27) and visible(28):
                leg = np.linalg.norm((mid(27)-hip)*[w,h])
                torso = np.linalg.norm((shoulder-hip)*[w,h])
                proportions.append(clip(1-max(0,abs(leg/max(torso,1)-1.55)-.45)*.7))
        for i in (13,14,15,16,25,26,27,28):
            if lm[i].presence > .8 and .05 < lm[i].x < .95 and .05 < lm[i].y < .95:
                cuts.append(clip(lm[i].visibility))
            if visible(i):
                cuts.append(float(.025<lm[i].x<.975 and .025<lm[i].y<.975))
    if len(bodies)==2:
        stance.append(clip(1-max(0,np.linalg.norm(bodies[0]-bodies[1])-.42)*2))
    location = centers or bodies
    placement = None
    if location:
        x,y = np.mean(location,axis=0)
        placement = clip(1-2*min(abs(x-t) for t in (1/3,.5,2/3))-1.6*abs(y-.39))
    silhouette = False
    masks = poses.segmentation_masks or []
    if masks:
        mask = np.maximum.reduce([m.numpy_view().reshape(h, w+pad)[:, :w] for m in masks])>.5
    else:
        mask = np.zeros_like(gray,dtype=bool)
    if mask.any() and (~mask).any():
        foreground = np.median(gray[mask])
        silhouette = foreground<65 and np.median(gray[~mask])-foreground>65
    else:
        mask[h//5:4*h//5,w//5:4*w//5] = True
    clutter = cv2.Canny(gray,80,160)[~mask]
    background = clip(1-clutter.mean()/65) if clutter.size else None
    exception = ('키스 추정' if close else '실루엣 추정' if silhouette else
                 '뒷모습 추정' if backs and all(backs) and not mouths else '')
    return dict(auto_scene=exception, metrics={
        '눈 상태':min(eyes) if eyes else None, '표정 균형':mean(expressions),
        '얼굴 각도':mean(angles),'신체 비율':mean(proportions),'얼굴 선명도':mean(focus),
        '인물 배치':placement,'배경 정돈':background,'포즈':mean(stance),'잘림·가림':mean(cuts),
        '선명도':clip(np.log1p(cv2.Laplacian(gray,cv2.CV_64F).var())/np.log1p(800)),
        '노출':clip(1-abs(gray.mean()-130)/125),'대비':clip(gray.std()/75)})


def calculate(row, name, reference=None, manual=False):
    metrics = row['metrics'].copy()
    scene = '직접 지정' if manual else row['auto_scene']
    if scene:
        for key in ('눈 상태','표정 균형','얼굴 각도','얼굴 선명도'):
            metrics[key] = None
    if '실루엣' in scene:
        metrics['노출'] = None
    preference = reference if name=='내 참고 사진' else row['presets'][name]/100
    color = row['colors'].get(name)
    if name=='내 참고 사진':
        color = row['reference_color']
    metrics.update({'선호 감성':preference, '색감':color, '참고 사진':reference})
    parts, fields = {}, {}
    for category, weights in CAPS.items():
        valid = {k:w for k,w in weights.items() if metrics[k] is not None}
        fields.update({k:round(metrics[k]*w,2) if k in valid else None for k,w in weights.items()})
        if valid:
            parts[category] = round(sum(metrics[k]*w for k,w in valid.items())*sum(weights.values())/sum(valid.values()),2)
        else:
            parts[category] = None
    possible = sum(sum(CAPS[k].values()) for k,v in parts.items() if v is not None)
    total = round(sum(v for v in parts.values() if v is not None)*100/possible,2)
    eye = metrics['눈 상태']
    note = scene or ('눈 감김 의심' if eye is not None and eye<.35 else
                     '눈 상태 미측정' if eye is None else '')
    return dict(score=total,style_score=round(parts['감성']*100/30,2),
                quality=round(parts['품질']*100/15,2),판정=note,**parts,**fields)
