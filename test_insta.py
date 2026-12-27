import unittest
import numpy as np
import insta


def scene(x, color=(220, 180, 140)):
    image = np.full((128, 128, 3), 30, dtype=np.uint8)
    image[16:112, x:x+40] = color
    return image


class TestInsta(unittest.TestCase):
    def test_preferences(self):
        warm = insta.features(scene(20), [])["style"]
        cool = insta.features(scene(20, (140, 180, 220)), [])["style"]
        for a, b in [(warm, cool), (cool, warm)]:
            bank = insta.fit([a, a])
            self.assertEqual(len(bank), 1)
            self.assertGreater(insta.match(a, bank), insta.match(b, bank))

    def test_groups(self):
        rows = [dict(filename=name, score=score, style_score=score,
                     **insta.features(scene(x), []))
                for name, score, x in [('first', 70, 12), ('best', 99, 14),
                                       ('copy', 99, 14), ('other', 65, 78)]]
        ranked, chosen = insta.pick(rows, 10, 1)
        self.assertEqual([r['filename'] for r in chosen], ['best', 'other'])
        self.assertEqual(rows[0]['representative'], 'best')
        self.assertEqual(len(insta.pick(rows, 1, 1)[1]), 1)

    def test_invalid_profile(self):
        for invalid in [[], [[1]], [[float('nan')]*26], [[0]*26]*51]:
            with self.assertRaises(ValueError):
                insta.fit(invalid)

    def test_preset_rankings(self):
        def scores(low, high, tint=(0, 0, 0)):
            ramp = np.linspace(low, high, 128)[None, :, None]
            rgb = np.broadcast_to(ramp + tint, (128, 128, 3)).astype(np.uint8)
            return insta.features(rgb, [])['presets']

        light = scores(130, 250)
        dark = scores(0, 180)
        warm = scores(55, 185, (22, 0, -18))
        cold = scores(55, 185, (-18, 0, 22))
        green = scores(95, 220, (-30, 10, -35))
        self.assertEqual(set(light), set(insta.PRESETS))
        for name, yes, no in [('화이트톤 청순', light, dark), ('필름·빈티지', warm, cold),
                              ('호텔 웨딩', warm, cold), ('자연광 야외', green, dark),
                              ('시네마틱', dark, light), ('흑백 화보', dark, warm)]:
            self.assertGreater(yes[name], no[name], name)

    def test_mix_rounding(self):
        self.assertEqual(insta.allocate(insta.DEFAULT_MIX, 50), [20, 15, 0, 0, 10, 5])
        for n in range(151):
            q = insta.allocate(insta.DEFAULT_MIX, n)
            self.assertEqual(sum(q), n)
            self.assertEqual(q[2:4], [0, 0])
        with self.assertRaises(ValueError):
            insta.allocate([0]*6, 5)

    def test_mix_global_assignment(self):
        def row(name, x, a, b):
            return dict(insta.features(scene(x), []), filename=name, quality=80,
                        presets=dict(zip(insta.PRESETS, [a,b,0,0,0,0])))
        rows = [row('A', 10, 100, 98), row('B', 78, 90, 4), row('copy', 10, 60, 70)]
        ranked, chosen = insta.pick_mix(rows, 50, 1, [50,50,0,0,0,0])
        self.assertEqual({r['filename']:r['preset'] for r in chosen},
                         {'A':'필름·빈티지', 'B':'화이트톤 청순'})
        self.assertEqual(rows[2]['representative'], 'A')
        self.assertEqual(len(ranked), 3)


class TestCandidateBatch(unittest.TestCase):
    def test_upload_limits(self):
        from types import SimpleNamespace
        from app import batch_error

        files = [SimpleNamespace(name=f'{n}.jpg', size=1024) for n in range(501)]
        self.assertIsNone(batch_error(files[:500]))
        self.assertIsNotNone(batch_error(files))
        self.assertIsNotNone(batch_error([files[0], files[0]]))
        files[0].size = 2 * 1024**3
        self.assertIsNone(batch_error(files[:1]))
        self.assertIsNotNone(batch_error(files[:2]))
