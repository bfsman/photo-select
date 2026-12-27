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
