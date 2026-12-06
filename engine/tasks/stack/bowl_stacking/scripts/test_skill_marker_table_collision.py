import unittest
import numpy as np
from review_skill_marker_table_collision import clearance, fit_plane, stats


class TableGeometryTest(unittest.TestCase):
    def test_capsule_clearance_uses_radius_and_keeps_invalid_out(self):
        result = stats([-4, 0, 4, 12, None])
        self.assertEqual(result['frames'], 4)
        self.assertEqual(result['envelope']['5']['contact_frames'], 3)
        self.assertEqual(result['envelope']['5']['max_penetration_mm'], 9)
        self.assertEqual(result['envelope']['5']['penetration_over5_frames'], 1)

    def test_finite_surface_and_exact_segment_intersection(self):
        plane = dict(normal=[0, 0, 1], offset=0,
                     polygon=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.assertIsNone(clearance([[[-2, .5, -.3], [-1, .5, -.4]]], plane))
        result = clearance([[[-1, .5, -.3], [1, .5, .1]]], plane)
        self.assertAlmostEqual(result['min_mm'], -100)
        np.testing.assert_allclose(result['point'], [0, .5, -.1], atol=1e-12)
        np.testing.assert_allclose(result['projection'], [0, .5, 0], atol=1e-12)

    def test_tilted_plane_signed_distance(self):
        n = np.array([0, -.1, 1]); n /= np.linalg.norm(n)
        xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        p = dict(normal=n, offset=-.02, polygon=np.c_[xy, (.02-xy@n[:2])/n[2]])
        point = np.array([.5, .5, (.02-.5*n[1])/n[2]])
        lower = point-.012*n
        result = clearance([[point, lower]], p)
        self.assertAlmostEqual(result['min_mm'], -12, places=8)

    def test_plane_rejects_nonplanar_outliers(self):
        rng = np.random.default_rng(14)
        xy = rng.uniform(-.4, .4, (2500, 2))
        z = .025*xy[:, 0]-.015*xy[:, 1]+.006+rng.normal(0, .0008, len(xy))
        points = np.r_[np.c_[xy, z], rng.uniform(-.4, .4, (600, 3))]
        fitted = fit_plane(points)
        residual = np.c_[xy, z]@fitted['normal']+fitted['offset']
        self.assertLess(np.median(abs(residual)), .001)
        self.assertGreater(fitted['normal'][2], .99)


if __name__ == '__main__': unittest.main()
