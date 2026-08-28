import math
import unittest

from h1_contact_diagnostics import (
    ContactDiagnostics,
    classify_calf_surface_pair,
    effective_max_seam_opening,
    preserved_control_decimation,
    update_contact_sample,
    update_state_extrema,
)


class SeamOpeningTests(unittest.TestCase):
    def test_zero_yaw_leaves_only_the_sampled_gap(self):
        self.assertAlmostEqual(effective_max_seam_opening(0.8, 0.012, 0.0), 0.012)

    def test_rotated_block_adds_yaw_dependent_wedge(self):
        expected = 0.0012 + 0.8 * math.sin(math.radians(1.895))
        self.assertAlmostEqual(
            effective_max_seam_opening(0.8, 0.0012, -1.895),
            expected,
        )

    def test_half_timestep_preserves_policy_rate_by_doubling_decimation(self):
        self.assertEqual(preserved_control_decimation(10, 0.002, 0.001), 20)
        self.assertEqual(preserved_control_decimation(10, 0.002, 0.002), 10)


class ContactClassificationTests(unittest.TestCase):
    def test_classifies_reversed_calf_block_pair(self):
        self.assertEqual(
            classify_calf_surface_pair(
                "unnamed_calf_collision",
                "RR_calf",
                "test_block_geom",
                "test_block",
            ),
            ("block", "RR_calf"),
        )

    def test_ignores_foot_and_non_target_surfaces(self):
        self.assertIsNone(
            classify_calf_surface_pair(
                "foot_collision",
                "RR_foot",
                "floor",
                "world",
            )
        )


class ContactStatsTests(unittest.TestCase):
    def test_keeps_deepest_contact_and_largest_force(self):
        stats = ContactDiagnostics()
        update_contact_sample(stats, "block", -0.004, 120.0)
        update_contact_sample(stats, "block", -0.011, 80.0)
        update_contact_sample(stats, "platform", 0.001, 25.0)

        self.assertEqual(stats.calf_block_contact_samples, 2)
        self.assertEqual(stats.calf_platform_contact_samples, 1)
        self.assertAlmostEqual(stats.min_calf_block_contact_dist_m, -0.011)
        self.assertAlmostEqual(stats.max_calf_block_penetration_m, 0.011)
        self.assertAlmostEqual(stats.max_calf_block_normal_force_n, 120.0)

    def test_state_extrema_ignore_nonfinite_values(self):
        stats = ContactDiagnostics()
        update_state_extrema(
            stats,
            qacc=[-3.0, float("nan"), 7.0],
            qvel=[float("inf"), -4.0],
            ctrl=[-2.0, 1.0],
        )
        self.assertEqual(stats.max_abs_qacc, 7.0)
        self.assertEqual(stats.max_abs_qvel, 4.0)
        self.assertEqual(stats.max_abs_ctrl, 2.0)


if __name__ == "__main__":
    unittest.main()
