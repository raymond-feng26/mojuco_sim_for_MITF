import unittest

from h1_contact_audit_plan import AUDIT_CASES, AUDIT_VARIANTS, build_audit_schedule
from h1_final_replication_plan import (
    MASS_ENDPOINT_CONDITIONS,
    SIZE_YAW0_CONDITIONS,
    build_mass_endpoint_schedule,
    build_size_yaw0_schedule,
)
from h1_mass_boundary_plan import MASS_CONDITIONS, build_mass_boundary_schedule


class ContactAuditPlanTests(unittest.TestCase):
    def test_seven_cases_by_three_variants_produce_21_unique_runs(self):
        schedule = build_audit_schedule()
        self.assertEqual(len(AUDIT_CASES), 7)
        self.assertEqual(len(AUDIT_VARIANTS), 3)
        self.assertEqual(len(schedule), 21)
        keys = {(case.identifier, variant.identifier) for case, variant in schedule}
        self.assertEqual(len(keys), 21)

    def test_variants_isolate_yaw_and_timestep_interventions(self):
        variants = {item.identifier: item for item in AUDIT_VARIANTS}
        self.assertIsNone(variants["baseline"].forced_block_yaw_deg)
        self.assertIsNone(variants["baseline"].timestep_s)
        self.assertEqual(variants["yaw0"].forced_block_yaw_deg, 0.0)
        self.assertIsNone(variants["yaw0"].timestep_s)
        self.assertIsNone(variants["dt1ms"].forced_block_yaw_deg)
        self.assertEqual(variants["dt1ms"].timestep_s, 0.001)
        self.assertEqual(variants["dt1ms"].control_decimation, 20)


class MassBoundaryPlanTests(unittest.TestCase):
    def test_three_masses_use_new_matched_seeds(self):
        schedule = build_mass_boundary_schedule()
        self.assertEqual([item.mass_kg for item in MASS_CONDITIONS], [0.60, 0.75, 0.90])
        self.assertEqual(len(schedule), 3)
        self.assertTrue(all(item.block_side_m == 0.60 for item in schedule))
        self.assertTrue(all(item.seed_start == 2000 for item in schedule))
        self.assertTrue(all(item.num_trials == 30 for item in schedule))
        self.assertEqual(
            [item.condition_token for item in schedule],
            ["m0p60kg", "m0p75kg", "m0p90kg"],
        )


class FinalReplicationPlanTests(unittest.TestCase):
    def test_mass_endpoints_match_the_boundary_seed_batch(self):
        schedule = build_mass_endpoint_schedule()
        self.assertEqual(schedule, MASS_ENDPOINT_CONDITIONS)
        self.assertEqual([item.mass_kg for item in schedule], [0.50, 1.00])
        self.assertEqual(
            [item.condition_token for item in schedule],
            ["m0p50kg", "m1p00kg"],
        )
        self.assertTrue(all(item.block_side_m == 0.60 for item in schedule))
        self.assertTrue(all(item.seed_start == 2000 for item in schedule))
        self.assertTrue(all(item.num_trials == 30 for item in schedule))

    def test_size_yaw0_plan_is_the_three_5kg_middle_height_controls(self):
        schedule = build_size_yaw0_schedule()
        self.assertEqual(schedule, SIZE_YAW0_CONDITIONS)
        self.assertEqual([item.block_side_m for item in schedule], [0.40, 0.60, 0.80])
        self.assertTrue(all(item.block_mass_kg == 5.0 for item in schedule))
        self.assertTrue(all(item.height_case == "u14p5_p29" for item in schedule))
        self.assertTrue(all(item.forced_block_yaw_deg == 0.0 for item in schedule))
        self.assertTrue(all(item.seed_start == 1000 for item in schedule))
        self.assertTrue(all(item.num_trials == 30 for item in schedule))


if __name__ == "__main__":
    unittest.main()
