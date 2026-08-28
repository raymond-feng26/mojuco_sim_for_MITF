import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import h5_placement_attribution_04m as sweep


class H5PlacementAttributionTests(unittest.TestCase):
    def test_attribution_schedule_has_thirteen_one_factor_cells(self):
        schedule = sweep.build_schedule("attribution_mild", 30, 5)
        self.assertEqual(len(schedule), 14)
        self.assertEqual(sum(condition.trials for condition in schedule), 395)
        self.assertEqual(schedule[0].active_variable, "none")
        noisy = schedule[1:]
        self.assertEqual(len(noisy), 13)
        self.assertEqual(
            sum(condition.active_variable == "lateral" for condition in noisy),
            5,
        )
        self.assertEqual(
            sum(condition.active_variable == "gap" for condition in noisy),
            4,
        )
        self.assertEqual(
            sum(condition.active_variable == "yaw" for condition in noisy),
            4,
        )

    def test_nominal_draws_reproduce_frozen_task_poses(self):
        condition = sweep.SweepCondition("nominal", "nominal", 0.0, 0.0, 0.0, 1)
        draws = sweep.sample_placement_plan(condition, base_seed=0, trial_index=0)
        for spec in sweep.PLACEMENT_SPECS:
            draw = draws[spec.index]
            np.testing.assert_allclose(draw.actual_pos, spec.nominal_pos, atol=1e-12)
            self.assertEqual(draw.lateral_error_m, 0.0)
            self.assertEqual(draw.gap_m, 0.0)
            self.assertEqual(draw.yaw_error_deg, 0.0)

    def test_all_sampled_poses_obey_seam_geometry(self):
        conditions = sweep.build_schedule("attribution_mild", 30, 5)
        for condition in conditions:
            for trial_index in range(30):
                draws = sweep.sample_placement_plan(condition, 0, trial_index)
                for spec in sweep.PLACEMENT_SPECS:
                    draw = draws[spec.index]
                    yaw = math.radians(draw.yaw_error_deg)
                    half_extent = sweep.rotated_square_half_extent(
                        sweep.nominal.MOVABLE_BLOCK_HALF_SIZE,
                        yaw,
                    )
                    downstream_edge = draw.actual_pos[spec.travel_axis] + half_extent
                    self.assertAlmostEqual(
                        downstream_edge,
                        spec.downstream_seam_m - draw.gap_m,
                        places=10,
                    )

    def test_placement_five_is_lateral_only(self):
        condition = next(
            item
            for item in sweep.build_schedule("attribution_mild", 30, 5)
            if item.identifier == "p5_lateral_02cm"
        )
        for trial_index in range(30):
            draw = sweep.sample_placement_plan(condition, 0, trial_index)[5]
            self.assertLessEqual(abs(draw.lateral_error_m), 0.10)
            self.assertEqual(draw.gap_m, 0.0)
            self.assertEqual(draw.yaw_error_deg, 0.0)
            self.assertAlmostEqual(draw.actual_pos[1], 1.20)
            self.assertAlmostEqual(draw.actual_pos[1] - 0.20, 1.00)
            self.assertAlmostEqual(draw.actual_pos[1] + 0.20, 1.40)

    def test_attribution_cells_change_only_one_placement_and_variable(self):
        schedule = sweep.build_schedule("attribution_mild", 30, 5)[1:]
        for condition in schedule:
            draws = sweep.sample_placement_plan(condition, 0, 0)
            active = [draw for draw in draws.values() if draw.noise_active]
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].placement_index, condition.active_placement)
            for index, draw in draws.items():
                if index != condition.active_placement:
                    self.assertFalse(draw.noise_active)
                    self.assertEqual(draw.lateral_error_m, 0.0)
                    self.assertEqual(draw.gap_m, 0.0)
                    self.assertEqual(draw.yaw_error_deg, 0.0)
                    np.testing.assert_array_equal(
                        draw.actual_pos,
                        np.asarray(sweep.SPEC_BY_INDEX[index].nominal_pos),
                    )
            if condition.active_variable == "lateral":
                self.assertNotEqual(active[0].lateral_error_m, 0.0)
                self.assertEqual(active[0].gap_m, 0.0)
                self.assertEqual(active[0].yaw_error_deg, 0.0)
                spec = sweep.SPEC_BY_INDEX[condition.active_placement]
                self.assertEqual(
                    active[0].actual_pos[spec.travel_axis],
                    active[0].nominal_pos[spec.travel_axis],
                )
            elif condition.active_variable == "gap":
                self.assertEqual(active[0].lateral_error_m, 0.0)
                self.assertGreater(active[0].gap_m, 0.0)
                self.assertEqual(active[0].yaw_error_deg, 0.0)
            elif condition.active_variable == "yaw":
                self.assertEqual(active[0].lateral_error_m, 0.0)
                self.assertEqual(active[0].gap_m, 0.0)
                self.assertNotEqual(active[0].yaw_error_deg, 0.0)

    def test_attribution_draws_are_paired_across_placements(self):
        schedule = sweep.build_schedule("attribution_mild", 30, 5)
        component_by_variable = {
            "lateral": "u_lateral",
            "gap": "u_gap",
            "yaw": "u_yaw",
        }
        for variable, component in component_by_variable.items():
            conditions = [
                condition
                for condition in schedule
                if condition.active_variable == variable
            ]
            values = []
            for condition in conditions:
                draw = sweep.sample_placement_plan(condition, 0, 17)[
                    condition.active_placement
                ]
                values.append(getattr(draw, component))
            self.assertTrue(values)
            self.assertTrue(all(value == values[0] for value in values))

    def test_yaw_only_geometry_has_required_clearance_and_wedge_opening(self):
        condition = next(
            item
            for item in sweep.build_schedule("attribution_mild", 30, 5)
            if item.identifier == "p1_yaw_05deg"
        )
        draw = sweep.sample_placement_plan(condition, 0, 17)[1]
        yaw_rad = math.radians(draw.yaw_error_deg)
        half_size = sweep.nominal.MOVABLE_BLOCK_HALF_SIZE
        expected_shift = sweep.rotated_square_half_extent(half_size, yaw_rad) - half_size
        expected_opening = 2.0 * half_size * abs(math.sin(yaw_rad))
        self.assertEqual(draw.gap_m, 0.0)
        self.assertAlmostEqual(draw.yaw_clearance_shift_m, expected_shift)
        self.assertAlmostEqual(
            draw.actual_pos[sweep.SPEC_BY_INDEX[1].travel_axis]
            - draw.nominal_pos[sweep.SPEC_BY_INDEX[1].travel_axis],
            -expected_shift,
        )
        self.assertAlmostEqual(draw.effective_max_seam_opening_m, expected_opening)

    def test_cli_defaults_to_attribution_suite(self):
        args = sweep.build_parser().parse_args([])
        self.assertEqual(args.suite, "attribution_mild")

    def test_output_guard_rejects_orphaned_and_paused_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "campaign_manifest.json"
            (root / "trials.partial.csv").write_text("orphan\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                sweep.guard_output_directory(root, manifest, resume=False)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "campaign_manifest.json"
            (root / "PAUSED_README.md").write_text("paused\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                sweep.guard_output_directory(root, manifest, resume=False)

    def test_resume_ledger_uses_trial_row_as_commit_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "placements.partial.csv"

            def placement_row(condition_id, trial_index, placement_index):
                row = {field: "" for field in sweep.PLACEMENT_FIELDS}
                row.update(
                    {
                        "condition_id": condition_id,
                        "trial_index": trial_index,
                        "placement_index": placement_index,
                    }
                )
                return row

            committed_key = ("p1_gap_02cm", 0)
            uncommitted_key = ("p1_gap_02cm", 1)
            rows = [
                placement_row(*committed_key, placement_index)
                for placement_index in range(1, 6)
            ] + [
                placement_row(*uncommitted_key, placement_index)
                for placement_index in range(1, 6)
            ]
            sweep.append_rows(path, sweep.PLACEMENT_FIELDS, rows)
            removed = sweep.prune_uncommitted_detail_rows(
                path,
                sweep.PLACEMENT_FIELDS,
                {committed_key},
            )
            self.assertEqual(removed, 5)
            sweep.validate_placement_ledger({committed_key}, path)
            with self.assertRaises(RuntimeError):
                sweep.validate_placement_ledger({uncommitted_key}, path)

            duplicate_path = Path(temp_dir) / "placements_duplicate.partial.csv"
            duplicate_rows = [
                placement_row(*committed_key, placement_index)
                for placement_index in (1, 2, 3, 4, 4)
            ]
            sweep.append_rows(
                duplicate_path,
                sweep.PLACEMENT_FIELDS,
                duplicate_rows,
            )
            with self.assertRaises(RuntimeError):
                sweep.validate_placement_ledger({committed_key}, duplicate_path)


if __name__ == "__main__":
    unittest.main()
