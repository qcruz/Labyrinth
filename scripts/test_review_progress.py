"""Small synthetic checks for the read-only progress review."""
from copy import deepcopy
import unittest

from scripts.review_progress import blocks, controls, summary


def history():
    return [dict(epoch=i, head_target="direction_fingerprint_v1",
                 head_inputs="test", reward_target="immediate_environment_step_v1",
                 control_counts_scope="block",
                 controls={"TextProd":{"«submit»":(i-1)%10+1}},
                 head_alignment=dict(value_target="forward_net_per_action_64_256_v1",
                                     n_transitions=1, n_correct=0, n_wrong=1,
                                     n_first_correct=0, exact_matches=0, forced_submits=0,
                                     empty_submits=0, output_chars=1, extra_chars=0,
                                     value_baseline_samples=0,
                                     wm_growth_rate=.4, mean_intrinsic_reward=.01),
                 behavior={}) for i in range(1,24)]


class ReviewTests(unittest.TestCase):
    def test_partial_and_block_counters(self):
        rows = blocks(history())
        self.assertEqual(rows[-1]["epoch"],20)
        self.assertEqual(controls(rows)["submit"],20)
        rows[-1]["controls"]["TextProd"]["«submit»"] += 1
        with self.assertRaises(ValueError):
            controls(rows)

    def test_reject_mixed_windows(self):
        rows = history()
        rows[3]["head_inputs"] = "changed"
        with self.assertRaises(ValueError):
            blocks(rows)
        with self.assertRaises(ValueError):
            blocks(history()[1:])

    def test_growth_reward_clipped_before_weighting(self):
        a = history()[0]
        b = deepcopy(a)
        b["head_alignment"].update(n_transitions=3, wm_growth_rate=.6,
                                   mean_intrinsic_reward=.03)
        result = summary([a,b])
        self.assertAlmostEqual(result["growth_bonus_estimate"],.0075)
        self.assertAlmostEqual(result["direction_reward_estimate"],.0175)
        self.assertIsNone(result["reward_corr"])

    def test_restart_and_partial_window(self):
        rows = history()[:20]
        for row in rows[5:]:
            row["controls"]["TextProd"] = {"«writeTop»": (row["epoch"]-6)%10+1}
        self.assertEqual(controls(rows), {"submit":5, "writeTop":15})
        self.assertEqual(controls(rows[10:], rows[9]), {"writeTop":10})
        with self.assertRaisesRegex(ValueError, "E11"):
            controls(rows[10:])

    def test_restart_can_have_larger_total(self):
        rows = history()[:2]
        rows[1]["head_alignment"]["n_transitions"] = 3
        rows[1]["controls"]["TextProd"] = {"«writeTop»":3}
        self.assertEqual(controls(rows), {"submit":1,"writeTop":3})

    def test_reject_negative_delta_even_when_totals_match(self):
        rows = history()[:2]
        rows[1]["controls"]["TextProd"] = {"«writeTop»":2}
        with self.assertRaisesRegex(ValueError, "E2"):
            controls(rows)
