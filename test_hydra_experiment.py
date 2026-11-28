import unittest

from hydra_experiment import schedule, summarize


class ExperimentTests(unittest.TestCase):
    def test_color_pairs_and_agents_share_streams_independent_of_cohort_order(self):
        jobs = schedule(("hydra_lite", "hydra_search"), ("saboteur", "sprinter"), 4, 99, 2000, {})
        self.assertEqual(len({j["id"] for j in jobs}), 16)
        first = jobs[:4]
        self.assertEqual([j["hydra_color"] for j in first], [1, -1, 1, -1])
        self.assertEqual(first[0]["seed"], first[1]["seed"])
        self.assertNotEqual(first[0]["seed"], first[2]["seed"])
        self.assertEqual([j["seed"] for j in jobs[:8]], [j["seed"] for j in jobs[8:]])
        subset = schedule(("hydra_search",), ("sprinter",), 4, 99, 2000, {})
        self.assertEqual(subset, jobs[12:])
        with self.assertRaises(ValueError):
            schedule(("hydra_lite",), ("saboteur",), 3, 99, 2000, {})

    def test_censoring_is_neither_a_loss_nor_a_completed_duration(self):
        records = [dict(agent="hydra_lite", opponent="saboteur", outcome=outcome, turns=turns, seconds=1)
                   for outcome, turns in (("win", 10), ("loss", 30), ("unfinished", 2000))]
        result, = summarize(records)
        self.assertEqual((result["wins"], result["losses"], result["unfinished"]), (1, 1, 1))
        self.assertEqual(result["win_fraction_all_starts"], 1 / 3)
        self.assertEqual(result["mean_turns_completed_only"], 20)


if __name__ == "__main__":
    unittest.main()
