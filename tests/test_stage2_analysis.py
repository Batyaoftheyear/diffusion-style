"""Проверка усреднения, общих пар и фиксации итоговых условий."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.stage2.analysis import METRICS, aggregate, paired
from src.stage2.artifacts import common_stats
from src.stage2.generation import freeze_selection
from src.stage2.plan import jobs
from src.stage2.protocol import load_config
from src.io import write_json
from test_stage2 import cohort_fixture


def row(condition, photo, seed, value):
    return dict(case_id=condition, photo_id=photo, seed=seed, **{key:value for key in METRICS})


class AnalysisTests(unittest.TestCase):
    def test_seed_mean_precedes_photo_mean(self):
        rows = [row("a","p1",s,v) for s,v in ((42,0),(123,1),(777,1))]+[row("a","p2",42,0)]
        expected = [dict(r,method="lora",rank=8,scale=.8,schedule="constant",reference_id=None) for r in rows]
        result = aggregate(rows,expected)[0]
        self.assertAlmostEqual(result["metrics"]["dino_cosine"]["mean"],1/3)
        self.assertEqual(result["metrics"]["dino_cosine"]["n_photos"],2)

    def test_paired_uses_only_matching_noise_and_photos(self):
        rows = [row("a","p1",42,.2),row("b","p1",42,.4),
                row("a","p2",42,.1),row("b","p2",42,.5),
                row("b","p1",123,1),row("b","p3",42,1)]
        result = paired(rows,"a","b")
        self.assertEqual((result["n_pairs"],result["n_photos"]),(2,2))
        self.assertEqual(result["seeds"],[42])
        self.assertAlmostEqual(result["delta"]["edge_f1"]["mean"],.3)
        self.assertEqual(result,paired(rows,"a","b"))

    def test_many_seeds_do_not_overweight_one_photo(self):
        rows = [row("a","p1",s,.1) for s in (42,123,777)]+[row("b","p1",s,.2) for s in (42,123,777)]
        rows += [row("a","p2",42,0),row("b","p2",42,.9)]
        self.assertAlmostEqual(paired(rows,"a","b")["delta"]["dino_cosine"]["mean"],.5)

    def test_schedule_plot_compares_the_shared_seed(self):
        rows = [row("constant","p1",42,.4),row("constant","p1",123,1),row("decay","p1",42,.6)]
        stats,n = common_stats(rows,["constant","decay"],"edge_f1")
        self.assertEqual(n,1)
        self.assertEqual([x[0] for x in stats],[.4,.6])

    def test_trained_adapter_allows_new_gpu_but_not_new_training_seed(self):
        import os
        from src.stage2.protocol import training_identity, trained_adapter
        from src.io import file_sha
        c, cohort = load_config(), cohort_fixture()
        cohort["cohort_id"] = "synthetic_adapter_reuse"
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"DIFFUSION_STYLE_HOME": directory}):
            root = Path(directory) / "adapter"
            root.mkdir()
            (root / "pytorch_lora_weights.safetensors").write_bytes(b"synthetic metadata-only fixture")
            with patch("src.io.environment", return_value={"gpu": "fixture_gpu_A"}):
                identity = training_identity(c, cohort, 8)
            write_json(root / "training.json", {"identity": identity, "complete": True,
                       "adapter_sha256": file_sha(root / "pytorch_lora_weights.safetensors")})
            write_json(Path(directory) / "stage2/models/rank_8.json", {"path": "adapter"})
            with patch("src.io.environment", return_value={"gpu": "fixture_gpu_B"}):
                self.assertEqual(trained_adapter(c, 8, cohort)[0], root)
                c["train_seed"] += 1
                with self.assertRaises(ValueError):
                    trained_adapter(c, 8, cohort)

    def test_final_selection_requires_validation_and_detects_changes(self):
        c,cohort=load_config(),cohort_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch("src.stage2.generation.checked_record",return_value=None):
                with self.assertRaises(ValueError):
                    freeze_selection(c,root,cohort)
            self.assertFalse((root/"selection.json").exists())
            for job in jobs(c,cohort,"validation"):
                write_json(root/"records"/f"{job['job_id']}.json",{"fixture":"synthetic CPU test"})
            with patch("src.stage2.generation.checked_record",return_value={"status":"generated"}):
                result=freeze_selection(c,root,cohort)
                self.assertEqual(result["rank"],8)
                write_json(root/"selection.json",{"selection":{"rank":4}})
                with self.assertRaises(ValueError):
                    freeze_selection(c,root,cohort)


if __name__=="__main__":
    unittest.main()
