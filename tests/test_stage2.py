"""Проверки протокола, расписаний и обучения адаптеров."""
import copy
import math
import unittest
from types import SimpleNamespace
import numpy as np
from src.stage2.protocol import load_config, data_settings, validate_splits
from src.stage2.plan import validation_cases, jobs
from src.stage2.schedules import values, ScaleController


def cohort_fixture():
    def row(index, split):
        return {"id": f"image_{index}", "pixel_sha": str(index),
                "prepared_pixel_sha": str(index), "split": split}
    art = [row(i, "train" if i < 64 else "style_validation" if i < 70 else "reference") for i in range(75)]
    return {"art": art, "photos": {"test": [row(i, "test") for i in range(100, 124)],
            "validation": [row(i, "validation") for i in range(200, 206)]},
            "main_reference_id": art[70]["id"]}


class ProtocolTests(unittest.TestCase):
    def test_training_and_generation_randomness_do_not_change_data(self):
        c = load_config()
        original = data_settings(c)
        c["train_seed"] += 1
        c["generation_seeds"] = [5, 6]
        self.assertEqual(original, data_settings(c))
        c["data_seed"] += 1
        self.assertNotEqual(original, data_settings(c))

    def test_validation_cannot_overlap_test(self):
        cohort = cohort_fixture()
        validate_splits(cohort)
        cohort["photos"]["validation"][0] = cohort["photos"]["test"][0]
        with self.assertRaises(ValueError):
            validate_splits(cohort)

    def test_held_out_references_are_not_training_images(self):
        cohort = cohort_fixture()
        cohort["art"][-1] = dict(cohort["art"][0], split="reference")
        with self.assertRaises(ValueError):
            validate_splits(cohort)

    def test_matrix_has_separate_photo_populations(self):
        c, cohort = load_config(), cohort_fixture()
        v, t = jobs(c, cohort, "validation"), jobs(c, cohort, "test")
        self.assertEqual(len(v), 126)
        self.assertEqual(len(t), 312)
        self.assertFalse({r["photo_id"] for r in v} & {r["photo_id"] for r in t})
        self.assertEqual(len({r["job_id"] for r in v + t}), len(v + t))
        references = {r["reference_id"] for r in validation_cases(c, cohort) if r["method"] == "ip"}
        self.assertEqual(len(references), 5)

    def test_equal_average_schedules(self):
        for weight in (0, 0.6, 0.8):
            for kind in ("constant", "increase", "decay"):
                self.assertAlmostEqual(np.mean(values(kind, weight, 30)), weight)
        self.assertEqual(values("increase", 0.6, 30)[0], 0)
        self.assertEqual(values("decay", 0.6, 30)[-1], 0)
        with self.assertRaises(ValueError):
            values("unknown", 1, 30)


class AdapterTests(unittest.TestCase):
    def test_only_lora_updates_and_scheduled_scales_reach_unet(self):
        import torch
        from diffusers import UNet2DConditionModel
        from src.stage2.training import attach_lora
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            u = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                layers_per_block=1, block_out_channels=(32, 32),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                cross_attention_dim=16, norm_num_groups=8, attention_head_dim=4)
            params = attach_lora(u, 4, ["to_q", "to_k", "to_v", "to_out.0"])
            before = {name: p.detach().clone() for name, p in u.named_parameters()}
            x, h = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 16)
            u.enable_gradient_checkpointing()
            u.train()
            opt = torch.optim.AdamW(params, lr=0.01)
            u(x, torch.tensor([5]), encoder_hidden_states=h).sample.square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
            opt.step()
            changed = [name for name, p in u.named_parameters() if not torch.equal(before[name], p)]
            self.assertTrue(changed)
            self.assertTrue(all("lora_" in name for name in changed))
            u.eval()
            pipe = SimpleNamespace(unet=u)
            sequence = values("increase", 0.8, 3)
            with ScaleController(pipe, "lora", sequence) as controller, torch.no_grad():
                for step in range(3):
                    u(x, torch.tensor([5]), encoder_hidden_states=h)
                    controller.callback(pipe, step, None, {})
            self.assertEqual([row["observed_min"] for row in controller.trace], sequence)
            self.assertEqual([row["observed_max"] for row in controller.trace], sequence)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
