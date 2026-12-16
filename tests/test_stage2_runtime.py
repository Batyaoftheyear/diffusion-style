"""Повторное применение LoRA после материализации inference-тензоров."""
import unittest
from types import SimpleNamespace
from src.stage2.runtime import inference_call
from src.stage2.schedules import ScaleController, values


class RuntimeTests(unittest.TestCase):
    def test_repeated_lora_jobs_accept_rematerialized_inference_parameters(self):
        import torch
        from diffusers import UNet2DConditionModel
        from peft.tuners.tuners_utils import BaseTunerLayer
        from src.stage2.training import attach_lora
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            u = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                layers_per_block=1, block_out_channels=(32, 32),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                cross_attention_dim=16, norm_num_groups=8, attention_head_dim=4)
            attach_lora(u, 4, ["to_q", "to_k", "to_v", "to_out.0"])
            u.eval()
            pipe = SimpleNamespace(unet=u)
            x, text = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 16)
            # Воспроизводит материализацию параметров hook-ом CPU offload.
            with torch.inference_mode():
                for module in u.modules():
                    if isinstance(module, BaseTunerLayer):
                        for adapters in (module.lora_A, module.lora_B):
                            layer = adapters["style"]
                            layer.weight = torch.nn.Parameter(layer.weight.detach().clone(), requires_grad=False)
            with self.assertRaisesRegex(RuntimeError, "inference tensor outside InferenceMode"):
                u.set_adapters("style", weights=0.5)
            def generate_job(kind, weight):
                with ScaleController(pipe, "lora", values(kind, weight, 3)) as controller:
                    for step in range(3):
                        output = u(x, torch.tensor([5]), encoder_hidden_states=text).sample
                        self.assertTrue(torch.isfinite(output).all())
                        controller.callback(pipe, step, None, {})
                return controller.trace
            first = inference_call(generate_job, "constant", 0.5)
            second = inference_call(generate_job, "increase", 0.8)
            third = inference_call(generate_job, "decay", 0.8)
            self.assertEqual([r["observed_min"] for r in first], [0.5] * 3)
            self.assertEqual([r["observed_min"] for r in second], [0, 0.8, 1.6])
            self.assertEqual([r["observed_max"] for r in third], [1.6, 0.8, 0])
            self.assertFalse(torch.is_inference_mode_enabled())
        finally:
            torch.set_num_threads(old_threads)

    def test_context_covers_pipeline_creation_and_is_restored_on_error(self):
        import torch
        def create_and_fail():
            self.assertTrue(torch.is_inference_mode_enabled())
            parameter = torch.nn.Parameter(torch.ones(1))
            self.assertTrue(parameter.is_inference())
            raise ValueError("pipeline failed")
        with self.assertRaisesRegex(ValueError, "pipeline failed"):
            inference_call(create_and_fail)
        self.assertFalse(torch.is_inference_mode_enabled())
