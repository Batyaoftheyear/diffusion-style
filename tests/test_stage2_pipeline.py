"""Интеграция адаптера и расписаний с небольшим ControlNet-пайплайном."""
import tempfile
import unittest
from types import SimpleNamespace


class TinyPipelineTests(unittest.TestCase):
    def test_lora_ip_export_reload_and_callbacks_on_controlnet_pipeline(self):
        import torch
        from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline, UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import get_peft_model_state_dict
        from src.stage2.training import attach_lora
        from src.stage2.schedules import ScaleController, values
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            u = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                block_out_channels=(32,32), down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
                up_block_types=("UpBlock2D","CrossAttnUpBlock2D"), cross_attention_dim=16,
                norm_num_groups=8, attention_head_dim=4)
            control = ControlNetModel.from_unet(u, conditioning_embedding_out_channels=(16,32))
            vae = AutoencoderKL(block_out_channels=(32,32), down_block_types=("DownEncoderBlock2D","DownEncoderBlock2D"),
                up_block_types=("UpDecoderBlock2D","UpDecoderBlock2D"), norm_num_groups=8,
                latent_channels=4, sample_size=16)
            params = attach_lora(u,4,["to_q","to_k","to_v","to_out.0"])
            opt = torch.optim.AdamW(params,lr=.01)
            x,h = torch.randn(1,4,8,8),torch.randn(1,8,16)
            u(x,torch.tensor([5]),encoder_hidden_states=h).sample.square().mean().backward()
            opt.step()
            pipe = StableDiffusionControlNetPipeline(unet=u,vae=vae,controlnet=control,
                scheduler=DDIMScheduler(),text_encoder=None,tokenizer=None,safety_checker=None,
                feature_extractor=None,requires_safety_checker=False)
            pipe.set_progress_bar_config(disable=True)
            with tempfile.TemporaryDirectory() as directory:
                pipe.save_lora_weights(directory,unet_lora_layers=convert_state_dict_to_diffusers(
                    get_peft_model_state_dict(u,adapter_name="style")),safe_serialization=True)
                pipe.unload_lora_weights()
                pipe.load_lora_weights(directory,adapter_name="style")
                with ScaleController(pipe,"lora",values("decay",.8,3)) as controller:
                    result = pipe(prompt_embeds=h,image=torch.zeros(1,3,16,16),latents=x,
                        height=16,width=16,num_inference_steps=3,guidance_scale=1.0,
                        output_type="latent",callback_on_step_end=controller.callback,callback_on_step_end_tensor_inputs=[])
                self.assertEqual(len(controller.trace),3)
                self.assertEqual(controller.trace[0]["observed_min"],1.6)
                self.assertEqual(controller.trace[-1]["observed_max"],0)
                self.assertTrue(torch.isfinite(result.images).all())
                pipe.unload_lora_weights()
                import gc
                gc.collect()
                ip_weights = {}
                number = 1
                for name in u.attn_processors:
                    if name.endswith("attn1.processor"):
                        continue
                    ip_weights[f"{number}.to_k_ip.weight"] = torch.randn(32,16)*.01
                    ip_weights[f"{number}.to_v_ip.weight"] = torch.randn(32,16)*.01
                    number += 2
                projection = {"proj.weight":torch.randn(64,16)*.01, "proj.bias":torch.zeros(64),
                              "norm.weight":torch.ones(16), "norm.bias":torch.zeros(16)}
                pipe.load_ip_adapter({"image_proj":projection,"ip_adapter":ip_weights},subfolder="",weight_name="synthetic.bin",image_encoder_folder=None)
                with ScaleController(pipe,"ip",values("increase",.6,3)) as ip_controller:
                    result = pipe(prompt_embeds=h,image=torch.zeros(1,3,16,16),latents=x,
                        ip_adapter_image_embeds=[torch.randn(1,1,16)],height=16,width=16,
                        num_inference_steps=3,guidance_scale=1.0,output_type="latent",
                        callback_on_step_end=ip_controller.callback,callback_on_step_end_tensor_inputs=[])
                self.assertEqual([r["observed_min"] for r in ip_controller.trace],[0,.6,1.2])
                self.assertTrue(torch.isfinite(result.images).all())
        finally:
            torch.set_num_threads(old_threads)


if __name__=="__main__":
    unittest.main()
