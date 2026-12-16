"""Обучение стилевой LoRA на фиксированных латентах."""
import copy
import io
import time
from pathlib import Path
from ..config import fingerprint, safe_path, work_root
from ..io import atomic_write, file_sha, read_json, write_csv, write_json
from ..preprocessing import load_rgb
from .protocol import load_cohort, training_identity, training_root
from .backup import automatic_backup


def attach_lora(unet, rank, targets):
    from peft import LoraConfig
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=targets,
                               init_lora_weights="gaussian"), adapter_name="style")
    parameters = []
    for name, parameter in unet.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name:
                raise ValueError(f"Unexpected trainable parameter: {name}")
            parameter.data = parameter.data.float()
            parameters.append(parameter)
    if not parameters:
        raise ValueError("No LoRA parameters attached")
    return parameters


def save_torch(path, value):
    import torch
    stream = io.BytesIO()
    torch.save(value, stream)
    atomic_write(path, stream.getvalue())


def frozen_features(c, cohort):
    import torch
    import numpy as np
    from diffusers import AutoencoderKL
    from transformers import CLIPTokenizer, CLIPTextModel
    model = c["base"]["models"]["sd"]
    rows = [r for r in cohort["art"] if r["split"] in ("train", "style_validation")]
    identity = {"cohort_id": cohort["cohort_id"], "model": model, "seed": c["train_seed"],
                "method": "fixed crop; one VAE posterior sample per artwork; CLIP genre caption",
                "code": file_sha(__file__)}
    root = work_root() / "stage2/cache" / fingerprint(identity)[:20]
    path, meta = root / "features.pt", root / "features.json"
    if meta.exists() and path.exists() and read_json(meta)["sha256"] == file_sha(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    kwargs = {"pretrained_model_name_or_path": model["repo"], "revision": model["revision"]}
    tokenizer = CLIPTokenizer.from_pretrained(**kwargs, subfolder="tokenizer")
    encoder = CLIPTextModel.from_pretrained(**kwargs, subfolder="text_encoder", torch_dtype=torch.float16, use_safetensors=True).eval().to("cuda")
    vae = AutoencoderKL.from_pretrained(**kwargs, subfolder="vae", torch_dtype=torch.float16, use_safetensors=True).eval().to("cuda")
    vae.requires_grad_(False)
    encoder.requires_grad_(False)
    result = {}
    for index, row in enumerate(rows):
        image = np.asarray(load_rgb(safe_path(work_root(), row["prepared"])), dtype=np.float32) / 127.5 - 1
        pixels = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to("cuda", dtype=torch.float16)
        tokens = tokenizer(row["caption"], padding="max_length", max_length=tokenizer.model_max_length,
                           truncation=True, return_tensors="pt").input_ids.to("cuda")
        seed = int(fingerprint([c["train_seed"], row["id"], "vae"])[:8], 16)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            latent = vae.encode(pixels).latent_dist.sample(generator=generator) * vae.config.scaling_factor
            hidden = encoder(tokens, return_dict=False)[0]
        if not torch.isfinite(latent).all() or not torch.isfinite(hidden).all():
            raise ValueError(f"Nonfinite frozen features: {row['id']}")
        result[row["id"]] = {"latent": latent.cpu(), "text": hidden.cpu(), "split": row["split"]}
        print(f"Cached features {index + 1}/{len(rows)}", flush=True)
    del vae, encoder
    torch.cuda.empty_cache()
    save_torch(path, result)
    write_json(meta, {"identity": identity, "sha256": file_sha(path)})
    return result


def noise_loss(unet, scheduler, item, generator=None):
    import torch
    latent = item["latent"].to("cuda", dtype=torch.float16)
    text = item["text"].to("cuda", dtype=torch.float16)
    noise = torch.randn(latent.shape, generator=generator, device="cuda", dtype=latent.dtype)
    timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=generator, device="cuda").long()
    noisy = scheduler.add_noise(latent, noise, timestep)
    with torch.autocast("cuda", dtype=torch.float16):
        predicted = unet(noisy, timestep, encoder_hidden_states=text, return_dict=False)[0]
        if scheduler.config.prediction_type == "epsilon":
            target = noise
        elif scheduler.config.prediction_type == "v_prediction":
            target = scheduler.get_velocity(latent, noise, timestep)
        else:
            raise ValueError("Unsupported training target")
        return torch.nn.functional.mse_loss(predicted.float(), target.float())


def validation_loss(unet, scheduler, features, seed):
    import torch
    unet.eval()
    values = []
    with torch.no_grad():
        for index, item in enumerate(v for v in features.values() if v["split"] == "style_validation"):
            g = torch.Generator(device="cuda").manual_seed((seed + 100000 + index) % 2**32)
            values.append(float(noise_loss(unet, scheduler, item, g)))
    unet.train()
    return sum(values) / len(values)


def train(c, rank, smoke=False):
    import torch
    import numpy as np
    from accelerate.utils import set_seed
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires the Colab CUDA GPU")
    if rank not in c["training"]["ranks"]:
        raise ValueError("Rank is outside the experiment protocol")
    c = copy.deepcopy(c)
    if smoke:
        c["training"]["steps"] = 3
        c["training"]["checkpoint_every"] = 3
    cohort = load_cohort(c)
    identity = training_identity(c, cohort, rank)
    root = training_root(identity)
    info_path = root / "training.json"
    info = read_json(info_path) if info_path.exists() else {"identity": identity, "rank": rank, "complete": False, "smoke": smoke}
    if info["identity"] != identity:
        raise ValueError("Training identity mismatch")
    if info.get("complete"):
        if file_sha(root / "pytorch_lora_weights.safetensors") != info["adapter_sha256"]:
            raise ValueError("Completed adapter changed")
        print(f"Reusing trained rank {rank}: {root}", flush=True)
        return root
    root.mkdir(parents=True, exist_ok=True)
    write_json(info_path, info)
    features = frozen_features(c, cohort)
    set_seed(c["train_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = c["base"]["models"]["sd"]
    kwargs = {"pretrained_model_name_or_path": model["repo"], "revision": model["revision"]}
    scheduler = DDPMScheduler.from_pretrained(**kwargs, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(**kwargs, subfolder="unet", torch_dtype=torch.float16, use_safetensors=True).to("cuda")
    parameters = attach_lora(unet, rank, c["training"]["target_modules"])
    unet.enable_gradient_checkpointing()
    unet.train()
    optimizer = torch.optim.AdamW(parameters, lr=c["training"]["learning_rate"], betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    logs, step, prior_seconds = [], 0, 0.0
    if info.get("checkpoint"):
        path = safe_path(root, info["checkpoint"]["file"])
        if file_sha(path) != info["checkpoint"]["sha256"]:
            raise ValueError("Checkpoint changed")
        state = torch.load(path, map_location="cuda", weights_only=False)
        set_peft_model_state_dict(unet, state["adapter"], adapter_name="style")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        logs, step, prior_seconds = state["logs"], state["step"], state["elapsed_seconds"]
        print(f"Resuming rank {rank} from optimizer step {step}", flush=True)
    train_ids = sorted(key for key, value in features.items() if value["split"] == "train")
    info.update(trainable_parameters=sum(p.numel() for p in parameters), train_images=len(train_ids),
                held_out_images=len(features)-len(train_ids), batch_size=1, mixed_precision="fp16",
                gradient_checkpointing=True, alpha=rank, frozen_features=True)
    write_json(info_path, info)
    start, overflow_count = time.perf_counter(), 0
    torch.cuda.reset_peak_memory_stats()
    while step < c["training"]["steps"]:
        epoch, offset = divmod(step, len(train_ids))
        order = np.random.default_rng(c["train_seed"] + epoch).permutation(len(train_ids))
        item = features[train_ids[int(order[offset])]]
        optimizer.zero_grad(set_to_none=True)
        loss = noise_loss(unet, scheduler, item)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, c["training"]["max_grad_norm"])
        scaler.step(optimizer)
        scaler.update()
        if not torch.isfinite(norm):
            overflow_count += 1
            if overflow_count > 20:
                raise ValueError("Repeated gradient overflow")
            continue
        step += 1
        logs.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(norm), "learning_rate": c["training"]["learning_rate"]})
        if step == 1 or step % 20 == 0:
            print(f"Rank {rank}: {step}/{c['training']['steps']}; loss={float(loss.detach()):.5f}; elapsed={time.perf_counter()-start:.0f}s", flush=True)
        if step % c["training"]["checkpoint_every"] == 0 or step == c["training"]["steps"]:
            val = validation_loss(unet, scheduler, features, c["train_seed"])
            logs[-1]["validation_loss"] = val
            checkpoint = root / f"checkpoint_{step:06d}.pt"
            state = {"step": step, "adapter": get_peft_model_state_dict(unet, adapter_name="style"),
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                     "logs": logs, "elapsed_seconds": prior_seconds + time.perf_counter() - start}
            save_torch(checkpoint, state)
            info["checkpoint"] = {"file": checkpoint.name, "sha256": file_sha(checkpoint)}
            info["completed_steps"] = step
            write_json(info_path, info)
            write_json(root / "loss.json", logs)
            write_csv(root / "loss.csv", [{key: row.get(key, "") for key in ("step", "loss", "grad_norm", "learning_rate", "validation_loss")} for row in logs])
            print(f"Checkpoint rank {rank}, step {step}; held-out MSE={val:.5f}", flush=True)
            automatic_backup("training_checkpoint", rank, step)
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet, adapter_name="style"))
    StableDiffusionPipeline.save_lora_weights(root, unet_lora_layers=state, safe_serialization=True)
    info.update(complete=True, adapter_sha256=file_sha(root / "pytorch_lora_weights.safetensors"),
                elapsed_seconds=prior_seconds + time.perf_counter()-start,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write_json(info_path, info)
    if not smoke:
        write_json(work_root() / "stage2/models" / f"rank_{rank}.json",
                   {"path": root.relative_to(work_root()).as_posix(), "adapter_sha256": info["adapter_sha256"]})
    automatic_backup("smoke_complete" if smoke else "rank_complete", rank, step)
    del unet, optimizer, scaler
    torch.cuda.empty_cache()
    print(f"Trained rank {rank}: {root}", flush=True)
    return root
