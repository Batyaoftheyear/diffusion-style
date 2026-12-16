"""Парная генерация LoRA, IP-Adapter и ControlNet."""
import gc
import time
from pathlib import Path
import numpy as np
from ..config import fingerprint, safe_path, work_root
from ..inference import make_latents, save_latents
from ..io import environment, file_sha, read_json, write_json
from ..preprocessing import load_rgb, save_png
from .plan import jobs
from .protocol import load_cohort, trained_adapter
from .schedules import ScaleController, values
from .backup import automatic_backup


def open_study(c):
    cohort = load_cohort(c)
    adapters = {}
    for rank in c["training"]["ranks"]:
        root, info = trained_adapter(c, rank, cohort)
        adapters[str(rank)] = {"path": root.relative_to(work_root()).as_posix(), "sha256": info["adapter_sha256"]}
    identity = {"cohort_id": cohort["cohort_id"], "base": c["base"], "adapters": adapters,
                "generation_seeds": c["generation_seeds"], "prompt_suffix": c["prompt_suffix"],
                "training": c["training"], "train_seed": c["train_seed"],
                "experiments": c["experiments"], "environment": environment(include_gpu=True),
                "code": {name: file_sha(Path(__file__).with_name(name)) for name in ("generation.py", "schedules.py", "plan.py")}}
    study_id = fingerprint(identity)[:20]
    root = work_root() / "stage2/studies" / study_id
    info = {"study_id": study_id, "identity": identity}
    if (root / "study.json").exists():
        if read_json(root / "study.json") != info:
            raise ValueError("Study identity differs")
    else:
        write_json(root / "study.json", info)
    write_json(work_root() / "stage2/current_study.json", {"study_id": study_id})
    return root, info, cohort


def current_study(c):
    pointer = read_json(work_root() / "stage2/current_study.json")
    root = safe_path(work_root() / "stage2/studies", pointer["study_id"])
    info = read_json(root / "study.json")
    cohort = load_cohort(c)
    identity = info["identity"]
    if c["training"] != identity["training"] or c["train_seed"] != identity["train_seed"] or cohort["cohort_id"] != identity["cohort_id"] or c["base"] != identity["base"] or c["prompt_suffix"] != identity["prompt_suffix"] or c["generation_seeds"] != identity["generation_seeds"] or c["experiments"] != identity["experiments"]:
        raise ValueError("Current study does not match the protocol")
    for name, sha in identity["code"].items():
        if file_sha(Path(__file__).with_name(name)) != sha:
            raise ValueError("Generation code differs from the saved study")
    return root, info, cohort


def pipeline(c, method, adapter=None):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
    from transformers import CLIPVisionModelWithProjection
    b = c["base"]
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    def args(model):
        return {"pretrained_model_name_or_path": model["repo"], "revision": model["revision"]}
    control = ControlNetModel.from_pretrained(**args(b["models"]["controlnet"]), torch_dtype=torch.float16, use_safetensors=True)
    extra = {}
    ip = b["models"]["ip_adapter"]
    if method == "ip":
        extra["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
            ip["repo"], subfolder=ip["image_encoder_subfolder"], revision=ip["revision"],
            torch_dtype=torch.float16, use_safetensors=True)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        **args(b["models"]["sd"]), controlnet=control, torch_dtype=torch.float16, use_safetensors=True, **extra)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    if method == "ip":
        pipe.load_ip_adapter(ip["repo"], subfolder=ip["subfolder"], weight_name=ip["weight_name"],
                             revision=ip["revision"], image_encoder_folder=None)
    elif method == "lora":
        pipe.load_lora_weights(str(adapter), adapter_name="style", weight_name="pytorch_lora_weights.safetensors")
    elif method != "controlnet":
        raise ValueError("Unknown method")
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    if b["cpu_offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def checked_record(root, job):
    path = root / "records" / f"{job['job_id']}.json"
    if not path.exists():
        return None
    record = read_json(path)
    if record["job"] != job or record["study_id"] != root.name:
        raise ValueError("Saved job identity differs")
    latent = safe_path(work_root(), record["latents"])
    if not latent.exists() or file_sha(latent) != record["latents_sha256"]:
        raise ValueError("Saved initial noise changed")
    if record["status"] == "generated":
        image = safe_path(root, record["output"])
        if not image.exists() or file_sha(image) != record["output_sha256"]:
            raise ValueError("Saved result changed")
    elif record["status"] != "skipped" or record.get("reason") != "safety_checker":
        raise ValueError("Unknown result status")
    return record


def freeze_selection(c, root, cohort, selection=None):
    from .plan import final_cases
    path = root / "selection.json"
    if path.exists():
        lock = read_json(root / "test_lock.json")
        if file_sha(path) != lock["selection_sha256"]:
            raise ValueError("Frozen test selection changed")
        chosen = read_json(path)
        if selection is not None and chosen["selection"] != selection:
            raise ValueError("Final selection is already frozen")
        return chosen["selection"]
    requested = jobs(c, cohort, "validation")
    if any(checked_record(root, row) is None for row in requested):
        raise ValueError("Complete validation before freezing test conditions")
    default = {"rank": 8, "lora_scale": 0.8, "ip_scale": 0.6}
    selection = selection or default
    final_cases(c, cohort, selection)
    write_json(path, {"selection": selection, "basis": "predeclared middle settings" if selection == default else "validation review",
                     "validation_records": {row["job_id"]: file_sha(root / "records" / f"{row['job_id']}.json") for row in requested}})
    write_json(root / "test_lock.json", {"selection_sha256": file_sha(path)})
    return selection


def generate(c, phase="validation", limit=None, smoke=False, selection=None):
    import torch
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    root, study, cohort = open_study(c)
    if phase == "test":
        selection = freeze_selection(c, root, cohort, selection)
    requested = jobs(c, cohort, phase, selection)
    if smoke:
        picked = []
        for method in ("controlnet", "lora", "ip"):
            candidate = next(row for row in requested if row["method"] == method and row["schedule"] == "constant" and
                             (method != "lora" or row["rank"] == 8 and row["scale"] == 0.8) and
                             (method != "ip" or row["scale"] == 0.6 and row["reference_id"] == cohort["main_reference_id"]))
            picked.append(candidate)
        requested = picked
    if limit:
        requested = requested[:limit]
    pending = [row for row in requested if checked_record(root, row) is None]
    photos = {r["id"]: r for r in cohort["photos"][phase if phase == "validation" else "test"]}
    refs = {r["id"]: r for r in cohort["art"] if r["split"] == "reference"}
    groups = sorted({(row["method"], row["rank"] or 0) for row in pending})
    b = c["base"]
    newly_processed = 0
    for method, rank in groups:
        subset = [row for row in pending if row["method"] == method and (row["rank"] or 0) == rank]
        adapter = safe_path(work_root(), study["identity"]["adapters"][str(rank)]["path"]) if method == "lora" else None
        pipe = pipeline(c, method, adapter)
        for job in subset:
            photo = photos[job["photo_id"]]
            noise = make_latents(job["seed"], b["resolution"])
            latent_path = work_root() / "stage2/latents" / cohort["cohort_id"] / f"{photo['id']}_{job['seed']}.npy"
            if latent_path.exists():
                if not np.array_equal(np.load(latent_path, allow_pickle=False), noise.numpy()):
                    raise ValueError("Frozen initial noise differs")
            else:
                save_latents(latent_path, noise)
            prompt = photo["prompt"].rstrip(". ") + c["prompt_suffix"]
            extra = {}
            if method == "ip":
                extra["ip_adapter_image"] = load_rgb(safe_path(work_root(), refs[job["reference_id"]]["prepared"]))
            schedule = values(job["schedule"], job["scale"], b["num_inference_steps"])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with ScaleController(pipe, method, schedule) as controller, torch.inference_mode():
                result = pipe(prompt=prompt, negative_prompt=b["negative_prompt"],
                    image=load_rgb(safe_path(work_root(), photo["canny"])), **extra,
                    latents=noise.to(device="cuda", dtype=torch.float16),
                    width=b["resolution"], height=b["resolution"], num_inference_steps=b["num_inference_steps"],
                    guidance_scale=b["guidance_scale"], controlnet_conditioning_scale=b["controlnet_conditioning_scale"],
                    eta=b["eta"], callback_on_step_end=controller.callback, callback_on_step_end_tensor_inputs=[])
            torch.cuda.synchronize()
            record = {"job": job, "study_id": study["study_id"], "prompt": prompt,
                      "negative_prompt": b["negative_prompt"], "scheduler_config": dict(pipe.scheduler.config), "input_sha256": photo["files"][photo["prepared"]],
                      "latents": latent_path.relative_to(work_root()).as_posix(), "latents_sha256": file_sha(latent_path),
                      "applied_scales": controller.trace, "generation_seconds": time.perf_counter() - start,
                      "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                      "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
            if result.nsfw_content_detected and any(result.nsfw_content_detected):
                record.update(status="skipped", reason="safety_checker")
            else:
                if result.images[0].size != (512, 512):
                    raise ValueError("Unexpected generated image size")
                path = root / "images" / f"{job['job_id']}.png"
                save_png(path, result.images[0])
                record.update(status="generated", output=path.relative_to(root).as_posix(), output_sha256=file_sha(path))
            write_json(root / "records" / f"{job['job_id']}.json", record)
            newly_processed += 1
            if newly_processed % 25 == 0:
                automatic_backup("generation_progress")
            print(f"{phase} {method} rank={rank} scale={job['scale']} {job['schedule']} {photo['id']} seed={job['seed']}: {record['status']} {record['generation_seconds']:.1f}s", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    all_jobs = jobs(c, cohort, phase, selection)
    records = [checked_record(root, row) for row in all_jobs]
    summary = {"phase": phase, "expected": len(all_jobs), "processed": sum(r is not None for r in records),
               "generated": sum(r is not None and r["status"] == "generated" for r in records),
               "skipped": sum(r is not None and r["status"] == "skipped" for r in records)}
    write_json(root / f"{phase}_progress.json", summary)
    print(summary, flush=True)
    return root
