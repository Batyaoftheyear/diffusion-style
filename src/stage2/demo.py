"""Один пример для демонстрации работающего пайплайна."""
from datetime import datetime, timezone
import time
from PIL import Image, ImageDraw
from ..config import fingerprint, safe_path, work_root
from ..inference import make_latents, save_latents
from ..io import file_sha, write_json
from ..preprocessing import load_rgb, save_png
from .generation import pipeline
from .protocol import load_cohort, trained_adapter
from .schedules import ScaleController, values


def run(c, method="lora", photo_id=None, seed=2027, rank=8, scale=None):
    import torch
    if method not in ("lora", "ip"):
        raise ValueError("Choose lora or ip")
    if not 0 <= seed < 2**32:
        raise ValueError("Invalid generation seed")
    cohort = load_cohort(c)
    photo = next((r for r in cohort["photos"]["test"] if r["id"] == photo_id), None) if photo_id else next(r for r in cohort["photos"]["test"] if r["scene_group"] == "animals")
    if photo is None:
        raise ValueError("Unknown frozen test photograph")
    reference = next(r for r in cohort["art"] if r["id"] == cohort["main_reference_id"])
    root = work_root() / "stage2/demos" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    scale = scale if scale is not None else .8 if method == "lora" else .6
    adapter, training = trained_adapter(c, rank, cohort) if method == "lora" else (None, None)
    pipe = pipeline(c, method, adapter)
    noise = make_latents(seed)
    save_latents(root / "latents.npy", noise)
    b = c["base"]
    prompt = photo["prompt"].rstrip(". ") + c["prompt_suffix"]
    extra = {"ip_adapter_image": load_rgb(safe_path(work_root(), reference["prepared"]))} if method == "ip" else {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with ScaleController(pipe, method, values("constant", scale, b["num_inference_steps"])) as controller, torch.inference_mode():
        result = pipe(prompt=prompt, negative_prompt=b["negative_prompt"],
            image=load_rgb(safe_path(work_root(), photo["canny"])), **extra,
            latents=noise.to(device="cuda", dtype=torch.float16), width=512, height=512,
            num_inference_steps=b["num_inference_steps"], guidance_scale=b["guidance_scale"],
            controlnet_conditioning_scale=b["controlnet_conditioning_scale"], eta=0,
            callback_on_step_end=controller.callback, callback_on_step_end_tensor_inputs=[])
    torch.cuda.synchronize()
    info = {"method": method, "rank": rank if method == "lora" else None, "scale": scale,
            "photo_id": photo["id"], "seed": seed, "prompt": prompt,
            "cohort_id": cohort["cohort_id"], "base": b, "latents_sha256": file_sha(root / "latents.npy"),
            "applied_scales": controller.trace, "seconds": time.perf_counter()-start,
            "adapter_sha256": training["adapter_sha256"] if training else None}
    if result.nsfw_content_detected and any(result.nsfw_content_detected):
        info.update(status="skipped", reason="safety_checker")
    else:
        save_png(root / "result.png", result.images[0])
        info.update(status="generated", output_sha256=file_sha(root / "result.png"))
        canvas = Image.new("RGB", (1024, 280), "white")
        draw = ImageDraw.Draw(canvas)
        images = [load_rgb(safe_path(work_root(), photo[key])) for key in ("prepared", "canny")]
        images += [load_rgb(safe_path(work_root(), reference["prepared"])), result.images[0]]
        for index, (title, image) in enumerate(zip(("Original", "Canny", "Reference", method), images)):
            draw.text((index*256+5, 5), title, fill="black")
            canvas.paste(image.resize((256,256)), (index*256,24))
        save_png(root / "comparison.png", canvas)
    write_json(root / "demo.json", info)
    write_json(work_root() / "stage2/current_demo.json", {"path": root.relative_to(work_root()).as_posix()})
    print(f"Demo {method}: {info['status']}; {info['seconds']:.1f}s; {root}", flush=True)
    return root
