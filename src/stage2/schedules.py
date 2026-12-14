"""Коэффициенты адаптеров по шагам денойзинга."""
import math


def values(kind, scale, steps):
    if kind not in ("constant", "increase", "decay") or steps < 2 or not math.isfinite(scale) or scale < 0:
        raise ValueError("Invalid schedule")
    if kind == "constant":
        return [float(scale)] * steps
    sequence = [2 * scale * k / (steps - 1) for k in range(steps)]
    return sequence if kind == "increase" else list(reversed(sequence))


def set_scale(pipe, method, scale):
    if method == "lora":
        pipe.unet.set_adapters("style", weights=float(scale))
    elif method == "ip":
        pipe.set_ip_adapter_scale(float(scale))
    elif method != "controlnet":
        raise ValueError("Unknown method")


def actual_scales(pipe, method):
    if method == "lora":
        from peft.tuners.tuners_utils import BaseTunerLayer
        return [float(module.scaling["style"]) for module in pipe.unet.modules()
                if isinstance(module, BaseTunerLayer) and "style" in module.scaling]
    if method == "ip":
        return [float(value) for proc in pipe.unet.attn_processors.values()
                if "IPAdapter" in type(proc).__name__ for value in proc.scale]
    return []


class ScaleController:
    def __init__(self, pipe, method, weights):
        self.pipe, self.method, self.weights = pipe, method, weights
        self.trace = []
        self.handle = None

    def before_unet(self, module, args):
        index = len(self.trace)
        if index >= len(self.weights):
            raise ValueError("Unexpected extra UNet call")
        observed = actual_scales(self.pipe, self.method)
        if self.method != "controlnet" and not observed:
            raise ValueError("Adapter layers were not found")
        if any(not math.isclose(value, self.weights[index], rel_tol=1e-6, abs_tol=1e-8) for value in observed):
            raise ValueError("Applied adapter scale differs from the schedule")
        self.trace.append({"step": index, "scale": self.weights[index],
                           "observed_min": min(observed) if observed else None,
                           "observed_max": max(observed) if observed else None})

    def callback(self, pipe, step, timestep, callback_kwargs):
        if step + 1 < len(self.weights):
            set_scale(pipe, self.method, self.weights[step + 1])
        return callback_kwargs

    def __enter__(self):
        set_scale(self.pipe, self.method, self.weights[0])
        self.handle = self.pipe.unet.register_forward_pre_hook(self.before_unet)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        if exc[0] is None and len(self.trace) != len(self.weights):
            raise ValueError("Not all denoising steps were observed")
