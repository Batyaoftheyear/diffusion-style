"""Общий контекст инференса для загрузки и повторного применения адаптеров."""


def inference_call(function, *args, **kwargs):
    import torch
    with torch.inference_mode():
        return function(*args, **kwargs)
