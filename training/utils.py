import torch

def preprocess(img):
    # webdataset .decode("pil") yields a PIL.Image.Image
    # Convert to CHW float tensor in [0, 1].
    import numpy as np

    arr = np.asarray(img)
    if arr.ndim == 2:  # grayscale -> HWC
        arr = np.stack([arr, arr, arr], axis=-1)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
