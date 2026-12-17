"""Whole-volume prediction with overlapping, Gaussian-weighted patches."""
import numpy as np
import torch
from scipy.special import expit


def gaussian_weights(patch_shape, sigma_scale=0.125):
    w = torch.ones(1)
    for axis, size in enumerate(patch_shape):
        x = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        shape = [1, 1, 1]
        shape[axis] = size
        w = w * torch.exp(-x ** 2 / (2 * (sigma_scale * size) ** 2)).view(shape)
    return (w / w.max()).clamp_min(1e-3)


def window_starts(n, size, step):
    """Start positions covering [0, n); the last window ends at n."""
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, step))
    if starts[-1] != n - size:
        starts.append(n - size)
    return starts


@torch.no_grad()
def sliding_window_logits(model, volume, patch_shape, overlap=0.5, device="cpu", amp=False, batch_size=2):
    """volume: (D, H, W) array in [0, 1]. Returns the blended logits with the same shape."""
    model.eval()
    pd, ph, pw = [min(p, n) for p, n in zip(patch_shape, volume.shape)]
    steps = [max(1, int(p * (1 - overlap))) for p in (pd, ph, pw)]
    weights = gaussian_weights((pd, ph, pw)).to(device)
    logit_sum = torch.zeros(volume.shape, device=device)
    weight_sum = torch.zeros(volume.shape, device=device)
    vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))
    origins = [(z, y, x) for z in window_starts(volume.shape[0], pd, steps[0])
               for y in window_starts(volume.shape[1], ph, steps[1])
               for x in window_starts(volume.shape[2], pw, steps[2])]
    use_amp = amp and device.startswith("cuda")
    for i in range(0, len(origins), batch_size):
        batch = origins[i:i + batch_size]
        x = torch.stack([vol[z:z + pd, y:y + ph, x:x + pw] for z, y, x in batch])[:, None].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x)
        logits = (out[0] if isinstance(out, (list, tuple)) else out).float()[:, 0]
        for (z, y, x), patch_logits in zip(batch, logits):
            logit_sum[z:z + pd, y:y + ph, x:x + pw] += patch_logits * weights
            weight_sum[z:z + pd, y:y + ph, x:x + pw] += weights
    return (logit_sum / weight_sum).cpu().numpy()


def predict_scores(model, volume, patch_shape, overlap=0.5, device="cpu", amp=False, batch_size=2):
    """Foreground probabilities on the model grid."""
    logits = sliding_window_logits(model, volume, patch_shape, overlap, device, amp, batch_size)
    return expit(logits).astype(np.float32)
