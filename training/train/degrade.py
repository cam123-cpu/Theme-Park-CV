"""Second-order "real camera" degradation for training crops (numpy / OpenCV only, no torch).

Idea from Real-ESRGAN (Wang et al. 2021, BSD-3-Clause, github.com/xinntao/Real-ESRGAN) and BSRGAN
(Zhang et al. 2021, Apache-2.0, github.com/cszn/BSRGAN): blur, downscale, sensor noise and JPEG are
applied in a RANDOM order, and a second, milder pass follows with probability ``second_p``. The crop
is then resized back to its own size, as the runtime resize would. Re-implemented here from the
papers' description; no code was copied.

Why: the phone training crops are mostly sharp, close Open Images photos, while the demo clips are
low resolution, motion-blurred CCTV-like frames. The same degradation is applied to every class, so
blur cannot become a shortcut for one label. It never changes the label (no cut-outs).
"""

from __future__ import annotations

import cv2
import numpy as np


def motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    """Normalised line kernel of odd ``size`` pixels at ``angle_deg`` (camera / hand motion blur)."""
    size = max(3, int(size) | 1)
    k = np.zeros((size, size), np.float32)
    c = size // 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.cos(t), np.sin(t)
    for s in np.linspace(-c, c, 4 * size):
        x, y = int(round(c + s * dx)), int(round(c + s * dy))
        k[y, x] = 1.0
    return k / k.sum()


def _blur(img: np.ndarray, rng: np.random.Generator, mild: bool) -> np.ndarray:
    r = rng.random()
    if r < 0.4:  # motion blur
        size = int(rng.integers(3, 8 if mild else 16))
        return cv2.filter2D(img, -1, motion_kernel(size, rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT)
    sx = rng.uniform(0.3, 1.2 if mild else 2.5)
    sy = sx if r < 0.7 else rng.uniform(0.3, 1.2 if mild else 2.5)  # isotropic or anisotropic Gaussian
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sx, sigmaY=sy)


def _down(img: np.ndarray, rng: np.random.Generator, mild: bool) -> np.ndarray:
    h, w = img.shape[:2]
    s = rng.uniform(0.5 if mild else 0.15, 0.9 if mild else 0.7)
    interp = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC][int(rng.integers(0, 3))]
    return cv2.resize(img, (max(12, int(w * s)), max(12, int(h * s))), interpolation=interp)


def _noise(img: np.ndarray, rng: np.random.Generator, mild: bool) -> np.ndarray:
    f = img.astype(np.float32)
    if rng.random() < 0.5:  # Gaussian read noise, colour or grey
        sigma = rng.uniform(1, 6 if mild else 15)
        shape = img.shape if rng.random() < 0.6 else img.shape[:2] + (1,)
        f = f + rng.normal(0, sigma, shape)
    else:  # Poisson-like shot noise (brighter pixels noisier)
        scale = rng.uniform(0.05, 0.3 if mild else 1.0)
        f = f + rng.normal(0, 1, img.shape) * np.sqrt(np.maximum(f, 0)) * scale
    return np.clip(f, 0, 255).astype(np.uint8)


def _jpeg(img: np.ndarray, rng: np.random.Generator, mild: bool) -> np.ndarray:
    q = int(rng.integers(40 if mild else 20, 90 if mild else 71))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


OPS = (_blur, _down, _noise, _jpeg)


def degrade(img: np.ndarray, rng: np.random.Generator, second_p: float = 0.5) -> np.ndarray:
    """uint8 BGR (H, W, 3) -> uint8 BGR of the SAME shape, degraded like a low-quality camera frame."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected uint8 HxWx3, got {img.dtype} {img.shape}")
    h, w = img.shape[:2]
    out = np.ascontiguousarray(img)
    for mild in (False, True):
        if mild and rng.random() >= second_p:
            break
        for i in rng.permutation(len(OPS)):
            if rng.random() < 0.8:
                out = OPS[i](out, rng, mild)
    if out.shape[:2] != (h, w):
        interp = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC][int(rng.integers(0, 3))]
        out = cv2.resize(out, (w, h), interpolation=interp)
    return np.ascontiguousarray(out, dtype=np.uint8)
