"""Synthetic thorax volumes for the tests."""
import numpy as np


def phantom(rng, shape, spacing):
    """Elliptic body with two lungs, heart, spine, vessels and a separate table.
    Returns (ct in HU, {"Lung_L", "Lung_R"} masks, heart mask), all (Z, Y, X)."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    z, y, x = np.meshgrid((np.arange(nz) - nz / 2) * sz, (np.arange(ny) - ny / 2) * sy,
                          (np.arange(nx) - nx / 2) * sx, indexing="ij")
    ct = np.full(shape, -1000.0, np.float32)
    a, b = rng.uniform(150, 175), rng.uniform(100, 120)
    body = (x / a) ** 2 + (y / b) ** 2 <= 1
    ct[body] = 30
    ct[(y > b + 15) & (y < b + 25) & (np.abs(x) < a)] = 200  # table, separated by an air gap

    zc = rng.uniform(-20, 20)
    lungs = {}
    for name, side in (("Lung_R", -1), ("Lung_L", 1)):
        xc = side * rng.uniform(65, 80)
        rx, ry, rz = rng.uniform(45, 55), rng.uniform(60, 75), rng.uniform(90, 120)
        lungs[name] = ((((x - xc) / rx) ** 2 + ((y + 5) / ry) ** 2 + ((z - zc) / rz) ** 2) <= 1) & body
        ct[lungs[name]] = -850
    heart = ((x - 15) / 45) ** 2 + ((y + 10) / 45) ** 2 + ((z - zc + 40) / 50) ** 2 <= 1
    ct[heart] = 40
    for name in lungs:
        lungs[name] &= ~heart
    ct[(x / 15) ** 2 + ((y - 70) / 15) ** 2 <= 1] = 400  # spine

    any_lung = lungs["Lung_L"] | lungs["Lung_R"]
    for _ in range(40):  # vessels, still part of the lung mask
        c = [rng.uniform(-n / 2, n / 2) * s for n, s in zip(shape, spacing)]
        ct[((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= rng.uniform(3, 6) ** 2) & any_lung] = 0
    ct += rng.normal(0, 15, shape).astype(np.float32)
    return ct, {k: v.astype(np.uint8) for k, v in lungs.items()}, heart.astype(np.uint8)


def to_course_layout(volume):
    """(Z, Y, X) -> (Y, X, Z)."""
    return np.transpose(volume, (1, 2, 0))
