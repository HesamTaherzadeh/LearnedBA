import os
import bz2
import requests
import numpy as np
from typing import Tuple

BAL_DEFAULT_URL = (
    "https://grail.cs.washington.edu/projects/bal/data/ladybug/"
    "problem-49-7776-pre.txt.bz2"
)


def download_and_parse_bal(
    url: str = BAL_DEFAULT_URL,
    cache_path: str = "data/ladybug_49.txt",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Download and parse a BAL-format bundle adjustment dataset.

    Returns:
        cameras      (num_cams, 9)   — Rodrigues(3) + translation(3) + focal+k1+k2
        points       (num_pts, 3)    — 3D point coordinates
        observations (num_obs, 4)    — cam_idx, point_idx, x, y
    """
    bz2_path = cache_path + ".bz2"

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)

    if not os.path.exists(cache_path):
        if not os.path.exists(bz2_path):
            print(f"Downloading {url} ...")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(bz2_path, "wb") as f:
                f.write(r.content)
        print("Decompressing ...")
        with bz2.open(bz2_path, "rt") as src, open(cache_path, "w") as dst:
            dst.write(src.read())

    print("Parsing BAL dataset ...")
    with open(cache_path, "r") as f:
        num_cams, num_pts, num_obs = map(int, f.readline().split())

        observations = np.array(
            [f.readline().split() for _ in range(num_obs)], dtype=np.float32
        )
        cameras = np.array(
            [f.readline().split() for _ in range(num_cams * 9)], dtype=np.float32
        ).reshape(num_cams, 9)
        points = np.array(
            [f.readline().split() for _ in range(num_pts * 3)], dtype=np.float32
        ).reshape(num_pts, 3)

    print(
        f"Loaded: {num_cams} cameras, {num_pts} points, {num_obs} observations"
    )
    return cameras, points, observations
