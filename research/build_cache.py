"""Build a preprocessing cache on another grid with the unchanged pipeline (src/dataset.cache_case).

    python research/build_cache.py --spacing 2.5 1.0 1.0 --out dataset/cache_2.5x1.0x1.0
Does not touch results/audit or dataset/cache.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import ROOT
from data_io import list_cases, load_npz_case
from dataset import cache_case
from preprocessing import PreprocessingConfig
from utils import DEFAULT_CONFIG, load_config


def one(args):
    path, prep, out, seed = args
    case = load_npz_case(path)
    geo = cache_case(case, prep, out, seed=seed)
    return case.case_id, geo.model_shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacing", nargs=3, type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    config = load_config(DEFAULT_CONFIG)
    section = dict(config["preprocessing"], target_spacing=a.spacing)
    prep = PreprocessingConfig.from_config(section)
    out = ROOT / a.out
    cases = [p for c, p in list_cases(config["data"]["train_dir"]) if c.startswith("LCTSC-")]
    jobs = [(p, prep, out, config["seed"]) for p in cases if not (out / p.stem / "geometry.json").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for case_id, shape in ex.map(one, jobs):
            print(case_id, shape, flush=True)


if __name__ == "__main__":
    main()
