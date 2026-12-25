import argparse
import ast
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PARENT = THIS_DIR.parent
CANDIDATE_IMPORT_ROOTS = [THIS_DIR, PARENT, PARENT / "contact_design_bundle", PARENT / "contact_design_plus_bundle"]
for p in CANDIDATE_IMPORT_ROOTS:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from stable_baselines3 import SAC
from grasp_mismatch_env_contact_design import GraspMismatchEnv, GraspEnvConfig

FULL_FRICTION_RANGE = (0.7, 1.4)
FULL_MASS_RANGE = (0.7, 1.5)
FULL_DAMPING_RANGE = (0.7, 1.5)
FULL_SOLREF_RANGE = (0.008, 0.015)


def parse_run_config(path: Path) -> Dict[str, str]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def infer_variant(name: str, cfg: Dict[str, str]) -> Optional[str]:
    dr_mode = cfg.get("dr_mode", "").lower()
    lname = name.lower()
    if dr_mode in {"static", "static_dr", "static-dr", "full_static"} or "static" in lname:
        return "full_static"
    for v in ["friction_only", "mass_only", "damping_only", "solref_only"]:
        if dr_mode == v or v in lname:
            return v
    if dr_mode in {"off", "nodr", "no_dr"} or "nodr" in lname:
        return "off"
    return None


def infer_contact_design(name: str, cfg: Dict[str, str]) -> Optional[str]:
    cd = cfg.get("contact_design")
    if cd:
        return cd.lower()
    lname = name.lower()
    if "compliant" in lname:
        return "compliant"
    if "rigid" in lname:
        return "rigid"
    return None


def parse_seed(name: str) -> Optional[int]:
    m = re.search(r"seed(\d+)", name)
    return int(m.group(1)) if m else None


def discover_runs(run_roots: List[Path], variant: str, contact_design: str, name_hint: str = "") -> List[Path]:
    results = []
    for root in run_roots:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            model_path = d / "models" / "best_strict.zip"
            if not model_path.exists():
                continue
            cfg = parse_run_config(d / "models" / "run_config.txt")
            d_variant = infer_variant(d.name, cfg)
            d_contact = infer_contact_design(d.name, cfg)
            if d_variant != variant:
                continue
            if d_contact != contact_design.lower():
                continue
            if name_hint and name_hint.lower() not in d.name.lower() and name_hint.lower() not in str(cfg).lower():
                continue
            results.append(d)
    results.sort(key=lambda p: (parse_seed(p.name) if parse_seed(p.name) is not None else 999, p.name))
    return results


def build_env(xml_path: str, contact_design: str, randomized: bool, require_both_fingers: bool = True):
    if randomized:
        cfg = GraspEnvConfig(
            require_both_fingers=require_both_fingers,
            enable_domain_randomization=True,
            friction_scale_range=FULL_FRICTION_RANGE,
            mass_mult_range=FULL_MASS_RANGE,
            damping_mult_range=FULL_DAMPING_RANGE,
            solref_time_range=FULL_SOLREF_RANGE,
        )
    else:
        cfg = GraspEnvConfig(require_both_fingers=require_both_fingers, enable_domain_randomization=False)

    return GraspMismatchEnv(
        xml_path=xml_path,
        render_mode=None,
        config=cfg,
        contact_design=contact_design,
        finger_geom_names=("finger_left_geom", "finger_right_geom"),
        finger_joint_names=("finger_left_slide", "finger_right_slide"),
    )


def read_success(info: dict) -> Tuple[float, float]:
    strict = None
    lenient = None
    for k in ("strict_success", "is_success", "success"):
        if k in info:
            strict = float(info[k])
            break
    for k in ("lenient_success",):
        if k in info:
            lenient = float(info[k])
            break
    if strict is None:
        strict = 0.0
    if lenient is None:
        lenient = strict
    return strict, lenient


def evaluate_model(model_path: Path, xml_path: str, contact_design: str, episodes: int, deterministic: bool, randomized: bool) -> Dict[str, float]:
    model = SAC.load(str(model_path))
    env = build_env(xml_path=xml_path, contact_design=contact_design, randomized=randomized, require_both_fingers=True)
    strict_vals, lenient_vals, lens = [], [], []
    rng = np.random.default_rng(123)

    for _ in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
        done = False
        steps = 0
        last_info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            last_info = info
            steps += 1
            done = bool(terminated or truncated)
        s, l = read_success(last_info)
        strict_vals.append(s)
        lenient_vals.append(l)
        lens.append(steps)

    try:
        env.close()
    except Exception:
        pass

    return {
        "strict_sr": float(np.mean(strict_vals)),
        "lenient_sr": float(np.mean(lenient_vals)),
        "strict_mean_ep_len": float(np.mean(lens)),
        "strict_median_ep_len": float(np.median(lens)),
        "episodes": int(episodes),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["full_static", "friction_only", "mass_only", "damping_only", "solref_only"])
    ap.add_argument("--run_roots", nargs="+", required=True)
    ap.add_argument("--name_hint", default="")
    ap.add_argument("--xml_path", required=True)
    ap.add_argument("--contact_design", default="compliant")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--policy_mode", choices=["det", "stoch"], default="det")
    ap.add_argument("--enable_domain_randomization", action="store_true")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    run_roots = [Path(p) for p in args.run_roots]
    runs = discover_runs(run_roots=run_roots, variant=args.variant, contact_design=args.contact_design, name_hint=args.name_hint)
    if not runs:
        raise FileNotFoundError(f"No runs found for variant={args.variant}, contact_design={args.contact_design}, name_hint={args.name_hint}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in runs:
        model_path = run / "models" / "best_strict.zip"
        metrics = evaluate_model(
            model_path=model_path,
            xml_path=args.xml_path,
            contact_design=args.contact_design,
            episodes=args.episodes,
            deterministic=(args.policy_mode == "det"),
            randomized=args.enable_domain_randomization,
        )
        seed = parse_seed(run.name)
        row = {
            "variant": args.variant,
            "seed": seed,
            "run_dir": str(run),
            "policy_mode": args.policy_mode,
            "dr_enabled": bool(args.enable_domain_randomization),
            **metrics,
        }
        rows.append(row)
        per_seed_path = out_dir / f"{args.variant}_seed{seed}_{'randomized' if args.enable_domain_randomization else 'nominal'}_{args.policy_mode}.csv"
        with per_seed_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)

    # Summary
    strict = np.array([r["strict_sr"] for r in rows], dtype=float)
    rand_tag = "randomized" if args.enable_domain_randomization else "nominal"
    summary = {
        "variant": args.variant,
        "policy_mode": args.policy_mode,
        "dr_enabled": bool(args.enable_domain_randomization),
        "strict_sr_mean": float(strict.mean()),
        "strict_sr_std": float(strict.std(ddof=1)) if len(strict) > 1 else 0.0,
        "lenient_sr_mean": float(np.mean([r["lenient_sr"] for r in rows])),
        "strict_mean_ep_len_mean": float(np.mean([r["strict_mean_ep_len"] for r in rows])),
        "strict_median_ep_len_mean": float(np.mean([r["strict_median_ep_len"] for r in rows])),
        "n_seeds": len(rows),
    }
    summary_path = out_dir / f"summary_{args.variant}_{rand_tag}_{args.policy_mode}.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(f"Discovered {len(rows)} runs for {args.variant}:")
    for r in rows:
        print(" -", r["run_dir"])
    print(f"Wrote per-seed and summary CSVs to: {out_dir}")


if __name__ == "__main__":
    main()
