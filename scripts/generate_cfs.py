"""Generate counterfactuals with a method in cf_methods/ for a task's input set (made with M0).

Examples (from the repository root):
    python scripts/generate_cfs.py --method gcd --task celeba_smiling --max-images 8   # trial run
    python scripts/generate_cfs.py --method hvae --task celeba_smiling --same-images-as gaussian_0.01  # E1 clean
    python scripts/generate_cfs.py --method hvae --task celeba_smiling --inputs gaussian_0.01          # E1 perturbed
    python scripts/generate_cfs.py --method gcd --task celeba_smiling --max-images 8 \
        --method-config render_steps=20 n_step_sizes=32 --overwrite                 # cheaper settings

Needs cf_methods/{method}/wrapper.py with `build_method(**settings) -> CFMethod`, that method's
environment and its prerequisites (GCD: direction.pt from find_direction).
Output: outputs/cfs/{dataset}/{target}/{inputs}/{method}/ (cfs.npy, meta.parquet, config.json),
plus generate.log there: the console log, appended run after run.
Settings and the number of images are recorded in config.json, not in the folder name: CFs made
with other settings, or a trial run, replace the previous ones only with --overwrite.
Evaluate them with scripts/evaluate_cfs.py.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # cf_methods/

from robust_gcf.cf import cf_dir, generate_cfs, load_method
from robust_gcf.core.logs import setup_logging
from robust_gcf.core.task import load_task


def setting(text: str):
    """A (key, value) pair from "key=value"; the value is read as JSON when it can be (20 -> int)."""
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value  # a plain string, e.g. a name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, help="folder name in cf_methods/")
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--inputs", default="clean", help="input set: the evaluation set or a perturbed copy")
    ap.add_argument("--max-images", type=int, default=None, help="trial run on the first n images")
    ap.add_argument("--same-images-as", default=None, metavar="INPUTS",
                    help="explain only the images of another input set, e.g. clean CFs for E1 on gaussian_0.01")
    ap.add_argument("--method-config", nargs="+", type=setting, default=[], metavar="KEY=VALUE",
                    help="settings that replace the method's defaults, e.g. render_steps=20")
    ap.add_argument("--seed", type=int, default=0, help="for stochastic methods")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="replace CFs already stored")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    method = load_method(args.method, **dict(args.method_config))
    setup_logging(cf_dir(ctx, method.name, args.inputs) / "generate.log")
    generate_cfs(method, ctx, args.inputs, args.seed, args.batch_size, args.device, args.overwrite,
                 args.max_images, args.same_images_as)
    logging.getLogger("generate_cfs").info(
        f"next: python scripts/evaluate_cfs.py --task {args.task} --methods {method.name} --inputs {args.inputs}")


if __name__ == "__main__":
    main()
