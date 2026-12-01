"""Tiny synthetic CelebA / ChestMNIST raw files in the official formats."""
import numpy as np
import pytest
from PIL import Image

from robust_gcf.data.raw import CHESTMNIST_LABELS as LABELS


@pytest.fixture(scope="session")
def celeba_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("celeba")
    (root / "img_align_celeba").mkdir()
    rng = np.random.default_rng(0)
    n, names = 12, ["Male", "Smiling", "Young"]
    attr_lines, part_lines = [str(n), " ".join(names)], []
    for i in range(n):
        fid = f"{i + 1:06d}.jpg"
        Image.fromarray(rng.integers(0, 256, (218, 178, 3), dtype=np.uint8)).save(root / "img_align_celeba" / fid)
        vals = ["1" if (i + j) % 2 else "-1" for j in range(len(names))]
        attr_lines.append(f"{fid} " + "  ".join(vals))
        part_lines.append(f"{fid} {0 if i < 8 else (1 if i < 10 else 2)}")
    (root / "list_attr_celeba.txt").write_text("\n".join(attr_lines) + "\n")
    (root / "list_eval_partition.txt").write_text("\n".join(part_lines) + "\n")
    return root


@pytest.fixture(scope="session")
def chest_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("chest")
    rng = np.random.default_rng(1)
    arrays = {}
    for split, n in (("train", 20), ("val", 6), ("test", 6)):
        y = np.zeros((n, len(LABELS)), dtype=np.uint8)
        y[0::3, 2] = 1  # effusion
        y[1::3, 0] = 1  # atelectasis only -> excluded under "no_finding"
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, 64, 64), dtype=np.uint8)
        arrays[f"{split}_labels"] = y
    np.savez(root / "chestmnist_64.npz", **arrays)
    return root
