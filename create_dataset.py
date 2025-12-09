import os
import math
import h5py
import numpy as np
from tqdm import tqdm
from pathlib import Path
import re
import json

from datasets import Dataset
from datasets import load_from_disk, concatenate_datasets
from datasets import Features, Array3D, Sequence, Value

SPECTRUM_LEN = 102 

FEATURES = Features({
    "spectrum": Sequence(Value("float32"), length=SPECTRUM_LEN),
    "image": Array3D(dtype="float32", shape=(3, 160, 160)),
    # "redshift": Value("float32"),
    "gmag": Value("float32"),
    "imag": Value("float32"),
    "rmag": Value("float32"),
    "zmag": Value("float32"),
    # "object_id": Value("string"),
    "type": Value("int16")
})

_HEALPIX_RE = re.compile(r"healpix=([^/\\]+)")

import os, math
import numpy as np
import h5py
from tqdm import tqdm
from datasets import Dataset, Features  # assumes you pass Features in

def write_hdf5_file_in_chunks(
    h5_path: str,
    out_dir: str,
    features: Features,
    batch_size: int = 2048,
    keep_band_indices=(0, 1, 3),
    only_with_grz: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    chunk_paths = []

    with h5py.File(h5_path, "r") as f:
        N = f["image_array"].shape[0]
        n_chunks = math.ceil(N / batch_size)
        pbar = tqdm(range(n_chunks), desc=f"Converting {os.path.basename(h5_path)}", leave=False)

        for ch in pbar:
            s = ch * batch_size
            e = min(N, s + batch_size)

            # --- read mags once for the chunk ---
            g = f["gmag"][s:e]
            r = f["rmag"][s:e]
            z = f["zmag"][s:e]

            if only_with_grz:
                mask = (np.isfinite(g) & (g > 0) &
                        np.isfinite(r) & (r > 0) &
                        np.isfinite(z) & (z > 0))
                if not np.any(mask):
                    continue  # nothing to write for this chunk
            else:
                mask = slice(None)  # no filtering

            # --- apply mask consistently to all columns ---
            spec      = f["spectrum"][s:e][mask]
            img       = f["image_array"][s:e][mask][:, keep_band_indices, :, :]
            # redshift  = f["redshift"][s:e][mask]
            imag      = f["imag"][s:e][mask]
            gmag      = g[mask]
            rmag      = r[mask]
            zmag      = z[mask]
            type_     = f["type"][s:e][mask]

            # object_id can be fixed-width bytes; normalize to str
            # obj = f["object_id"][s:e][mask]
            # try:
            #     object_id = obj.astype(str).tolist()
            # except Exception:
            #     # fallback if bytes
            #     object_id = [x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)
            #                  for x in obj]

            batch_dict = {
                "spectrum":  spec,
                "image":     img,
                # "redshift":  redshift,
                "imag":      imag,
                "gmag":      gmag,
                "rmag":      rmag,
                "zmag":      zmag,
                # "object_id": object_id,
                "type": type_
            }

            # if filtering produced an empty selection after all, skip
            if isinstance(mask, np.ndarray) and mask.sum() == 0:
                continue

            ds = Dataset.from_dict(batch_dict, features=features)
            chunk_path = os.path.join(out_dir, f"chunk_{ch:06d}")
            ds.save_to_disk(chunk_path)
            chunk_paths.append(chunk_path)

    return chunk_paths

def list_hdf5_files(root_dir):
    paths = []
    for r, _, files in os.walk(root_dir):
        for fn in files:
            if fn.endswith(".hdf5"):
                paths.append(os.path.join(r, fn))
    paths.sort(reverse=True)
    return paths

def unique_tag_from_path(h5_path: str, split_root: str) -> str:
    p = Path(h5_path)
    # try to grab healpix=XXXX from any parent, else fall back to relpath
    m = None
    for parent in p.parents:
        m = _HEALPIX_RE.search(str(parent))
        if m:
            break
    if m:
        healpix = m.group(1)
        return f"healpix={healpix}__{p.stem}"          # e.g., healpix=1702__001-of-001
    # fallback: relpath-based
    rel = Path(os.path.relpath(p, split_root)).with_suffix("")
    return "__".join(rel.parts)                         # e.g., train__healpix=1702__001-of-001

def convert_split(h5_split_dir: str, out_chunks_dir: str, features: Features, only_with_grz=False, batch_size=2048):
    os.makedirs(out_chunks_dir, exist_ok=True)
    all_chunk_dirs = []
    for h5_path in list_hdf5_files(h5_split_dir):
        file_tag = unique_tag_from_path(h5_path, h5_split_dir)
        per_file_out = os.path.join(out_chunks_dir, file_tag)
        os.makedirs(per_file_out, exist_ok=True)
        chunk_dirs = write_hdf5_file_in_chunks(h5_path, per_file_out, features, batch_size=batch_size, only_with_grz=only_with_grz)
        all_chunk_dirs.extend(chunk_dirs)
    return all_chunk_dirs

def consolidate_chunks(chunk_dirs, final_out_dir):
    # load each chunk and concatenate
    ds_list = [load_from_disk(p) for p in tqdm(chunk_dirs, desc="Loading chunks")]
    full = concatenate_datasets(ds_list)
    full.save_to_disk(final_out_dir)
    return final_out_dir


def make_datasetdict_layout(final_root, train_ds_dir, valid_ds_dir):
    os.makedirs(final_root, exist_ok=True)
    # move/rename into the expected subdirs
    final_train_dir = os.path.join(final_root, "train")
    final_valid_dir = os.path.join(final_root, "valid")

    # If you want to simply reuse the dirs produced by consolidate_chunks:
    # they already contain the arrow shards and metadata.
    # Just place them at the desired locations:
    if train_ds_dir != final_train_dir:
        os.replace(train_ds_dir, final_train_dir)
    if valid_ds_dir != final_valid_dir:
        os.replace(valid_ds_dir, final_valid_dir)

    # Minimal dataset_dict.json telling HF where the splits are
    dd = {
        "splits": {
            "train": {"path": "train"},
            "valid": {"path": "valid"}
        }
    }
    with open(os.path.join(final_root, "dataset_dict.json"), "w") as f:
        json.dump(dd, f)

if __name__ == "__main__":
    # INPUTS
    HDF5_ROOT   = "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts"
    TRAIN_H5    = os.path.join(HDF5_ROOT, "train")
    VALID_H5    = os.path.join(HDF5_ROOT, "valid")

    # TEMPS / OUTPUTS
    OUT_ROOT    = "/pscratch/sd/k/kendrick/astroclip_root/datasets/"
    TRAIN_CHUNKS= os.path.join(OUT_ROOT, "tmp_train_chunks")
    VALID_CHUNKS= os.path.join(OUT_ROOT, "tmp_valid_chunks")

    FINAL_TRAIN = os.path.join(OUT_ROOT, "final_train")  # consolidated
    FINAL_VALID = os.path.join(OUT_ROOT, "final_valid")  # consolidated
    FINAL_DS    = os.path.join(OUT_ROOT, "mock_stars_data")

    # 1) convert HDF5 → many chunk dirs (no huge memory spike)
    train_chunk_dirs = convert_split(TRAIN_H5, TRAIN_CHUNKS, FEATURES, only_with_grz=True, batch_size=10000)
    valid_chunk_dirs = convert_split(VALID_H5, VALID_CHUNKS, FEATURES, only_with_grz=True, batch_size=10000)

    # 2) consolidate chunks per split into a single Arrow dataset on disk
    train_saved_dir = consolidate_chunks(train_chunk_dirs, FINAL_TRAIN)
    valid_saved_dir = consolidate_chunks(valid_chunk_dirs, FINAL_VALID)

    # 3) create a DatasetDict layout with dataset_dict.json
    make_datasetdict_layout(FINAL_DS, train_saved_dir, valid_saved_dir)

    print("Done. Final dataset root:", FINAL_DS)