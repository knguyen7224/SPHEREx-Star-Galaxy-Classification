import torch
import numpy as np
import h5py
import sys
import os

from datasets import load_from_disk
from astroclip.data.datamodule import AstroClipCollator
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from astroclip.models import AstroClipModel, SPHEREXClipModel
from astroclip.models.spherexclip import ImageHead, SpectrumHead

from dinov2.eval.setup import setup_and_build_model
from dinov2.models.vision_transformer import DinoVisionTransformer

SPHEREX_GRZ_DATASET_PATH = "/pscratch/sd/k/kendrick/astroclip_root/datasets/spherex_data_with_grz"
MOCK_STARS_DATASET_PATH = "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_data"
COSMOS_STARS_DATASET_PATH = "/pscratch/sd/k/kendrick/astroclip_root/datasets/cosmos_stars_data"
ALIGNMENT_DATASET_PATH = "/pscratch/sd/k/kendrick/astroclip_root/datasets/alignment_data"


COLUMNS = ['image', 'gmag', 'rmag', 'zmag']#, 'type']
Z_MIN = 18
Z_MAX = 22.5

STORAGE_ROOT = "/pscratch/sd/k/kendrick/data/saved_outputs"

def keep(batch):
    z = np.asarray(batch, dtype=float)
    return np.isfinite(z) & (z > Z_MIN) & (z < Z_MAX)

def create_datasets():
    print("Loading Datasets")
    # galaxy_samples = load_from_disk(SPHEREX_GRZ_DATASET_PATH)
    # galaxy_samples['train'] = galaxy_samples['train'].add_column("type", np.zeros(len(galaxy_samples['train'])))
    # galaxy_samples['valid'] = galaxy_samples['valid'].add_column("type", np.zeros(len(galaxy_samples['valid'])))

    # star_samples = load_from_disk(MOCK_STARS_DATASET_PATH)
    # star_samples['train'] = star_samples['train'].add_column("type", np.ones(len(star_samples['train'])))
    # star_samples['valid'] = star_samples['valid'].add_column("type", np.ones(len(star_samples['valid'])))

    samples = load_from_disk(COSMOS_STARS_DATASET_PATH)
    # star_samples.set_format(type="torch", columns=COLUMNS)
    # galaxy_samples.set_format(type="torch", columns=COLUMNS)
    samples.set_format(type="torch", columns=COLUMNS)

    return samples

def get_dataloaders(galaxy_samples, star_samples):
    train_dataset = ConcatDataset([star_samples['train'], galaxy_samples['train']])
    test_dataset = ConcatDataset([star_samples['valid'], galaxy_samples['valid']])

    train_loader = DataLoader(
        train_dataset,
        batch_size=100,
        num_workers=8,
        shuffle=False,
        collate_fn=AstroClipCollator()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=100,
        num_workers=8,
        shuffle=False,
        collate_fn=AstroClipCollator()
    )

    return train_loader, test_loader

def get_dataloaders(samples):
    train_loader = DataLoader(
        samples['train'],
        batch_size=100,
        num_workers=8,
        shuffle=False,
        collate_fn=AstroClipCollator()
    )

    # test_loader = DataLoader(
    #     samples['valid'],
    #     batch_size=100,
    #     num_workers=8,
    #     shuffle=False,
    #     collate_fn=AstroClipCollator()
    # )

    return train_loader#, test_loader

def process_data(model, loader, device="cuda"):
    model.eval()

    all_embeddings = []
    mags = {
        "g": [],
        "r": [],
        "z": []
    }
    labels = []

    with torch.no_grad():
        for batch in tqdm(loader):
            if isinstance(model, AstroClipModel) or isinstance(model, SPHEREXClipModel):
                emb = model(batch['image'].cuda(), input_type="image")
            else:
                emb = model(batch['image'].cuda())

            all_embeddings.append(emb.cpu())
            
            for band in mags:
                mags[band].append(batch[band + "mag"])

            #labels.append(batch['type'])
            labels.append(torch.ones(batch['image'].size(0), device=batch['image'].device))

            torch.cuda.empty_cache()

    final_output = torch.cat(all_embeddings, dim=0).numpy()
    final_output = final_output / np.linalg.norm(
        final_output, axis=-1, keepdims=True
    )

    final_labels = torch.cat(labels, dim=0).numpy()
    final_mags = {band : torch.cat(mags[band], dim=0).numpy() for band in mags}

    return final_output, final_labels, final_mags

def save_data(embeddings, labels, mags_dict, filename):
    print("Saving outputs")
    N, D = embeddings.shape 
    embeddings = np.asarray(embeddings, dtype=np.float32)   # (N, D)
    labels     = np.asarray(labels,     dtype=np.int16)     # (N,)
    g = np.asarray(mags_dict["g"], dtype=np.float32)        # each (N,)
    r = np.asarray(mags_dict["r"], dtype=np.float32)
    z = np.asarray(mags_dict["z"], dtype=np.float32)

    with h5py.File(f"{filename}.hdf5", "w") as f:
        # tune chunks so ~4–8 MB per chunk; good starting point:
        f.create_dataset(
            "embeddings", data=embeddings, dtype="f4",
            chunks=(1024, D), compression="lzf", shuffle=True
        )
        f.create_dataset("labels", data=labels, dtype="i2",
            chunks=(1024,), compression="gzip", compression_opts=4, shuffle=True)

        mags = np.stack([g, r, z], axis=1)                  # shape (N, 3)
        f.create_dataset("mags_grz", data=mags, dtype="f4",
            chunks=(1024, 3), compression="gzip", compression_opts=4, shuffle=True)
        f["mags_grz"].attrs["columns"] = np.array(["g","r","z"], dtype="S1")

def load_model(model_type="astroclip"):
    if model_type == "astroclip":
        model = AstroClipModel.load_from_checkpoint(
            checkpoint_path = "astroclip.ckpt",
        )
    if model_type == "astrodino":
        class config:
            output_dir = "/pscratch/sd/k/kendrick/astroclip_root/outputs/astrodino"
            config_file = "/global/homes/k/kendrick/astroclip_project/AstroCLIP/astroclip/astrodino/config.yaml"
            pretrained_weights = "/pscratch/sd/k/kendrick/astroclip_root/pretrained/astrodino.ckpt"
            opts = []

        sys.stdout = open(os.devnull, "w")  # Redirect stdout to null
        model, _ = setup_and_build_model(config())
        sys.stdout = sys.__stdout__  # Reset stdout
    
    if model_type == "spherexclip":
        ckpt_path = "/pscratch/sd/k/kendrick/astroclip_root/outputs/astroclip-test-alignment/5mr2j4co/checkpoints/last.ckpt"

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"]

        image_encoder = ImageHead(
            config = "AstroCLIP/astroclip/astrodino/config.yaml",
            model_weights = "/pscratch/sd/k/kendrick/astroclip_root/pretrained/astrodino.ckpt",
            save_directory="/pscratch/sd/k/kendrick/astroclip_root/outputs/astrodino"
        )

        spectrum_encoder = SpectrumHead()
        model = SPHEREXClipModel(
            image_encoder=image_encoder,
            spectrum_encoder=spectrum_encoder,
        )

        model.load_state_dict(state_dict, strict=False)
    
    return model

def compute_embeddings():
    # galaxy_samples, star_samples = create_datasets()
    samples = create_datasets()
    train_loader = get_dataloaders(samples)

    model = load_model("spherexclip")
    model.cuda()

    train_embeddings, train_labels, train_mags = process_data(model, train_loader)
    #test_embeddings, test_labels, test_mags = process_data(model, test_loader)

    save_data(train_embeddings, train_labels, train_mags, STORAGE_ROOT + "/spherexclip_cosmos_outputs_full")
    #save_data(test_embeddings, test_labels, test_mags, STORAGE_ROOT + "/spherexclip_mlp_test_outputs_full")

if __name__ == "__main__":
    compute_embeddings()