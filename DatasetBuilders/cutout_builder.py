import os
import numpy as np
import h5py
from PIL import Image, ImageOps
from filelock import FileLock
from concurrent.futures import ProcessPoolExecutor
import argparse
from tqdm import tqdm

from astropy.table import Table, join
from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D

import builder_config as config

ARCSEC_PER_PIXEL = 0.262
_healpix_nside = 16
_cutout_size = 160
_filters = ['DES-G', 'DES-R', 'DES-I', 'DES-Z']

_utf8_filter_type = h5py.string_dtype("utf-8", 5)
_utf8_filter_typeb = h5py.string_dtype("utf-8", 16)

def process_brick(brick_name, brick, legacysurvey_root_dir):
    """Process each brick."""
    #print(f"Process brick {brick_name}")
    brick_group = brick_name[:3]

    # Load all the images for this brick
    images = {}
    brick_path = os.path.join(legacysurvey_root_dir, f'dr10/south/coadd/{brick_group}/{brick_name}')
    
    # Check if the path to this brick exists, if not, we skip it
    if not os.path.exists(brick_path):
        return []

    for band in ['image-g', 'image-r', 'image-i', 'image-z', 
                 'invvar-g', 'invvar-r', 'invvar-i', 'invvar-z',
                 'maskbits']:
        image_filename = os.path.join(legacysurvey_root_dir, f'dr10/south/coadd/{brick_group}/{brick_name}', 'legacysurvey-{}-{}.fits.fz'.format(brick_name, band))
        with fits.open(image_filename) as hdul:
            images[band] = hdul[1].copy()


    model_image_filename = os.path.join(legacysurvey_root_dir,
        f"dr10/south/coadd/{brick_group}/{brick_name}",
        f"legacysurvey-{brick_name}-blobmodel.jpg",
    )
    model_image = Image.open(model_image_filename)
    model_image = ImageOps.flip(model_image)
    model_image = np.array(model_image)
    model_image = np.moveaxis(model_image, -1, 0)  # Reshape C, H, W

    rgb_image_filename = os.path.join(
        legacysurvey_root_dir,
        f"dr10/south/coadd/{brick_group}/{brick_name}",
        f"legacysurvey-{brick_name}-image.jpg",
    )
    rgb_image = Image.open(rgb_image_filename)
    rgb_image = ImageOps.flip(rgb_image)
    rgb_image = np.array(rgb_image)
    rgb_image = np.moveaxis(rgb_image, -1, 0)  # Reshape C, H, W

    # Post processing the mask to make it binary
    data = images['maskbits'].data 
    maskclean = np.ones_like(data, dtype=bool)
    set_maskbits = [0, 1, 2, 3, 4, 5, 6, 7, 11, 14, 15]         
    for bit in set_maskbits:
        maskclean &= (data & 2**bit)==0
    images['maskbits'].data = maskclean.astype(data.dtype)

    out_images = []
    for obj in tqdm(brick, desc=f"Processing Brick {brick_name}"):
        # Create a cutout for each band
        ra, dec = obj['ra'], obj['dec']
        wcs = WCS(images['image-g'].header)
        x, y = wcs.all_world2pix(ra, dec, 1)
        position = (x, y)
        size = (_cutout_size, _cutout_size)

        # Build image
        image = []
        for band in ['image-g', 'image-r', 'image-i', 'image-z']:
            image.append(Cutout2D(images[band].data, position, size, wcs=wcs).data)
        image = np.stack(image, axis=0)

        image_dim = image.shape[1:]
        # Skip cutouts who don't have the expected dimension
        if image_dim != size:
            continue

        # Build inverse variance
        invvar = []
        for band in ['invvar-g', 'invvar-r', 'invvar-i', 'invvar-z']:
            invvar.append(Cutout2D(images[band].data, position, size, wcs=wcs).data)
        invvar = np.stack(invvar, axis=0)

        # Build mask
        mask = Cutout2D(images['maskbits'].data, position, size, wcs=wcs).data

        obj_data = {
            "gid": obj["gid"],
            "image_band": np.array(
                [f.lower().encode("utf-8") for f in _filters],
                dtype=_utf8_filter_type,
            ),
            "image_ivar": invvar,
            "image_array": image,
            "image_mask": mask.astype("bool"),
            "image_scale": np.array([ARCSEC_PER_PIXEL for f in _filters]).astype(
                np.float32
            )
        }
        if obj_data["image_mask"].all():
            out_images.append(obj_data)

    return out_images

def processing_fn(group: Table, legacysurvey_root_dir: str, group_filename: str, max_workers=10, batch_size=10):
    """Function that processes all the bricks that fall in a given healpix index"""
    # Create the output directory if it does not exist
    out_path = os.path.dirname(group_filename)
    if not os.path.exists(out_path):
        os.makedirs(out_path, exist_ok=True)

    print(f"Process healpix {group_filename}.")

    # Create unique object ids for the group
    group['gid'] = np.arange(len(group))

    # Group the objects by brick
    bricks = group.group_by('BRICKNAME')

    for i in range(0, len(bricks.groups), batch_size):
        brick_batch = bricks.groups[i:i+batch_size]
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for brick in brick_batch.groups:
                brick_name = brick['BRICKNAME'][0]
                futures.append(executor.submit(process_brick, brick_name, brick, legacysurvey_root_dir))

            # Collect the results
            out_images = []
            for future in futures:
                result = future.result()
                out_images.extend(result)

            if len(out_images) == 0:
                return

        # Aggregate all images into an astropy table
        print("Creating Astropy Table")
        images = Table({k: [d[k] for d in out_images] for k in out_images[0].keys()})

        # Join on object_id with the input catalog
        print("Joining Table")
        catalog = join(group, images, 'gid', join_type='inner')

        print("Writing to file")
        with FileLock(group_filename + ".lock"):
            if os.path.exists(group_filename):
                # Load the existing file and concatenate the data with current data
                with h5py.File(group_filename, 'a') as hdf5_file:
                    for key in catalog.colnames:
                        shape = catalog[key].shape
                        hdf5_file[key].resize(hdf5_file[key].shape[0] + shape[0], axis=0)
                        hdf5_file[key][-shape[0]:] = catalog[key]
                    hdf5_file.flush() 
            else:           
                # This is the first time we write the file, so we define the datasets
                with h5py.File(group_filename, 'w') as hdf5_file:
                    for key in catalog.colnames:
                        shape = catalog[key].shape
                        if len(shape) == 1:
                            hdf5_file.create_dataset(key, data=catalog[key], compression="lzf", chunks=True, maxshape=(None,))
                        else:
                            hdf5_file.create_dataset(key, data=catalog[key], compression="lzf", chunks=True, maxshape=(None, *shape[1:]))
                    hdf5_file.flush() 

        print("Finished writing to file")
        del catalog, images, out_images

def create_map_args(groups, output_name):
    map_args = []
    for group in groups.groups:
        group_filename = os.path.join(config.OUTPUT_DIR, output_name, 'healpix={}/001-of-001.hdf5'.format(group['healpix'][0]))
        map_args.append((group, config.LEGACYSURVEY_ROOT_DIR, group_filename))

    return map_args

def create_cutouts(sweep_file_path, output_name):
    parent_sample = Table.read(sweep_file_path)
    groups = parent_sample.group_by('healpix')

    map_args = create_map_args(groups, output_name)

    for args in map_args:
        processing_fn(*args)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create cutouts from a sweep file")
    
    parser.add_argument('sweep_file_path', type=str, help="Path to the sweep file")
    parser.add_argument('output_name', type=str, help="Name of the output directory")
    
    args = parser.parse_args()

    create_cutouts(args.sweep_file_path, args.output_name)