import numpy as np
import h5py
import glob
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse



from astropy.table import Table, vstack
import astropy.units as u

import builder_config as config

def read_hdf5_filtered(path, imag_cutoff=21.0, chunk_size=10000):
    print(f"Loading file: {path}")

    with h5py.File(path, "r") as f:
        imag = f["imag"]

        result = {k: [] for k in f.keys()}
        for i in tqdm(range(0, len(imag), chunk_size)):
            chunk = imag[i:i+chunk_size]
            
            chunk_mask = np.isfinite(chunk) & (chunk < imag_cutoff)
            chunk_idx = np.nonzero(chunk_mask)[0] + i 
        
            for k in f.keys():
                result[k].append(f[k][chunk_idx])

        result = {k: np.concatenate(v, axis=0) for k, v in result.items()}

        return result

def process_chunk(chunk, bricks, start_idx):
    brick_names_chunk = np.empty(len(chunk), dtype='S8')

    for i, (ra, dec) in enumerate(zip(chunk['ra'], chunk['dec'])):
        match = (
            (ra >= bricks['ra1']) & (ra < bricks['ra2']) &
            (dec >= bricks['dec1']) & (dec < bricks['dec2'])
        )
        if np.any(match):
            brick_names_chunk[i] = bricks['brickname'][match][0]
        else:
            brick_names_chunk[i] = ''

    return start_idx, brick_names_chunk

def get_source_bricks(sources, bricks, num_chunks=4):
    chunk_size = len(sources) // num_chunks
    chunks = [sources[i:i + chunk_size] for i in range(0, len(sources), chunk_size)]

    with ProcessPoolExecutor() as executor:
        futures = []
        for idx, chunk in enumerate(chunks):
            futures.append(executor.submit(process_chunk, chunk, bricks, idx * chunk_size))

        brick_names = np.empty(len(sources), dtype='S8')
        for future in tqdm(as_completed(futures), total=len(futures)):
            start_idx, brick_names_chunk = future.result()
            brick_names[start_idx:start_idx + len(brick_names_chunk)] = brick_names_chunk

    return brick_names

def create_sweep_table(data_path, output_name, imag_cutoff=21.0, return_table=False):
    print("loading data files")
    data_filenames = glob.glob(os.path.join(data_path, "healpix=*", "train_obs_deep.hdf5"))
    data_imag_cut = [read_hdf5_filtered(file, imag_cutoff=imag_cutoff) for file in data_filenames]

    merged_table = vstack([Table(d) for d in data_imag_cut])

    bricks = Table.read(config.LEGACYSURVEY_ROOT_DIR + "dr10/south/survey-bricks-dr10-south.fits.gz")

    print("getting brick names")
    brick_names = get_source_bricks(merged_table, bricks)
    merged_table['BRICKNAME'] = brick_names
 
    merged_table['ra'].unit = u.deg
    merged_table['dec'].unit = u.deg

    merged_table.write(config.OUTPUT_DIR + output_name + ".fits", format='fits', overwrite=True)

    if return_table:
        return merged_table

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create cutouts from a sweep file")
    
    parser.add_argument('data_path', type=str, help="Path to data directory")
    parser.add_argument('output_name', type=str, help="Name of the output file")
    parser.add_argument('--imag_cutoff', type=float, default=21.0, help="Cutoff for i-band magnitude")
    
    args = parser.parse_args()

    create_sweep_table(args.data_path, args.output_name, args.imag_cutoff)

    


