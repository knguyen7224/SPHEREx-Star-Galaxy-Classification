# Copyright 2020 The HuggingFace Datasets Authors and the current dataset script contributor.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import datasets
from datasets import Features, Value, Sequence
from datasets.data_files import DataFilesPatternsDict
from pathlib import Path
from astropy.table import Table
import itertools
import h5py
import numpy as np


_CITATION = r"""% CITATION
@ARTICLE{2024ApJ...972...68F,
       author = {{Feder}, Richard M. and {Masters}, Daniel C. and {Lee}, Bomee and {Bock}, James J. and {Chiang}, Yi-Kuan and {Choi}, Ami and {Dor{\'e}}, Olivier and {Hemmati}, Shoubaneh and {Ilbert}, Olivier},
        title = "{The Universe SPHEREx Will See: Empirically Based Galaxy Simulations and Redshift Predictions}",
      journal = {\apj},
     keywords = {Cosmology, Spectrophotometry, Redshift surveys, Emission line galaxies, Large-scale structure of the universe, 343, 1556, 1378, 459, 902, Astrophysics - Cosmology and Nongalactic Astrophysics, Astrophysics - Astrophysics of Galaxies},
         year = 2024,
        month = sep,
       volume = {972},
       number = {1},
          eid = {68},
        pages = {68},
          doi = {10.3847/1538-4357/ad596d},
archivePrefix = {arXiv},
       eprint = {2312.04636},
 primaryClass = {astro-ph.CO},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2024ApJ...972...68F},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
"""

_ACKNOWLEDGEMENTS = r"""% ACKNOWLEDGEMENTS
Part of this work was done at the Jet Propulsion Laboratory, California Institute of Technology, under a contract with the National Aeronautics and Space Administration. 

We also acknowledge support from the SPHEREx project under a contract from the NASA/GODDARD Space Flight Center to the California Institute of Technology.
"""

_DESCRIPTION = """
This dataset contains simulated SPHEREx photometry for 166k+44k sources, based on continuum fits to 30-band COSMOS (166k) photometry. 
Provided are the noiseless photometry, the emission line catalogs, and noisy photometry at nominal full-sky and deep-field survey depths.

While the SEDs are template-based, the sources they correspond to are on the sky and the catalog can be cross-matched to real data from external surveys (e.g., HSC, Legacy Survey, DESI, etc.).
"""


_HOMEPAGE = "https://zenodo.org/records/11406518"

_LICENSE = "CC BY 4.0"

_VERSION = "1.0.0"

_FLOAT_FEATURES = [
        'redshift',
        'mass_best', \
        'ebv',\
        'dustlaw', \
        'imag', \
        'ra', \
        'dec', \
        'ew_ha', \
        'F_H_alpha', \
        'F_Pa_alpha', \
        'F_OIIIa', \
        'F_OIIIb', \
        'F_OII', \
        'F_NIIa', \
        'F_NIIb'
    ]


class SPHEREx(datasets.GeneratorBasedBuilder):
    VERSION = _VERSION

    # BUILDER_CONFIGS = [
    #     datasets.BuilderConfig(name="spherex_noiseless", version=VERSION,\
    #                  data_files=DataFilesPatternsDict.from_patterns(
    #             {"train": ["healpix=*/train_*.hdf5"], }), description=None), \
    #     datasets.BuilderConfig(name="spherex_obs_fullsky", version=VERSION, data_files=None, description=None), \
    #     datasets.BuilderConfig(name="spherex_obs_deep", version=VERSION, data_files=None, description=None)
    #     ]

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(name="spherex_obs_fullsky", version=VERSION,\
                    data_files=DataFilesPatternsDict.from_patterns(
                {"train": ["healpix=*/train_obs_fullsky.hdf5"], "valid":["healpix=*/valid_obs_fullsky.hdf5"]}), description=None), \
        datasets.BuilderConfig(name="spherex_obs_deep", version=VERSION, \
                    data_files=DataFilesPatternsDict.from_patterns(
                {"train": ["healpix=*/train_obs_deep.hdf5"], "valid":["healpix=*/valid_obs_deep.hdf5"]}), description=None)
        ]

    DEFAULT_CONFIG_NAME = "spherex_obs_deep"


    _spectrum_length = 102

    @classmethod
    def _info(self):
        """ Defines the features available in this dataset.
        """

        # all sources have homogenized filters, same wavelengths. 
        # flux error would be optional or set to zero for noiseless case.
        # not spec spectrum, ivar, etc.
        features = {
        'spectrum': Sequence(feature={
            'flux': Value('float32'),
            'ivar': Value('float32'),
            'lambda': Value('float32'), 
            'noiseless_flux': Value('float32')}, 
            length=self._spectrum_length
            )
        }

        for f in _FLOAT_FEATURES:
            features[f] = Value("float32")

        features["object_id"] = Value("string")

        ACKNOWLEDGEMENTS = "\n".join([f"% {line}" for line in _ACKNOWLEDGEMENTS.split("\n")])

        return datasets.DatasetInfo(
            # This is the description that will appear on the datasets page.
            description=_DESCRIPTION,
            # This defines the different columns of the dataset and their types
            features=Features(features),
            # Homepage of the dataset for documentation
            homepage=_HOMEPAGE,
            # License for the dataset if available
            license=_LICENSE,
            # Citation for the dataset
            citation=ACKNOWLEDGEMENTS + "\n" + _CITATION,
        )

    def _split_generators(self, dl_manager):
        """We handle string, list and dicts in datafiles"""
        if not self.config.data_files:
            raise ValueError(
                f"At least one data file must be specified, but got data_files={self.config.data_files}"
            )
        splits = []
        for split_name, files in self.config.data_files.items():
            if isinstance(files, str):
                files = [files]
            splits.append(
                datasets.SplitGenerator(name=split_name, gen_kwargs={"files": files})
            )
        return splits


    def _generate_examples(self, files, object_ids=None):
        """ Yields examples as (key, example) tuples.
        """
        for j, file in enumerate(files):
            with h5py.File(file, "r") as data:
                if object_ids is not None:
                    keys = object_ids[j]
                else:
                    keys = data["object_id"]

                # Preparing an index for fast searching through the catalog
                sort_index = np.argsort(data["object_id"])
                sorted_ids = data["object_id"][:][sort_index]

                for k in keys:
                    # Extract the indices of requested ids in the catalog
                    i = sort_index[np.searchsorted(sorted_ids, k)]

                    # spectrum = data['spec'][i]
                    # n_bands, _ = spectrum.shape
                    # band_arr = np.array([np.ones(seq_len) * band for band in range(n_bands)]).flatten().astype('int')
                    # convert to dict of lists
                    # example = {'spectrum'}
                    example = {'spectrum':  {
                                    "flux": data['spectrum_flux'][i],
                                    "ivar": data['spectrum_ivar'][i],
                                    "lambda": data['spectrum_lambda'][i], 
                                    "noiseless_flux": data['spectrum_noiseless'][i]
                        }}

                    # Add all other requested features
                    for f in _FLOAT_FEATURES:
                        example[f] = data[f][i].astype('float32')

                    # Add object_id
                    example["object_id"] = str(data["object_id"][i])

                    yield str(data['object_id'][i]), example