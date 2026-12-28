# Synthetic cerebral microbleeds with matched magnitude and phase

Code for the article *A susceptibility-based model for inserting synthetic cerebral microbleeds with matched magnitude and phase into real multi-echo MRI*.

The model inserts synthetic cerebral microbleeds (CMBs) and calcification-like mimics into real multi-echo gradient-echo scans. Each lesion is a sphere of magnetic susceptibility. Its field is computed along the scan's own main field direction with a sub-voxel dipole model, the signal loss is calibrated on real CMBs, and noise is added that matches the local noise of the host scan. Every lesion is stored with its magnitude and phase at all echoes, its field and its sphere.

## Contents

| Path | What it does |
|---|---|
| `scripts/01_generate_synthetic_cmbs.py` | The generator. Writes 8 CMBs and 2 mimics into each host scan for each variant, with a fixed seed per volume, and the per-lesion tables. |
| `scripts/02_validate_and_compare.py` | The implementation and realism checks and the real-versus-synthetic comparison figures for one synthetic dataset. |
| `scripts/03_realism_tests.py` | The realism tests of the article: equivalence test of the six lesion measures, real-versus-synthetic classifier (analysis plan below), magnitude-only baseline, wider susceptibility range, mimics at the strength of real calcifications, and CMB-versus-mimic classifier. |
| `src/synthetic_loader.py` | Rebuilds a full synthetic volume from its host scan and its saved patches. |
| `analysis_plan/preregistration.json` | The analysis plan of the real-versus-synthetic classifier, saved before any classifier result was seen. |
| `docs/data_layout.md` | The input files the scripts expect and how each is defined. |

Each script is a single Google Colab cell and also runs as a plain Python script. Every step prints PASS or FAIL.

## Data

No data are included. The scans come from the Alzheimer's Disease Neuroimaging Initiative (ADNI) and are available to approved researchers from the ADNI data archive (https://adni.loni.usc.edu). The synthetic volumes are derived from ADNI scans and are therefore not redistributed. `docs/data_layout.md` lists the input files and how to prepare them.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. A CPU is enough. Generating one variant of 49 hosts takes about one hour.

## How to run

1. Prepare the inputs under one folder and set `DATA_ROOT` to it (`export DATA_ROOT=/path/to/data`; in Colab the default is `/content/drive/MyDrive/Final data`).
2. `python scripts/01_generate_synthetic_cmbs.py` (set `CMB_VARIANTS=0` for variant 0 only; set `MODE = 'mini'` in the script for a quick test on 6 hosts).
3. `python scripts/02_validate_and_compare.py` (`CMB_SOURCE` names the dataset folder to check).
4. `python scripts/03_realism_tests.py`. Its results go to `DATA_ROOT/_paper1_revision/` and are zipped as `DATA_ROOT/_paper1_revision.zip`. Real participants and hosts appear only as codes (r01, h01, ...).

The same seed gives the same volume: each volume is seeded with `SeedSequence([0, variant, host])`.

## Analysis plan of the classifier test

The plan in `analysis_plan/preregistration.json` was written and hashed before the classifier was run. To check the hash:

```python
import json, hashlib
p = json.load(open('analysis_plan/preregistration.json'))
print(hashlib.sha256(json.dumps(p['preregistration'], sort_keys=True, indent=1).encode()).hexdigest())
# 20989a1b4afdc0b3440c4c370bdfafdb74ab076b367623110c7743c04da193ee
```

## Licence

MIT (see `LICENSE`).

## Acknowledgement

Data used in preparation of the article were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such, the investigators within the ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in analysis or writing of the report. A complete listing of ADNI investigators can be found at: http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf.

Data collection and sharing for the Alzheimer's Disease Neuroimaging Initiative (ADNI) is funded by the National Institute on Aging (National Institutes of Health Grant U19 AG024904). The grantee organisation is the Northern California Institute for Research and Education. In the past, ADNI has also received funding from the National Institute of Biomedical Imaging and Bioengineering, the Canadian Institutes of Health Research, and private sector contributions through the Foundation for the National Institutes of Health (FNIH).
