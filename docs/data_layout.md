# Input files

All paths are relative to `DATA_ROOT`. None of these files is included in the repository.

## Scans

Every participant has one folder holding four NIfTI files on the scan grid (0.52 × 0.52 × 1.8 mm in the article):

| File | Content |
|---|---|
| `mag.nii.gz` | Magnitude, shape (x, y, z, 5): the five echoes (TE 6.71, 10.62, 14.53, 18.44, 22.35 ms). |
| `phase.nii.gz` | Phase in radians, same shape. |
| `cmb_mask.nii.gz` | Marker of each read CMB: 1 = Definite, 2 = Possible, 0 elsewhere. Empty for host scans. |
| `ignore_mask.nii.gz` | Other marked findings, kept at least 5 mm away from inserted lesions. |

The main field direction is taken from the affine of `mag.nii.gz`.

## Tables in `_adni_scan/`

| File | Columns |
|---|---|
| `master_subjects.csv` | `subject`, `path` (the participant folder above), `group` (`cmb_subject` for participants with read CMBs; host scans otherwise), `tilt_deg` (angle between the main field and the slice axis). |
| `design/hosts_main.txt` | The host scans, one ID per line. A host is a scan with an explicit read of no findings. |
| `adni_cmb_calibration_v2.csv` | One row per real CMB: `subject`, `comp` (component number of the marker in `cmb_mask`, from `scipy.ndimage.label`), `status` (Definite or Possible), and the six lesion measures computed with `measure()` of the generator after re-centring on the darkest voxel near the marker: `dR2s_recentred`, `p0_1`, `p1_2`, `p2_3`, `ring_dphi_e5`, `axial_dphi_e5`. The Definite rows give the ΔR2* targets of the generator. |

## Noise model in `_adni_synthetic/validation/`

`noise_model_hosts.json` holds, for each host, the lag-1 correlation of the noise along x, y and z measured in the air background (`rho_air`) and a fallback residual noise level for each echo (`sigma_res_ph`). The generator estimates the noise level of each patch from the scan itself and uses the fallback only where that estimate is not possible.

## Synthetic datasets in `_adni_synthetic/`

The generator writes one `.npz` file per volume (8 CMBs then 2 mimics) with arrays:

| Array | Shape | Content |
|---|---|---|
| `mag`, `phase` | (10, 5, 48, 48, 16) | Synthetic patches, all echoes. |
| `phi5`, `dB` | (10, 48, 48, 16) | Lesion phase at TE 22.35 ms (rad) and field change δb (ppm). |
| `sph` | (10, 48, 48, 16) | The lesion sphere. |
| `lab_cmb`, `lab_mim` | (10, 48, 48, 16) | 3 × 3 × 1 marker at the lesion centre. |
| `origin` | (10, 3) | Voxel index of the patch corner in the host scan. |
| `kind` | (10,) | 0 = CMB, 1 = mimic. |

A dataset folder (for example `dataset_v2_x5`) holds `manifest.csv` (one row per volume, with `host`, `variant`, `patch_file` and a SHA-256 checksum), `lesions_all_variants.csv` (the drawn and used settings of every lesion) and `measured_all_variants.csv` (the six lesion measures of every lesion). `src/synthetic_loader.py` pastes the patches into the host scan to rebuild a full volume.
