
import os
import numpy as np, pandas as pd, nibabel as nib
PATCH = (48, 48, 16)                 # lesion patch in voxels (x, y, z) = 25 x 25 x 29 mm
HALF = np.array([24, 24, 8])         # lesion centre inside a patch
TE_MS = np.array([6.71, 10.62, 14.53, 18.44, 22.35])
VOXEL_MM = (0.5208, 0.5208, 1.8)

class SyntheticDataset:
    # One entry = one real CMB-free host volume with N synthetic lesions pasted in.
    def __init__(self, dataset="dataset_v2", root="/content/drive/MyDrive/Final data/_adni_synthetic"):
        self.root = root; self.dir = os.path.join(root, dataset)
        self.manifest = pd.read_csv(os.path.join(self.dir, "manifest.csv"))
        self.lesions = pd.read_csv(os.path.join(self.dir, "lesions_all_variants.csv"))
        self.ids = self.manifest.volume_id.tolist()
    def __len__(self): return len(self.ids)
    def row(self, volume_id): return self.manifest[self.manifest.volume_id == volume_id].iloc[0]
    def patches(self, volume_id):
        # small and fast (no host volume): per lesion arrays, first axis = lesion
        r = self.row(volume_id); z = np.load(os.path.join(self.root, r.patch_file))
        return {k: z[k] for k in ("mag", "phase", "phi5", "dB", "sph", "lab_cmb", "lab_mim", "origin", "kind")}
    def load(self, volume_id, with_host=False):
        # full volume = real host with the synthetic patches pasted in. Arrays are (x, y, z) or (x, y, z, echo).
        r = self.row(volume_id); mi = nib.load(r.host_mag)
        mag = np.asarray(mi.dataobj, dtype=np.float32); ph = np.asarray(nib.load(r.host_phase).dataobj, dtype=np.float32)
        host = (mag.copy(), ph.copy()) if with_host else None
        p = self.patches(volume_id); shape = mag.shape[:3]
        target = np.zeros(shape, np.float32); dB = np.zeros(shape, np.float32); cmb = np.zeros(shape, np.uint8); mim = np.zeros(shape, np.uint8); inp = np.zeros(shape, bool)
        for i in range(len(p["kind"])):
            sl = tuple(slice(int(a), int(a) + n) for a, n in zip(p["origin"][i], PATCH))
            mag[sl] = np.moveaxis(p["mag"][i], 0, -1); ph[sl] = np.moveaxis(p["phase"][i], 0, -1)
            target[sl] = p["phi5"][i]; dB[sl] = p["dB"][i]; inp[sl] = True
            cmb[sl] = np.maximum(cmb[sl], p["lab_cmb"][i]); mim[sl] = np.maximum(mim[sl], p["lab_mim"][i])
        out = dict(mag=mag, phase=ph, target_phi5=target, dB=dB, cmb_label=cmb, mimic_label=mim, in_patch=inp, affine=mi.affine,
                   origins=p["origin"], centres=p["origin"] + HALF, kinds=p["kind"], volume_id=volume_id, host=r.host, variant=int(r.variant))
        if with_host: out["host_mag"], out["host_phase"] = host
        return out
