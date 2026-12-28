# Synthetic cerebral microbleeds with matched magnitude and phase in real multi-echo GRE scans: the generator.
# Run in Google Colab or locally. DATA_ROOT is the folder that holds _adni_scan/ and receives _adni_synthetic/ (see docs/data_layout.md).
# Set MODE = 'mini' for a quick test on 6 hosts; 'full' generates every host and variant.
import os
import sys

DATA_ROOT = os.environ.get("DATA_ROOT") or ("/content/drive/MyDrive/Final data" if os.path.isdir("/content") else os.path.abspath("../data"))
WORK = "/content" if os.path.isdir("/content") else os.path.abspath("../work")
sys.path.append(os.path.abspath("../src"))

try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    class drive:
        @staticmethod
        def mount(*args, **kwargs):
            return None
import os, gc, json, time, datetime, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.stats import ks_2samp
drive.mount('/content/drive')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)
MODE = 'full'
PARENT = DATA_ROOT
SCAN = os.path.join(PARENT, '_adni_scan')
DES = os.path.join(SCAN, 'design')
SYN = os.path.join(PARENT, '_adni_synthetic')
RUN_NAME = 'v2_noise'
OUTDIR = os.path.join(SYN, RUN_NAME)
for sub in ('patches', 'per_host', 'qc'):
    os.makedirs(os.path.join(OUTDIR, sub), exist_ok=True)
# The paper's dataset (dataset_v2_x5) was made in two runs with these same settings: variant 0, then variants 1 to 4.
# Each volume has its own seed, SeedSequence([SEED, variant, host]), so the order of the runs does not matter.
VARIANTS = [int(v) for v in os.environ.get('CMB_VARIANTS', '0,1,2,3,4').split(',')]
N_CMB, N_MIMIC = (8, 2)
CHI_PPM = (0.1, 0.5)
RAD_MM = (0.6, 1.5)
GROW_MM = 0.2
MIMIC_CHI_PPM = (-0.8, -0.3)
HELD_OUT_FOLD = None
PHASE_SIGN = +1
EDGE_MM = 0.4
R2_GRID = [0, 10, 20, 40, 70, 110, 170, 250, 350, 500, 700, 1000]
SEED = 0
TE = np.array([6.71, 10.62, 14.53, 18.44, 22.35])
TE_S = TE * 0.001
GAMMA_BAR, B0_T = (42577000.0, 3.0)
PHI_PER_PPM = 2 * np.pi * GAMMA_BAR * B0_T * TE_S * 1e-06
UP = (3, 3, 6)
PATCH = (48, 48, 16)
HALF = np.array(PATCH) // 2
HPS = (3.0, 3.0, 1.0)

def r2s(S):
    if not np.all(np.isfinite(S)):
        return np.nan
    return -np.polyfit(TE, np.log(np.maximum(S, 1e-06)), 1)[0] * 1000

def fine_coords(vox):
    return [((np.arange(p * u) + 0.5) / u - 0.5) * v for p, u, v in zip(PATCH, UP, vox)]

def sphere_mask(co, ctr, r):
    return (co[0] - ctr[0])[:, None, None] ** 2 + (co[1] - ctr[1])[None, :, None] ** 2 + (co[2] - ctr[2])[None, None, :] ** 2 <= r * r

def dipole_field_ppm(chi_ppm, dv, b0):
    sh = chi_ppm.shape
    pad = tuple((2 * n for n in sh))
    chi_p = np.zeros(pad, np.float32)
    chi_p[:sh[0], :sh[1], :sh[2]] = chi_ppm
    kx, ky, kz = np.meshgrid(*[np.fft.fftfreq(n, d=d) for n, d in zip(pad, dv)], indexing='ij', sparse=True)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    D = 1.0 / 3.0 - (kx * b0[0] + ky * b0[1] + kz * b0[2]) ** 2 / k2
    D[0, 0, 0] = 0.0
    out = np.fft.ifftn(np.fft.fftn(chi_p) * D).real
    return out[:sh[0], :sh[1], :sh[2]].astype(np.float32)

def block_mean(a):
    return a.reshape(PATCH[0], UP[0], PATCH[1], UP[1], PATCH[2], UP[2]).mean(axis=(1, 3, 5))

def solve_intrinsic(u0, w, target, A, sg):
    base = r2s(A)

    def build(R):
        return np.stack([block_mean(u0[e] * np.exp(-(TE_S[e] * R) * w).astype(np.float32)) for e in range(5)])

    def meas(F):
        f = np.abs(F[:, HALF[0] - 1:HALF[0] + 2, HALF[1] - 1:HALF[1] + 2, HALF[2]]).reshape(5, -1).mean(axis=1)
        return r2s(np.sqrt((A * f) ** 2 + 2.0 * sg ** 2)) - base
    vals, Rs, Fs = ([], [], [])
    for R in R2_GRID:
        F = build(R)
        v = meas(F)
        vals.append(v)
        Rs.append(R)
        Fs.append(F)
        if v >= target:
            if len(Rs) == 1:
                return (float(R), float(v), F, False)
            lo_, hi_, Fhi, vhi = (Rs[-2], R, F, v)
            for _ in range(6):
                mid = 0.5 * (lo_ + hi_)
                Fm = build(mid)
                vm = meas(Fm)
                if vm < target:
                    lo_ = mid
                else:
                    hi_, Fhi, vhi = (mid, Fm, vm)
            return (float(hi_), float(vhi), Fhi, False)
    j = int(np.nanargmax(vals))
    return (float(Rs[j]), float(vals[j]), Fs[j], True)

def local_sigma(S, thr):
    ref = ndimage.gaussian_filter(S.real, (2, 2, 0.6)) + 1j * ndimage.gaussian_filter(S.imag, (2, 2, 0.6))
    ref = ref / np.maximum(np.abs(ref), 1e-06)
    x = (S * np.conj(ref)).imag[np.abs(S) > thr]
    return 1.4826 * np.median(np.abs(x - np.median(x)))

def make_brain(mag):
    m1 = mag[..., 0]
    b = ndimage.binary_opening(m1 > 0.25 * np.percentile(m1, 99), iterations=2)
    lab, n = ndimage.label(b)
    sizes = ndimage.sum(b, lab, range(1, n + 1))
    return ndimage.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))

def place(n, brain, ratio, m1s, ig, vox, shape, rng):
    dist = ndimage.distance_transform_edt(brain, sampling=vox)
    med = np.median(m1s[dist > 20.0])
    ok = (dist > 12.0) & (ratio > 0.6) & (ratio < 0.95) & (m1s > 0.6 * med) & (m1s < 1.6 * med)
    if ig.any():
        ok &= ~ndimage.binary_dilation(ig, iterations=10)
    for ax in range(3):
        idx = [slice(None)] * 3
        idx[ax] = slice(0, HALF[ax])
        ok[tuple(idx)] = False
        idx[ax] = slice(shape[ax] - HALF[ax] + 1, None)
        ok[tuple(idx)] = False
    cand = np.argwhere(ok)
    taken = []
    for i in rng.permutation(len(cand)):
        c = cand[i]
        if all((np.any(np.abs(c - t) >= np.array(PATCH)) for t in taken)):
            taken.append(c)
            if len(taken) == n:
                break
    return taken

def measure(mag, ph, ratio, brain, c, vox):
    w = (slice(c[0] - 3, c[0] + 4), slice(c[1] - 3, c[1] + 4), slice(c[2] - 1, c[2] + 2))
    sub = np.where(brain[w], ratio[w], np.inf)
    if not np.isfinite(sub).any():
        return None
    j = np.unravel_index(np.argmin(sub), sub.shape)
    c2 = np.array([w[0].start + j[0], w[1].start + j[1], w[2].start + j[2]])
    lo = np.maximum(c2 - np.array([40, 40, 12]), 0)
    hi = np.minimum(c2 + np.array([41, 41, 13]), mag.shape[:3])
    sl = tuple((slice(int(a), int(b)) for a, b in zip(lo, hi)))
    cl = c2 - lo
    mw, pw, bw = (mag[sl], ph[sl], brain[sl])
    core2 = np.zeros(mw.shape[:3], bool)
    core2[cl[0] - 1:cl[0] + 2, cl[1] - 1:cl[1] + 2, cl[2]] = True
    ctr = np.zeros_like(core2)
    ctr[tuple(cl)] = True
    dcore = ndimage.distance_transform_edt(~core2, sampling=vox)
    shell = (dcore > 5.0) & (dcore <= 8.0) & bw
    if shell.sum() < 50:
        return None
    Ss = np.array([np.median(mw[..., e][shell]) for e in range(5)])
    Sc = np.array([mw[..., e][core2].mean() for e in range(5)])
    dc = ndimage.distance_transform_edt(~ctr, sampling=vox)
    prof = []
    for a_, b_ in zip([0, 1, 2, 3, 4], [1, 2, 3, 4, 6]):
        m_ = (dc >= a_) & (dc < b_) & bw
        prof.append(float(np.median(mw[..., 4][m_]) / Ss[4]) if m_.sum() > 3 else np.nan)
    X, Y = np.meshgrid(np.arange(mw.shape[0]), np.arange(mw.shape[1]), indexing='ij')
    rr = np.sqrt(((X - cl[0]) * vox[0]) ** 2 + ((Y - cl[1]) * vox[1]) ** 2)
    ring, mid = ((rr >= 1.5) & (rr <= 4.0), rr <= 1.5)
    u = np.exp(1j * pw[..., 4])
    ref = u[shell].mean()
    ref = ref / abs(ref)
    dphi = np.angle(u * np.conj(ref))
    zc = cl[2]
    ax_ = [np.median(dphi[:, :, zc + dz][mid & bw[:, :, zc + dz]]) for dz in (-3, -2, 2, 3) if 0 <= zc + dz < dphi.shape[2]]
    return dict(shift_mm=float(np.linalg.norm((c2 - c) * vox)), dR2s=float(r2s(Sc) - r2s(Ss)), p0_1=prof[0], p1_2=prof[1], p2_3=prof[2], ring_e5=float(np.median(dphi[:, :, zc][ring & bw[:, :, zc]])), axial_e5=float(np.median(ax_)))

def b0_of(path):
    A = nib.load(os.path.join(path, 'mag.nii.gz')).affine
    R = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
    b = R.T @ np.array([0.0, 0.0, 1.0])
    return b / np.linalg.norm(b)
Xd = np.stack([np.ones(5), TE], 1)
Pd = np.linalg.pinv(Xd)
LEV = np.diag(Xd @ Pd)

def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))

def patch_sigma(Sh):
    L = np.log(np.maximum(np.abs(Sh), 1e-06)) + 1j * np.unwrap(np.angle(Sh), axis=0)
    R = L - np.tensordot(Xd, np.tensordot(Pd, L, axes=(1, 0)), axes=(1, 0))
    a1 = np.abs(Sh[0])
    med = np.median(a1)
    m = (a1 > 0.5 * med) & (a1 < 1.5 * med) & (np.abs(R.imag).max(axis=0) < 1.0)
    if m.sum() < 3000:
        return None
    out = np.zeros(5)
    for e in range(5):
        amp = float(np.median(np.abs(Sh[e])[m]))
        s_ph = amp * mad((R[e].imag - ndimage.gaussian_filter(R[e].imag, HPS))[m])
        s_mg = amp * mad((R[e].real - ndimage.gaussian_filter(R[e].real, HPS))[m])
        out[e] = 0.5 * (s_ph + s_mg) / np.sqrt(1 - LEV[e])
    return out

def gauss_lag1(sig):
    if sig < 0.15:
        return (0.0, 1.0)
    r = int(4 * sig + 0.5)
    x = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (x / sig) ** 2)
    g /= g.sum()
    return (float((g[:-1] * g[1:]).sum() / (g ** 2).sum()), float((g ** 2).sum()))

def sigma_for_rho(rho):
    if rho < 0.02:
        return 0.0
    lo, hi = (0.15, 4.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if gauss_lag1(mid)[0] < rho:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def coloured_noise(rng, shape, sg_px, norm):
    w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return (ndimage.gaussian_filter(w.real, sg_px, mode='wrap') + 1j * ndimage.gaussian_filter(w.imag, sg_px, mode='wrap')) / norm

def lag1_axis(f, ax):
    a = np.take(f, range(0, f.shape[ax] - 1), axis=ax)
    b = np.take(f, range(1, f.shape[ax]), axis=ax)
    return float(np.real(np.sum(a * np.conj(b))) / np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2)))
M = pd.read_csv(os.path.join(SCAN, 'master_subjects.csv')).set_index('subject')
pool = open(os.path.join(DES, 'hosts_main.txt')).read().split()
RC = pd.read_csv(os.path.join(SCAN, 'adni_cmb_calibration_v2.csv'))
real = RC[RC.status == 'Definite'].rename(columns={'dR2s_recentred': 'dR2s', 'ring_dphi_e5': 'ring_e5', 'axial_dphi_e5': 'axial_e5'}).copy()
held = json.load(open(os.path.join(DES, 'folds.json')))['folds'][HELD_OUT_FOLD] if HELD_OUT_FOLD else []
pool_dr = real[~real.subject.isin(held)].dR2s.values
NM = json.load(open(os.path.join(SYN, 'validation', 'noise_model_hosts.json')))
hosts = pool[::8][:6] if MODE == 'mini' else pool
NOISE = {}
for h in pool:
    rho = NM[h]['rho_air']
    sgp = (sigma_for_rho(min(max(rho['x'], 0), 0.9)), sigma_for_rho(min(max(rho['y'], 0), 0.9)), sigma_for_rho(min(max(rho['z'], 0), 0.9)))
    NOISE[h] = dict(sg_px=sgp, norm=float(np.sqrt(np.prod([gauss_lag1(s)[1] for s in sgp]))), fallback=np.array(NM[h]['sigma_res_ph']))
json.dump(dict(RUN_NAME=RUN_NAME, MODE=MODE, VARIANTS=VARIANTS, N_CMB=N_CMB, N_MIMIC=N_MIMIC, CHI_PPM=CHI_PPM, RAD_MM=RAD_MM, GROW_MM=GROW_MM, MIMIC_CHI_PPM=MIMIC_CHI_PPM, UP=UP, PATCH=PATCH, PHASE_SIGN=PHASE_SIGN, EDGE_MM=EDGE_MM, R2_GRID=R2_GRID, SEED=SEED, HELD_OUT_FOLD=HELD_OUT_FOLD, pool_n=int(len(pool_dr)), hosts=hosts, noise_model='patch residual sigma + gaussian colouring from air lag-1 correlation', HPS=HPS), open(os.path.join(OUTDIR, 'params.json'), 'w'), indent=1)
st = np.random.default_rng(123)
rho_t = {k: np.median([NM[h]['rho_air'][k] for h in pool]) for k in 'xyz'}
sgp = (sigma_for_rho(rho_t['x']), sigma_for_rho(rho_t['y']), sigma_for_rho(rho_t['z']))
nrm = float(np.sqrt(np.prod([gauss_lag1(s)[1] for s in sgp])))
nz = np.mean([[lag1_axis(coloured_noise(st, PATCH, sgp, nrm), ax) for ax in range(3)] for _ in range(20)], axis=0)
vz = np.var(coloured_noise(st, (96, 96, 32), sgp, nrm).real)
print(f"SELF-TEST coloured noise (median host): target lag-1 x {rho_t['x']:.2f}, y {rho_t['y']:.2f}, z {rho_t['z']:.2f} | generated {nz[0]:.2f}, {nz[1]:.2f}, {nz[2]:.2f} | component variance {vz:.2f} (should be 1.00)")
sim = (st.standard_normal((5,) + PATCH) + 1j * st.standard_normal((5,) + PATCH)) * 12.0
sim = sim + 1000 * np.exp(-0.02 * TE)[:, None, None, None] * np.exp(1j * (TE / 22.35)[:, None, None, None] * ndimage.gaussian_filter(st.standard_normal(PATCH), 3) * 1.5)
ps = patch_sigma(sim)
print('SELF-TEST patch sigma (true 12 per component):', None if ps is None else np.round(ps, 1).tolist())
assert ps is not None and np.all(np.abs(ps / 12 - 1) < 0.2), 'patch_sigma does not recover the true sigma'
assert np.all(np.abs(nz - np.array([rho_t['x'], rho_t['y'], rho_t['z']])) < 0.07) and abs(vz - 1) < 0.1, 'coloured noise does not match its target'
print(f'Hosts: {len(hosts)} | variants: {VARIANTS} | mode {MODE} | output: {OUTDIR}')

def run_host(host, variant):
    tag = f'{host}_v{variant}'
    pf = os.path.join(OUTDIR, 'patches', f'{tag}.npz')
    lf = os.path.join(OUTDIR, 'per_host', f'lesions_{tag}.csv')
    mf = os.path.join(OUTDIR, 'per_host', f'measured_{tag}.csv')
    tf = os.path.join(OUTDIR, 'per_host', f'tile_{tag}.npy')
    qf = os.path.join(OUTDIR, 'qc', f'qc_{tag}.png')
    if all((os.path.isfile(x) for x in (pf, lf, mf, tf, qf))):
        return 'skipped'
    path = M.loc[host, 'path']
    nm = NOISE[host]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, variant, int(host[:3]), int(host.split('_')[-1])]))
    mi = nib.load(os.path.join(path, 'mag.nii.gz'))
    mag = np.asarray(mi.dataobj, dtype=np.float32)
    phase = np.asarray(nib.load(os.path.join(path, 'phase.nii.gz')).dataobj, dtype=np.float32)
    ig = np.asarray(nib.load(os.path.join(path, 'ignore_mask.nii.gz')).dataobj) > 0
    assert not (np.asarray(nib.load(os.path.join(path, 'cmb_mask.nii.gz')).dataobj) > 0).any(), 'host has real CMBs'
    assert np.abs(phase).max() <= np.pi + 0.001, 'phase is not in radians'
    vox = np.array(mi.header.get_zooms()[:3], float)
    dv = vox / np.array(UP)
    co = fine_coords(vox)
    b0 = b0_of(path)
    brain = make_brain(mag)
    ratio = ndimage.gaussian_filter(mag[..., 4] / np.maximum(mag[..., 0], 1.0), (1, 1, 0.5))
    m1s = ndimage.gaussian_filter(mag[..., 0], (1, 1, 0.5))
    centers = place(N_CMB + N_MIMIC, brain, ratio, m1s, ig, vox, mag.shape[:3], rng)
    assert len(centers) > 0, 'no valid lesion positions'
    mag_s, ph_s = (mag.copy(), phase.copy())
    A_ = {k: [] for k in ('mag', 'phase', 'phi5', 'dB', 'sph', 'lab_cmb', 'lab_mim', 'origin', 'kind')}
    les_h = []
    box = np.zeros(mag.shape[:3], bool)
    tilt = float(M.loc[host, 'tilt_deg'])
    n_fb = 0
    for li, c in enumerate(centers):
        kind = 'cmb' if li < N_CMB else 'mimic'
        chi = rng.uniform(*(CHI_PPM if kind == 'cmb' else MIMIC_CHI_PPM))
        rad = rng.uniform(*RAD_MM)
        jit = rng.uniform(-0.5, 0.5, 3)
        tgt = float(rng.choice(pool_dr) * rng.lognormal(0.0, 0.15))
        sl = tuple((slice(int(a), int(a) + p) for a, p in zip(c - HALF, PATCH)))
        Sh = np.stack([mag[sl + (e,)] * np.exp(1j * phase[sl + (e,)]) for e in range(5)])
        sg = patch_sigma(Sh)
        if sg is None:
            sg = nm['fallback']
            n_fb += 1
        sg_old = np.array([local_sigma(Sh[e], 0.5 * np.median(np.abs(Sh[e]))) for e in range(5)])
        A = np.array([np.median(mag[sl + (e,)]) for e in range(5)])
        r_use = rad
        while True:
            sph = sphere_mask(co, (HALF + jit) * vox, r_use)
            w = ndimage.gaussian_filter(sph.astype(np.float32), sigma=tuple((EDGE_MM / d for d in dv)))
            w = (w / w.max()).astype(np.float32)
            delta = dipole_field_ppm(sph.astype(np.float32) * np.float32(chi), dv, b0)
            u0 = np.stack([np.exp(1j * PHASE_SIGN * PHI_PER_PPM[e] * delta).astype(np.complex64) for e in range(5)])
            R2L, tot, F, capped = solve_intrinsic(u0, w, tgt, A, sg)
            if not capped or r_use >= RAD_MM[1] - 1e-06:
                break
            r_use = min(RAD_MM[1], r_use + GROW_MM)
        for e in range(5):
            amp = sg[e] * np.sqrt(np.clip(1 - np.abs(F[e]) ** 2, 0, None))
            Sn = Sh[e] * F[e] + amp * coloured_noise(rng, F[e].shape, nm['sg_px'], nm['norm'])
            mag_s[sl + (e,)] = np.abs(Sn)
            ph_s[sl + (e,)] = np.angle(Sn)
        box[sl] = True
        A_['mag'].append(np.moveaxis(mag_s[sl], -1, 0).copy())
        A_['phase'].append(np.moveaxis(ph_s[sl], -1, 0).copy())
        A_['phi5'].append(block_mean(PHASE_SIGN * PHI_PER_PPM[4] * delta).astype(np.float32))
        A_['dB'].append(block_mean(delta).astype(np.float32))
        A_['sph'].append(block_mean(sph.astype(np.float32)).astype(np.float16))
        lab = np.zeros(PATCH, np.uint8)
        lab[HALF[0] - 1:HALF[0] + 2, HALF[1] - 1:HALF[1] + 2, HALF[2]] = 1
        A_['lab_cmb'].append(lab if kind == 'cmb' else np.zeros(PATCH, np.uint8))
        A_['lab_mim'].append(lab if kind == 'mimic' else np.zeros(PATCH, np.uint8))
        A_['origin'].append(np.array([int(a) for a in c - HALF]))
        A_['kind'].append(0 if kind == 'cmb' else 1)
        les_h.append(dict(host=host, variant=variant, id=li, kind=kind, centre_vox=(c + jit).round(1).tolist(), chi_ppm=round(chi, 3), radius_drawn=round(rad, 2), radius_used=round(r_use, 2), grown_mm=round(r_use - rad, 2), moment=round(chi * r_use ** 3, 3), target_dR2s=round(tgt, 1), R2L_intrinsic=round(R2L, 1), predicted_dR2s=round(float(tot), 1), capped=bool(capped), tilt_deg=tilt, sigma_e1=round(float(sg[0]), 2), sigma_e5=round(float(sg[4]), 2), sigma_v1style_e5=round(float(sg_old[4]), 2), sigma_fallback=bool(n_fb > 0 and sg is nm['fallback'])))
    changed = (mag_s != mag).any(axis=-1) | (ph_s != phase).any(axis=-1)
    fid_ok = not bool((changed & ~box).any())
    stk = {k: np.stack(A_[k]) for k in ('mag', 'phase', 'phi5', 'dB')}
    fin_ok = all((bool(np.isfinite(v).all()) for v in stk.values()))
    ph_ok = bool(np.abs(stk['phase']).max() <= np.pi + 0.001)
    for d in les_h:
        d.update(fidelity_ok=fid_ok, finite_ok=fin_ok, phase_ok=ph_ok)
    ratio_s = ndimage.gaussian_filter(mag_s[..., 4] / np.maximum(mag_s[..., 0], 1.0), (1, 1, 0.5))
    meas = []
    for d, c in zip(les_h, centers):
        m = measure(mag_s, ph_s, ratio_s, brain, c, vox)
        if m:
            m.update(host=host, variant=variant, id=d['id'], kind=d['kind'])
            meas.append(m)
    np.savez_compressed(pf, mag=stk['mag'], phase=stk['phase'], phi5=stk['phi5'], dB=stk['dB'], sph=np.stack(A_['sph']), lab_cmb=np.stack(A_['lab_cmb']), lab_mim=np.stack(A_['lab_mim']), origin=np.stack(A_['origin']), kind=np.array(A_['kind'], np.int8), host=host, variant=variant)
    pd.DataFrame(les_h).to_csv(lf, index=False)
    pd.DataFrame(meas, columns=['shift_mm', 'dR2s', 'p0_1', 'p1_2', 'p2_3', 'ring_e5', 'axial_e5', 'host', 'variant', 'id', 'kind']).to_csv(mf, index=False)
    np.save(tf, np.stack([A_['mag'][0][4][:, :, HALF[2]], A_['phase'][0][4][:, :, HALF[2]]]))
    show = [i for i in list(range(min(4, N_CMB))) + [N_CMB, N_CMB + 1] if i < len(centers)]
    fig, axs = plt.subplots(3, len(show), figsize=(2.3 * len(show), 7.0), squeeze=False)
    for j, i in enumerate(show):
        c = centers[i]
        xs = slice(c[0] - 24, c[0] + 24)
        ys = slice(c[1] - 24, c[1] + 24)
        z = c[2]
        for r_, (img, cmap, lim) in enumerate([(mag[xs, ys, z, 4], 'gray', (None, None)), (mag_s[xs, ys, z, 4], 'gray', (None, None)), (ph_s[xs, ys, z, 4], 'twilight', (-np.pi, np.pi))]):
            axs[r_, j].imshow(np.rot90(img), cmap=cmap, vmin=lim[0], vmax=lim[1])
            axs[r_, j].axis('off')
        axs[0, j].set_title(f"{les_h[i]['kind']} chi={les_h[i]['chi_ppm']} r={les_h[i]['radius_used']}", fontsize=7)
    fig.suptitle(f'{tag} (v2 noise): host TE 22.35 magnitude, synthetic magnitude, synthetic phase', fontsize=9)
    fig.savefig(qf, dpi=90, bbox_inches='tight')
    plt.close(fig)
    del mag, phase, mag_s, ph_s, ratio, ratio_s, m1s, changed
    gc.collect()
    return 'done'
jobs = [(h, v) for v in VARIANTS for h in hosts]
t0 = time.time()
fails = []
for k, (h, v) in enumerate(jobs, 1):
    t1 = time.time()
    try:
        r = run_host(h, v)
    except Exception as e:
        fails.append((h, v, str(e)[:150]))
        print(f'[{k:3d}/{len(jobs)}] FAILED {h} v{v}: {str(e)[:150]}')
        continue
    print(f'[{k:3d}/{len(jobs)}] {r:7s} {h} v{v} | {time.time() - t1:.0f}s | ETA {(time.time() - t0) / k * (len(jobs) - k) / 60:.0f} min')

def rd(prefix):
    fs = [os.path.join(OUTDIR, 'per_host', f'{prefix}_{h}_v{v}.csv') for h in hosts for v in VARIANTS]
    fr = [pd.read_csv(f) for f in fs if os.path.isfile(f)]
    return pd.concat(fr, ignore_index=True)
L, MS = (rd('lesions'), rd('measured'))
L.to_csv(os.path.join(OUTDIR, 'lesions.csv'), index=False)
MS.to_csv(os.path.join(OUTDIR, 'measured_stats.csv'), index=False)

# ---- comparison with the earlier white-noise run (dataset_v1); skipped when that run is not present ----
if os.path.isfile(os.path.join(SYN, 'dataset_v1', 'lesions_all_variants.csv')):
    L1 = pd.read_csv(os.path.join(SYN, 'dataset_v1', 'lesions_all_variants.csv'))
    M1 = pd.read_csv(os.path.join(SYN, 'dataset_v1', 'measured_all_variants.csv'))
    key = pd.DataFrame(sorted(set(zip(L.host, L.variant))), columns=['host', 'variant'])
    L1 = L1.merge(key, on=['host', 'variant'])
    M1 = M1.merge(key, on=['host', 'variant'])

    def pa(d):
        return 100 * int(((d.ring_e5 < 0) & (d.axial_e5 > 0)).sum()) / max(len(d), 1)

    def summ(Ld, Md):
        c, S = (Ld[Ld.kind == 'cmb'], Md[Md.kind == 'cmb'])
        return dict(n_cmb=len(S), cap_pct=round(100 * c.capped.mean(), 1), R2L_median=round(c.R2L_intrinsic.median(), 1), grown_pct=round(100 * (c.grown_mm > 0).mean()), below10=int((c.predicted_dR2s < 10).sum()), dR2s=round(S.dR2s.median(), 1), p0_1=round(S.p0_1.median(), 2), p1_2=round(S.p1_2.median(), 2), ring_e5=round(S.ring_e5.median(), 3), paramag_pct=round(pa(S)), void_pct=round(100 * (S.p0_1 < 0.1).mean(), 1))
    P = L.merge(L1, on=['host', 'variant', 'id'], suffixes=('', '_v1'))
    same = float(((P.chi_ppm == P.chi_ppm_v1) & (P.radius_drawn == P.radius_drawn_v1) & (P.target_dR2s == P.target_dR2s_v1) & (P.centre_vox == P.centre_vox_v1)).mean()) if len(P) else 0.0
    print(f'Same lesion draws as v1 (chi, drawn radius, target, position): {same:.1%} of {len(P)} lesions (this keeps the v1 vs v2 comparison paired)')
    tab = pd.DataFrame({'real Definite': summ(real.assign(kind='cmb', capped=False, R2L_intrinsic=np.nan, grown_mm=0, predicted_dR2s=real.dR2s), real.assign(kind='cmb')), 'v1 (same lesions)': summ(L1, M1), 'v2 (new noise)': summ(L, MS)}).T
    print(f'\n===== v1 vs v2 on the same {len(key)} volumes =====\n', tab.to_string())
    s1, s5, so = (L.sigma_e1.median(), L.sigma_e5.median(), L.sigma_v1style_e5.median())
    print(f'\nNoise sigma used in v2 (median): echo 1 {s1:.1f}, echo 5 {s5:.1f} | the v1 estimator on the same patches gave {so:.1f} at echo 5 (v2 / v1 = {s5 / so:.2f}) | patches using the host-level fallback: {int(L.sigma_fallback.sum())} of {len(L)} lesions')
    S1_, S2_ = (MS[MS.kind == 'cmb'], MS[MS.kind == 'mimic'])

    def q(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return f'{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}]'
    print('\n===== REAL vs SYNTHETIC v2 (median [IQR]) =====')
    print(pd.DataFrame([(s, q(real[s]), q(S1_[s]), f'{ks_2samp(real[s].dropna(), S1_[s].dropna())[1]:.2f}') for s in ['dR2s', 'p0_1', 'p1_2', 'p2_3', 'ring_e5', 'axial_e5']], columns=['statistic', f'real (n={len(real)})', f'v2 CMBs (n={len(S1_)})', 'KS p']).to_string(index=False))
    iq = {s: np.percentile(real[s].dropna(), [25, 75]) for s in ('dR2s', 'p1_2', 'ring_e5')}
    med = {s: float(np.nanmedian(S1_[s])) for s in iq}
    inside = lambda s: iq[s][0] <= med[s] <= iq[s][1]
    mp = int(((S2_.ring_e5 < 0) & (S2_.axial_e5 > 0)).sum())
    mr = int(((S2_.ring_e5 > 0) & (S2_.axial_e5 < 0)).sum())
    n2 = max(len(S2_), 1)
    n_vol = len(key)
    req = n_vol * (N_CMB + N_MIMIC)
    crit = [(f'All {n_vol} volumes complete', len(L.groupby(['host', 'variant'])) == n_vol and (not fails), f"{len(L.groupby(['host', 'variant']))} of {n_vol}, failures: {fails}"), ('Same lesions as v1 (paired design)', same >= 0.99, f'{same:.1%} of {len(P)}'), ('Lesions placed and measured >= 95%', len(L) >= 0.95 * req and len(MS) >= 0.95 * len(L), f'placed {len(L)} of {req}, measured {len(MS)}'), ('No artefacts (finite, phase within +-pi, nothing changed outside lesion patches)', bool(L.finite_ok.all() and L.phase_ok.all() and L.fidelity_ok.all()), f'{int((L.finite_ok & L.phase_ok & L.fidelity_ok).sum())} of {len(L)} lesions'), ('Lesions that hit the cap <= 10%', L.capped.mean() <= 0.1, f'{L.capped.mean():.1%} (v1 on the same volumes {L1.capped.mean():.1%})'), ('CMBs with achieved dR2* < 10 1/s: none', int((L[L.kind == 'cmb'].predicted_dR2s < 10).sum()) == 0, f"{int((L[L.kind == 'cmb'].predicted_dR2s < 10).sum())} (v1 {int((L1[L1.kind == 'cmb'].predicted_dR2s < 10).sum())})"), (f'Void share <= 15% (real {(real.p0_1 < 0.1).mean():.1%})', (S1_.p0_1 < 0.1).mean() <= 0.15, f'{(S1_.p0_1 < 0.1).mean():.1%}'), (f"Median dR2* inside the real IQR [{iq['dR2s'][0]:.1f}, {iq['dR2s'][1]:.1f}]", inside('dR2s'), f"{med['dR2s']:.1f}"), (f"Median blooming p1_2 inside the real IQR [{iq['p1_2'][0]:.2f}, {iq['p1_2'][1]:.2f}]", inside('p1_2'), f"{med['p1_2']:.2f}"), (f"Median ring phase inside the real IQR [{iq['ring_e5'][0]:.2f}, {iq['ring_e5'][1]:.2f}]", inside('ring_e5'), f"{med['ring_e5']:.3f}"), ('Paramagnetic pattern in >= 50% of CMBs', pa(S1_) >= 50, f'{pa(S1_):.0f}% (real {pa(real):.0f}%)'), ('Mimics: <= 10% paramagnetic and >= 50% reversed', mp / n2 <= 0.1 and mr / n2 >= 0.5, f'paramagnetic {mp}, reversed {mr} of {len(S2_)}')]
    print(f'\n===== STEP 8 RESULT ({MODE}) =====')
    for n, ok, v in crit:
        print(f"{('PASS' if ok else 'FAIL')}  {n}: {v}")
    pd.DataFrame([dict(criterion=n, passed=bool(ok), value=v) for n, ok, v in crit]).to_csv(os.path.join(OUTDIR, f'step8_criteria_{MODE}.csv'), index=False)
    print('\nSTEP 8:', 'PASS' + (", now set MODE = 'full' and run again" if MODE == 'mini' else ', go to the freeze, 7a and 7b on v2') if all((ok for _, ok, _ in crit)) else 'FAIL, see lines above')
    print('QC images:', os.path.join(OUTDIR, 'qc'))
