# ===== Realism tests: equivalence, classifier (analysis plan 20989a1b4afd), magnitude-only baseline, wider susceptibility range, realistic mimics, CMB versus mimic =====
# ONE notebook, ONE cell. A CPU runtime is enough (no GPU needed). About 2 to 3 hours in total.
# Every step prints PASS or FAIL. A failed step does not stop the others.
# If Colab disconnects, run the cell again: finished work is kept in Final data/_paper1_revision/ and is not redone.
#
# What it does, in order:
#   S0  Reads your Drive tables (real CMB measures, synthetic dataset_v2_x5).
#   S1  Equivalence test of the six lesion measures: synthetic against the 13 Definite and all 19 real CMBs.
#   S2  Cuts the classifier crops of the 19 real CMBs and of all 2,450 synthetic lesions (processing of plan 20989a1b4afd).
#   S3  Re-runs the real-versus-synthetic classifier on the original synthetic CMBs (checks that this code gives the paper's numbers).
#   S4  Magnitude-only baseline: the same synthetic magnitude, but the host's own phase (no lesion field),
#       put through the same realism checks and classifier. It shows whether the tests can fail a bad generator.
#   S5  Redraws Figures 1, 2 and 6 (bigger text, numbered phase scale, delta-b label, group-average phase in Figure 6).
#   S6  New generator run on the 49 variant-0 hosts with the same positions and random draws as the original variant 0;
#       only the susceptibility changes: CMBs 0.1 to 0.8 ppm (original 0.1 to 0.5) and mimics at the strength of real
#       calcifications (mean -0.214 ppm, SD 0.112 ppm, Luo et al. 2025).  [about 60 to 75 min]
#   S7  Wider-range CMBs against the real CMBs: the realism checks, equivalence test and classifier.
#   S8  CMBs against mimics with the named classifier (logistic regression): original mimics and realistic mimics.
#   S9  Writes the per-lesion tables for the phase-against-dR2* figure (no subject IDs) and zips everything.
#
# Nothing here touches AIBL, the locked test or the Objective 1 dataset itself: new lesions go to a new folder.
# No subject ID appears in any output table or figure (real participants are r01, r02 ...; hosts h01, h02 ...).
# Files with 'PRIVATE' in their name are never read or zipped. No face is shown (slices from index 55 up only).
#
# OUTPUT: Final data/_paper1_revision.zip (tables and figures; no subject IDs)
import os, sys, json, glob, time, gc, ast, zipfile, traceback, warnings
warnings.filterwarnings('ignore')
T0 = time.time()
TESTMODE = bool(os.environ.get('P1REV_ROOT'))       # only for the offline test of this cell; empty on Colab
if not TESTMODE:
    from google.colab import drive
    drive.mount('/content/drive')
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
from scipy.stats import ks_2samp
from scipy.stats import norm as snorm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, ConnectionPatch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

ROOTF = os.environ.get('P1REV_ROOT', '/content/drive/MyDrive/Final data')
SCAN = os.path.join(ROOTF, '_adni_scan'); DES = os.path.join(SCAN, 'design')
SYN = os.path.join(ROOTF, '_adni_synthetic'); SRC = os.path.join(SYN, 'dataset_v2_x5')
OUT = os.path.join(ROOTF, '_paper1_revision'); os.makedirs(OUT, exist_ok=True)
GEN = os.path.join(OUT, 'gen_wide_cmb_realistic_mimic')
for d_ in ('patches', 'per_host'): os.makedirs(os.path.join(GEN, d_), exist_ok=True)
FIGD = os.path.join(OUT, 'figures'); os.makedirs(FIGD, exist_ok=True)
CACHE = os.path.join(OUT, 'cache'); os.makedirs(CACHE, exist_ok=True)
N_REP_REAL = int(os.environ.get('P1REV_NREP', 50))     # repeats of the real-versus-synthetic classifier (as in the plan)
N_REP_MIM = int(os.environ.get('P1REV_NREPM', 20))     # repeats of the CMB-versus-mimic classifier (as in the paper)
N_BOOT = int(os.environ.get('P1REV_NBOOT', 2000))

RESULTS = []
def check(name, ok, detail=''):
    st = ok if isinstance(ok, str) else ('PASS' if ok else 'FAIL'); RESULTS.append((st, name, detail))
    print(f'{st:4s}  {name}' + (f': {detail}' if detail else ''), flush=True); return st == 'PASS'
def step(title):
    print(f'\n===== {title}  [{(time.time() - T0) / 60:.1f} min] =====', flush=True)
def nopriv(p): return 'PRIVATE' not in os.path.basename(p).upper()

# ---- constants of the dataset_v2 generator (notebook 01, cell 3, RUN_NAME v2_noise), unchanged ----
TE = np.array([6.71, 10.62, 14.53, 18.44, 22.35]); TE_S = TE * 0.001
GAMMA_BAR, B0_T = (42577000.0, 3.0)
PHI_PER_PPM = 2 * np.pi * GAMMA_BAR * B0_T * TE_S * 1e-06
UP = (3, 3, 6); PATCH = (48, 48, 16); HALF = np.array(PATCH) // 2; HPS = (3.0, 3.0, 1.0)
N_CMB, N_MIMIC = (8, 2); RAD_MM = (0.6, 1.5); GROW_MM = 0.2; PHASE_SIGN = +1; EDGE_MM = 0.4; SEED = 0
CHI_PPM = (0.1, 0.5); MIMIC_CHI_PPM = (-0.8, -0.3)           # original ranges (for the record; the new run maps the same draws)
R2_GRID = [0, 10, 20, 40, 70, 110, 170, 250, 350, 500, 700, 1000]
# ---- the only change in the new run ----
WIDE_CHI = (0.1, 0.8)                                       # CMBs: wider range
MIM_MEAN, MIM_SD, MIM_CLIP = -0.214, 0.112, (-0.6, -0.03)   # mimics: real calcifications (Luo et al. 2025), kept diamagnetic
VOX = np.array([0.5208, 0.5208, 1.8]); Z_FACE_SAFE = 55
STATS = ['dR2s', 'p0_1', 'p1_2', 'p2_3', 'ring_e5', 'axial_e5']
STATNAME = {'dR2s': 'Darkening rate dR2*', 'p0_1': 'Core darkness', 'p1_2': 'Blooming', 'p2_3': 'Outer edge', 'ring_e5': 'In-plane phase', 'axial_e5': 'Dipole lobes'}

# ---- figure style: text at least 7 pt at print size, red marks only, letters (if any) under panels ----
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'pdf.fonttype': 42})
C_REAL, C_SYN, C_GREY = '#C0560F', '#1565A6', '#606060'
MARK = '#E8000B'
OUTL = [pe.withStroke(linewidth=1.3, foreground='black')]
FIG_W = 7.0                                                 # IJSISE text width (510 pt) in inches: figures are drawn at print size

# =====================================================================================================
# Generator functions: copied unchanged from the dataset_v2 generator (notebook 01, cell 3)
# =====================================================================================================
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


# =====================================================================================================
# Shared helpers
# =====================================================================================================
def crop3(a, c, half):
    lo = [int(c[i]) - half[i] for i in range(3)]; hi = [int(c[i]) + half[i] for i in range(3)]
    sl = tuple(slice(max(l, 0), min(h, s)) for l, h, s in zip(lo, hi, a.shape[:3]))
    pad = [(max(0, -l), max(0, h - s)) for l, h, s in zip(lo, hi, a.shape[:3])] + [(0, 0)] * (a.ndim - 3)
    return np.pad(a[sl], pad, mode='edge')
def pattern(ring, axial):
    return 'paramagnetic' if (ring < 0 and axial > 0) else ('reversed' if (ring > 0 and axial < 0) else 'mixed')
def pshare(df, kind='paramagnetic'):
    d = df.dropna(subset=['ring_e5', 'axial_e5'])
    return 100.0 * np.mean([pattern(r, a) == kind for r, a in zip(d.ring_e5, d.axial_e5)]) if len(d) else np.nan
def med_iqr(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return f'{np.median(x):.3g} [{np.percentile(x, 25):.3g}, {np.percentile(x, 75):.3g}]' if len(x) else 'n/a'
def recentre(mag, c):
    # re-centring of a real CMB marker, as in the comparison notebook: darkest echo-5/echo-1 ratio within +-3 voxels in-plane and +-1 slice
    ratio = ndimage.gaussian_filter(mag[..., 4] / np.maximum(mag[..., 0], 1.0), (1, 1, 0.5)); a1 = mag[..., 0]; med = np.median(a1[a1 > 0])
    w = (slice(max(c[0] - 3, 0), c[0] + 4), slice(max(c[1] - 3, 0), c[1] + 4), slice(max(c[2] - 1, 0), c[2] + 2))
    sub = np.where(a1[w] > 0.3 * med, ratio[w], np.inf); j = np.unravel_index(np.argmin(sub), sub.shape)
    return np.array([w[0].start + j[0], w[1].start + j[1], w[2].start + j[2]])
_YY, _XX = np.mgrid[:PATCH[0], :PATCH[1]]
_RR0 = np.hypot(*np.mgrid[-24:24, -24:24])

# ---- the hollow-core measure of the validation (step 4 image check, unchanged): echo 5, centre slice, radius from the lesion table ----
def hollow_ratio(mag5, radius_used):
    s = mag5[4][:, :, 8]; s = s / np.median(s[(_RR0 >= 14) & (_RR0 <= 22)])
    r_v = radius_used / 0.5208; ann = (_RR0 >= r_v) & (_RR0 <= r_v + 2.5)
    return float(s[23:26, 23:26].mean()) / float(ndimage.uniform_filter(s, 3)[ann].min())

# ---- classifier crops, exactly as plan 20989a1b4afd describes ----
def crop_features(mag5, ph5):
    # mag5, ph5: (5, 48, 48, 16), lesion near the patch centre (24, 24, 8)
    a1 = mag5[0]; med = np.median(a1)
    ratio = ndimage.gaussian_filter(mag5[4] / np.maximum(a1, 1.0), (1, 1, 0.5))
    w = (slice(HALF[0] - 3, HALF[0] + 4), slice(HALF[1] - 3, HALF[1] + 4), slice(HALF[2] - 1, HALF[2] + 2))
    sub = np.where(a1[w] > 0.3 * med, ratio[w], np.inf)
    if not np.isfinite(sub).any(): sub = ratio[w]
    j = np.unravel_index(np.argmin(sub), sub.shape)
    c = np.array([w[0].start + j[0], w[1].start + j[1], w[2].start + j[2]])
    ann = (np.hypot(_YY - c[0], _XX - c[1]) >= 12) & (np.hypot(_YY - c[0], _XX - c[1]) <= 20)
    mn = np.stack([mag5[e] / max(float(np.median(mag5[e][:, :, c[2]][ann])), 1e-6) for e in range(5)])
    hp = np.stack([np.angle(np.exp(1j * ph5[e]) * np.conj(ndimage.gaussian_filter(np.cos(ph5[e]), (8, 8, 2.5)) + 1j * ndimage.gaussian_filter(np.sin(ph5[e]), (8, 8, 2.5)))) for e in range(5)])
    sl = (slice(None), slice(c[0] - 7, c[0] + 8), slice(c[1] - 7, c[1] + 8), slice(c[2] - 2, c[2] + 3))
    cm, cp = mn[sl], hp[sl]
    if cm.shape != (5, 15, 15, 5):
        pad = [(0, 0)] + [(0, t - s) for s, t in zip(cm.shape[1:], (15, 15, 5))]; cm = np.pad(cm, pad, mode='edge'); cp = np.pad(cp, pad, mode='edge')
    core5 = float(cm[4, 6:9, 6:9, 2].mean()); dark = float((cm[4] < 0.6).sum())
    return cm.astype(np.float32).ravel(), cp.astype(np.float32).ravel(), core5, dark, cp[4].astype(np.float32)

def dipole_score(cp5):
    # training-free dipole score of the echo-5 phase crop: phase weighted by (3cos^2(theta) - 1) / r^3, theta from the slice axis; centre 0.5 mm left out
    x = (np.arange(15) - 7) * VOX[0]; z = (np.arange(5) - 2) * VOX[2]
    X, Y, Z = np.meshgrid(x, x, z, indexing='ij'); r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        wgt = np.where(r > 0.5, (3 * (Z / np.maximum(r, 1e-6)) ** 2 - 1) / np.maximum(r, 1e-6) ** 3, 0.0)
    return float((cp5 * wgt).sum())

def lr_model(n_feat):
    # the named classifier: standardise, PCA to 10 components for image crops (fitted on training folds only), L2 logistic regression, C = 1, balanced weights
    if n_feat > 10:
        return make_pipeline(StandardScaler(), PCA(n_components=10, svd_solver='randomized', random_state=0), LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000))
def safe_auc(y, s):
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok]) if len(np.unique(y[ok])) == 2 else np.nan
def cv_scores(X, y, g, n_rep):
    n_split = min(5, len(np.unique(g)))
    P = np.full((n_rep, len(y)), np.nan); aucs = []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=n_split, shuffle=True, random_state=rep)
        for tr, te in cv.split(X, y, g):
            if len(np.unique(y[tr])) < 2: continue
            P[rep, te] = lr_model(X.shape[1]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(safe_auc(y, P[rep]))
    return np.array(aucs), np.nanmean(P, axis=0)
def cluster_boot(y, s, g, n_boot, seed=0):
    rng = np.random.default_rng(seed); out = []
    groups = {lab: [np.where((g == G) & (y == lab) & np.isfinite(s))[0] for G in np.unique(g[y == lab])] for lab in (0, 1)}
    for _ in range(n_boot):
        idx = np.concatenate([groups[lab][k] for lab in (0, 1) for k in rng.integers(0, len(groups[lab]), len(groups[lab]))])
        if len(np.unique(y[idx])) == 2: out.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)

def realism_test(Freal, greal, Fsyn, gsyn, label, n_rep=N_REP_REAL):
    # real = class 1, synthetic = class 0; groups = participant or host
    rows = []
    for inp in ('magnitude', 'phase', 'magnitude + phase'):
        pick = lambda F: F['mag'] if inp == 'magnitude' else (F['ph'] if inp == 'phase' else np.hstack([F['mag'], F['ph']]))
        X = np.vstack([pick(Freal), pick(Fsyn)]); y = np.r_[np.ones(len(greal)), np.zeros(len(gsyn))].astype(int); g = np.r_[greal, gsyn]
        aucs, s = cv_scores(X, y, g, n_rep); lo, hi = cluster_boot(y, s, g, N_BOOT)
        rows.append(dict(test=label, input=inp, n_real=int(y.sum()), n_synthetic=int((y == 0).sum()), auc_mean=round(float(np.nanmean(aucs)), 3), auc_sd=round(float(np.nanstd(aucs)), 3), ci95_low=round(float(lo), 3), ci95_high=round(float(hi), 3), repeats=n_rep))
        print(f'      {label} | {inp}: AUC {np.nanmean(aucs):.3f} [{lo:.3f}, {hi:.3f}]', flush=True)
    return rows

def equivalence(real_vals, real_groups, syn_vals, syn_groups, margin, n_boot, seed=0):
    # difference of medians (synthetic minus real) with a 90% cluster-bootstrap interval (participants and hosts resampled);
    # equivalent if the whole interval lies inside +-margin (two one-sided tests at 5%)
    rng = np.random.default_rng(seed)
    rv, rg = np.asarray(real_vals, float), np.asarray(real_groups); sv, sg_ = np.asarray(syn_vals, float), np.asarray(syn_groups)
    ok = np.isfinite(rv); rv, rg = rv[ok], rg[ok]; ok = np.isfinite(sv); sv, sg_ = sv[ok], sg_[ok]
    ru, su = np.unique(rg), np.unique(sg_); ri = {u: np.where(rg == u)[0] for u in ru}; si = {u: np.where(sg_ == u)[0] for u in su}
    d0 = np.median(sv) - np.median(rv); ds = []
    for _ in range(n_boot):
        a = np.concatenate([ri[u] for u in rng.choice(ru, len(ru))]); b = np.concatenate([si[u] for u in rng.choice(su, len(su))])
        ds.append(np.median(sv[b]) - np.median(rv[a]))
    lo, hi = np.percentile(ds, [5, 95])
    return dict(diff=d0, ci90_low=lo, ci90_high=hi, margin=margin, equivalent=bool(lo > -margin and hi < margin))

def realism_checks(model, cmb_meas, realD, hollow, pred_dR2s, mim_meas=None):
    # the four realism checks of Table 2, plus the phase-pattern check (an implementation check in Table 2), for one set of synthetic CMBs
    ks = {st_: ks_2samp(realD[st_].dropna(), cmb_meas[st_].dropna()).pvalue for st_ in STATS}
    black = 100 * float((cmb_meas.p0_1 < 0.1).mean()); hol = 100 * float(np.mean(np.asarray(hollow) > 1.25)); weak = 100 * float(np.mean(np.asarray(pred_dR2s) < 10))
    rows = [dict(model=model, check='KS against the 13 Definite CMBs: p > 0.05 for all six measures', result='; '.join(f'{STATNAME[s]} p={ks[s]:.3f}' for s in STATS), passed=all(v > 0.05 for v in ks.values())),
            dict(model=model, check='Fully black cores (centre < 10% of tissue) in <= 15% of CMBs', result=f'{black:.1f}%', passed=bool(black <= 15)),
            dict(model=model, check='Hollow cores (centre > 1.25 x darkest rim) in <= 3% of CMBs', result=f'{hol:.1f}%', passed=bool(hol <= 3)),
            dict(model=model, check='CMBs with dR2* < 10 1/s in <= 5%', result=f'{weak:.1f}%', passed=bool(weak <= 5)),
            dict(model=model, check='(implementation check) >= 50% of CMBs paramagnetic', result=f'{pshare(cmb_meas):.1f}% (real Definite {pshare(realD):.0f}%)', passed=bool(pshare(cmb_meas) >= 50))]
    if mim_meas is not None and len(mim_meas):
        mp, mr = pshare(mim_meas), pshare(mim_meas, 'reversed')
        rows.append(dict(model=model, check='(implementation check) mimics <= 10% paramagnetic and >= 50% reversed', result=f'paramagnetic {mp:.1f}%, reversed {mr:.1f}%', passed=bool(mp <= 10 and mr >= 50)))
    for r in rows: print(f"      {model} | {r['check']}: {r['result']} -> {'pass' if r['passed'] else 'FAIL'}", flush=True)
    return rows, ks

def hp_phase(mag, ph, sig=(5.0, 5.0, 1.2)):
    # magnitude-weighted complex high-pass, as in the current Figure 6
    c = mag * np.exp(1j * ph); lp = ndimage.gaussian_filter(c.real, sig, mode='nearest') + 1j * ndimage.gaussian_filter(c.imag, sig, mode='nearest')
    return np.angle(c * np.conj(lp)).astype(np.float32)
def hp2(ph2, s=8.0):
    # unit-phasor high-pass on one slice, as in the current Figures 1 and 2
    z = np.exp(1j * ph2); ref = ndimage.gaussian_filter(z.real, s) + 1j * ndimage.gaussian_filter(z.imag, s)
    return np.angle(z * np.conj(ref))
def tissue2d(img):
    return float(np.median(img[(_RR0 >= 12) & (_RR0 <= 20)]))
def off(ax):
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
def frame(ax, col, lw=1.3):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(col); s.set_linewidth(lw)
def scalebar(ax, n_px=48, mm=5, fs=7.5):
    ax.plot([2, 2 + mm / VOX[0]], [n_px - 3, n_px - 3], color='white', lw=2.2, solid_capstyle='butt', path_effects=OUTL)
    ax.text(2, n_px - 5, f'{mm} mm', color='white', ha='left', va='bottom', fontsize=fs, path_effects=OUTL)
def subset(F, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v[mask].reset_index(drop=True)) for k, v in F.items()}
def concat_feats(A, B_):
    return {k: (np.concatenate([A[k], B_[k]]) if isinstance(A[k], np.ndarray) else pd.concat([A[k], B_[k]], ignore_index=True)) for k in A}
def load_vol(path, name):
    return np.asarray(nib.load(os.path.join(path, name)).dataobj, dtype=np.float32)

# =====================================================================================================
step('S0  Read the tables')
try:
    M = pd.read_csv(os.path.join(SCAN, 'master_subjects.csv')).set_index('subject')
    RC = pd.read_csv(os.path.join(SCAN, 'adni_cmb_calibration_v2.csv'))
    REAL = RC.rename(columns={'dR2s_recentred': 'dR2s', 'ring_dphi_e5': 'ring_e5', 'axial_dphi_e5': 'axial_e5'}).copy()
    realD = REAL[REAL.status == 'Definite']
    MF = pd.read_csv(os.path.join(SRC, 'manifest.csv')); MS = pd.read_csv(os.path.join(SRC, 'measured_all_variants.csv')); LD = pd.read_csv(os.path.join(SRC, 'lesions_all_variants.csv'))
    pool = open(os.path.join(DES, 'hosts_main.txt')).read().split()
    NM = json.load(open(os.path.join(SYN, 'validation', 'noise_model_hosts.json')))
    RCODE = {s: f'r{i + 1:02d}' for i, s in enumerate(sorted(REAL.subject.unique()))}
    HCODE = {h: f'h{i + 1:02d}' for i, h in enumerate(sorted(set(MF.host)))}
    MARGIN = {st_: 0.5 * float(np.std(realD[st_].dropna(), ddof=1)) for st_ in STATS}     # equivalence margin: half the SD of the 13 Definite CMBs
    check('S0 tables read', len(realD) > 0 and len(MS) > 0, f'real CMBs {len(REAL)} ({len(realD)} Definite) in {REAL.subject.nunique()} participants; synthetic lesions {len(MS)} in {len(MF)} volumes; hosts {len(pool)}')
except Exception as e:
    check('S0 tables read', False, f'{type(e).__name__}: {str(e)[:200]}'); raise

def patch_file(host, variant):
    f = MF[(MF.host == host) & (MF.variant == int(variant))].patch_file.iloc[0]
    for root in (SYN, SRC):
        if os.path.isfile(os.path.join(root, f)): return os.path.join(root, f)
    raise FileNotFoundError(f)

# =====================================================================================================
step('S1  Equivalence test of the six lesion measures (all 1,960 synthetic CMBs; margin = half the SD of the 13 Definite CMBs)')
try:
    syn = MS[MS.kind == 'cmb']; EQ = []
    for ref, R_ in (('13 Definite', realD), ('all 19', REAL)):
        for st_ in STATS:
            r = equivalence(R_[st_], R_.subject, syn[st_], syn.host, MARGIN[st_], N_BOOT)
            EQ.append(dict(synthetic='original, all variants', reference=ref, measure=STATNAME[st_], n_real=int(R_[st_].notna().sum()), n_synthetic=int(syn[st_].notna().sum()),
                           median_difference=round(r['diff'], 4), ci90_low=round(r['ci90_low'], 4), ci90_high=round(r['ci90_high'], 4), margin=round(r['margin'], 4), equivalent=r['equivalent']))
    EQ = pd.DataFrame(EQ); EQ.to_csv(os.path.join(OUT, 'S1_equivalence.csv'), index=False)
    print(EQ.drop(columns=['synthetic']).to_string(index=False))
    check('S1 equivalence test', len(EQ) == 12, f"equivalent within half a real SD: {int(EQ[EQ.reference == '13 Definite'].equivalent.sum())} of 6 (13 Definite), {int(EQ[EQ.reference == 'all 19'].equivalent.sum())} of 6 (all 19)")
except Exception as e:
    check('S1 equivalence test', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S2  Classifier crops of the real and synthetic lesions')
FEAT = {}
def load_real_crops():
    rows, cm, cp, core, dark, cp5 = [], [], [], [], [], []
    for s in sorted(REAL.subject.unique()):
        p = M.loc[s, 'path']; mag = load_vol(p, 'mag.nii.gz'); ph = load_vol(p, 'phase.nii.gz')
        cmv = np.asarray(nib.load(os.path.join(p, 'cmb_mask.nii.gz')).dataobj); lab, n = ndimage.label(cmv > 0)
        for _, r in REAL[REAL.subject == s].iterrows():
            c = np.round(ndimage.center_of_mass(cmv > 0, lab, int(r.comp))).astype(int)      # the read marker
            a, b, k, d, e5 = crop_features(np.moveaxis(crop3(mag, c, (24, 24, 8)), -1, 0), np.moveaxis(crop3(ph, c, (24, 24, 8)), -1, 0))
            cm.append(a); cp.append(b); core.append(k); dark.append(d); cp5.append(e5); rows.append(dict(code=RCODE[s], comp=int(r.comp), status=r.status))
        del mag, ph; gc.collect()
    return dict(meta=pd.DataFrame(rows), mag=np.array(cm), ph=np.array(cp), core=np.array(core), dark=np.array(dark), cp5=np.array(cp5))
def load_syn_crops(files_meta, tag):
    # files_meta: (host, variant, npz path) for each volume; every lesion of every file; cached so a rerun does not redo it
    cf = os.path.join(CACHE, f'crops_{tag}.npz')
    if os.path.isfile(cf):
        z = np.load(cf, allow_pickle=True)
        if len(z['meta']) == 10 * len(files_meta):
            return dict(meta=pd.DataFrame(z['meta'].tolist()), mag=z['mag'], ph=z['ph'], core=z['core'], dark=z['dark'], cp5=z['cp5'])
    rows, cm, cp, core, dark, cp5 = [], [], [], [], [], []
    for k_, (host, variant, f) in enumerate(files_meta, 1):
        z = np.load(f)
        for i in range(len(z['kind'])):
            a, b, k, d, e5 = crop_features(z['mag'][i], z['phase'][i]); cm.append(a); cp.append(b); core.append(k); dark.append(d); cp5.append(e5)
            rows.append(dict(host=host, variant=int(variant), id=i, kind='cmb' if int(z['kind'][i]) == 0 else 'mimic'))
        if k_ % 50 == 0: print(f'      {k_}/{len(files_meta)} volumes', flush=True)
    out = dict(meta=pd.DataFrame(rows), mag=np.array(cm), ph=np.array(cp), core=np.array(core), dark=np.array(dark), cp5=np.array(cp5))
    np.savez_compressed(cf, meta=np.array(rows, dtype=object), mag=out['mag'], ph=out['ph'], core=out['core'], dark=out['dark'], cp5=out['cp5'])
    return out
try:
    FEAT['real'] = load_real_crops()
    FEAT['syn'] = load_syn_crops([(r.host, int(r.variant), patch_file(r.host, r.variant)) for r in MF.itertuples()], 'original_all')
    nr, ns = len(FEAT['real']['meta']), len(FEAT['syn']['meta'])
    check('S2 crops built', nr == len(REAL) and ns == len(LD) and FEAT['real']['mag'].shape[1] == 5625, f'real {nr}, synthetic {ns} ({int((FEAT["syn"]["meta"].kind == "cmb").sum())} CMBs, {int((FEAT["syn"]["meta"].kind == "mimic").sum())} mimics), 5,625 values per image type')
except Exception as e:
    check('S2 crops built', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S3  Real-versus-synthetic classifier on the original synthetic CMBs (reproduction check)')
RES_REAL = []
def save_real():
    try: pd.DataFrame(RES_REAL).to_csv(os.path.join(OUT, 'S3_S4_S7_real_vs_synthetic_classifier.csv'), index=False)
    except Exception: pass
try:
    R_ = FEAT['real']; S_ = FEAT['syn']; scm = (S_['meta'].kind == 'cmb').values; defm = (R_['meta'].status == 'Definite').values
    rows = realism_test(subset(R_, defm), R_['meta'].code.values[defm], subset(S_, scm), S_['meta'].host.values[scm], 'original, all variants, 13 Definite'); RES_REAL += rows; save_real()
    paper = {'magnitude': 0.42, 'phase': 0.51, 'magnitude + phase': 0.49}
    diff = max(abs(r['auc_mean'] - paper[r['input']]) for r in rows)
    check('S3 reproduces the paper (mean AUC within 0.05 of 0.42 / 0.51 / 0.49)', diff <= 0.05, f'largest difference {diff:.3f}')
except Exception as e:
    check('S3 reproduction', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S4  Magnitude-only baseline (synthetic magnitude, host phase) and the original variant 0 through the same checks')
CHECKS = []
try:
    L0 = LD[LD.variant == 0].set_index(['host', 'id'])
    mf_cache = os.path.join(CACHE, 'magonly.npz')
    if os.path.isfile(mf_cache):
        z = np.load(mf_cache, allow_pickle=True); mo_meas = z['meas'].tolist(); mo_rows = z['rows'].tolist(); mo_cm, mo_cp, mo_core, mo_dark, mo_cp5, hol0 = z['cm'], z['cp'], z['core'], z['dark'], z['cp5'], z['hol0']
    else:
        mo_meas, mo_rows, mo_cm, mo_cp, mo_core, mo_dark, mo_cp5, hol0 = [], [], [], [], [], [], [], []
        V0 = MF[MF.variant == 0]
        for k, r in enumerate(V0.itertuples(), 1):
            p = M.loc[r.host, 'path']; mi = nib.load(os.path.join(p, 'mag.nii.gz'))
            mag = np.asarray(mi.dataobj, dtype=np.float32); ph = load_vol(p, 'phase.nii.gz')
            vox = np.array(mi.header.get_zooms()[:3], float); brain = make_brain(mag)
            z = np.load(patch_file(r.host, 0)); mag_s = mag.copy()
            for i in range(len(z['kind'])):
                mag_s[tuple(slice(int(a), int(a) + n) for a, n in zip(z['origin'][i], PATCH))] = np.moveaxis(z['mag'][i], 0, -1)
            ratio_s = ndimage.gaussian_filter(mag_s[..., 4] / np.maximum(mag_s[..., 0], 1.0), (1, 1, 0.5))
            for i in range(len(z['kind'])):
                o = z['origin'][i]; c = o + HALF; sl = tuple(slice(int(a), int(a) + n) for a, n in zip(o, PATCH)); kind = 'cmb' if int(z['kind'][i]) == 0 else 'mimic'
                m = measure(mag_s, ph, ratio_s, brain, c, vox)
                if m: m.update(host=r.host, variant=0, id=i, kind=kind); mo_meas.append(m)
                a, b, kk, d, e5 = crop_features(z['mag'][i], np.moveaxis(ph[sl], -1, 0)); mo_cm.append(a); mo_cp.append(b); mo_core.append(kk); mo_dark.append(d); mo_cp5.append(e5)
                mo_rows.append(dict(host=r.host, variant=0, id=i, kind=kind))
                if kind == 'cmb': hol0.append(hollow_ratio(z['mag'][i], float(L0.loc[(r.host, i), 'radius_used'])))
            del mag, ph, mag_s, ratio_s, brain; gc.collect()
            if k % 10 == 0: print(f'      {k}/{len(V0)} volumes', flush=True)
        mo_cm, mo_cp, mo_core, mo_dark, mo_cp5, hol0 = map(np.array, (mo_cm, mo_cp, mo_core, mo_dark, mo_cp5, hol0))
        np.savez_compressed(mf_cache, meas=np.array(mo_meas, dtype=object), rows=np.array(mo_rows, dtype=object), cm=mo_cm, cp=mo_cp, core=mo_core, dark=mo_dark, cp5=mo_cp5, hol0=hol0)
    MO = pd.DataFrame(mo_meas)
    MOF = dict(meta=pd.DataFrame(list(mo_rows)), mag=np.asarray(mo_cm), ph=np.asarray(mo_cp), core=np.asarray(mo_core), dark=np.asarray(mo_dark), cp5=np.asarray(mo_cp5))
    pred0 = LD[(LD.variant == 0) & (LD.kind == 'cmb')].predicted_dR2s.values
    o0 = MS[(MS.variant == 0)]
    rows_o, ks_o = realism_checks('original variant 0 (recomputed)', o0[o0.kind == 'cmb'], realD, hol0, pred0, o0[o0.kind == 'mimic']); CHECKS += rows_o
    rows_m, ks_m = realism_checks('magnitude-only baseline', MO[MO.kind == 'cmb'], realD, hol0, pred0, MO[MO.kind == 'mimic']); CHECKS += rows_m
    pd.DataFrame(CHECKS).to_csv(os.path.join(OUT, 'S4_S7_realism_checks.csv'), index=False)
    table2 = {'dR2s': 0.98, 'p0_1': 0.97, 'p1_2': 0.04, 'p2_3': 0.99, 'ring_e5': 0.24, 'axial_e5': 0.37}
    rep = max(abs(round(ks_o[s], 2) - table2[s]) for s in STATS)
    check('S4 the checks reproduce Table 2 for the original variant 0 (KS p within 0.01)', rep <= 0.011, f'largest difference {rep:.3f}; black cores {rows_o[1]["result"]}, hollow {rows_o[2]["result"]}, weak {rows_o[3]["result"]}')
    R_ = FEAT['real']; defm = (R_['meta'].status == 'Definite').values; mc = (MOF['meta'].kind == 'cmb').values
    RES_REAL += realism_test(subset(R_, defm), R_['meta'].code.values[defm], subset(MOF, mc), MOF['meta'].host.values[mc], 'magnitude-only baseline, 13 Definite'); save_real()
    RES_REAL += realism_test(R_, R_['meta'].code.values, subset(MOF, mc), MOF['meta'].host.values[mc], 'magnitude-only baseline, all 19'); save_real()
    check('S4 magnitude-only baseline', len(MO) > 0, f'{int((MO.kind == "cmb").sum())} CMBs measured; realism checks passed {sum(bool(r["passed"]) for r in rows_m[:4])} of 4; phase pattern {pshare(MO[MO.kind == "cmb"]):.0f}% paramagnetic')
except Exception as e:
    check('S4 magnitude-only baseline', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S5  Figures 1, 2 and 6 for the paper (drawn at print size: 7.0 in wide, text 7.5 to 8.5 pt)')
def savefig(fig, name):
    p = os.path.join(FIGD, name + '.png'); fig.savefig(p); plt.close(fig); return p
FIGS = []

def fig1():
    # example: a CMB of variant 0, not capped, above the face (slice >= 55), measured dR2* nearest the synthetic median
    cand = LD[(LD.kind == 'cmb') & ~LD.capped.astype(bool) & (LD.variant == 0)].copy()
    cand['z'] = cand.centre_vox.map(lambda s: ast.literal_eval(s)[2])
    if (cand.z >= Z_FACE_SAFE).any(): cand = cand[cand.z >= Z_FACE_SAFE]
    cand = cand.merge(MS[['host', 'variant', 'id', 'dR2s']], on=['host', 'variant', 'id']).dropna(subset=['dR2s'])
    r = cand.iloc[(cand.dR2s - MS[MS.kind == 'cmb'].dR2s.median()).abs().argsort()].iloc[0]
    z = np.load(patch_file(r.host, 0)); i = int(r.id); o = z['origin'][i]; zc = int(o[2] + HALF[2]); sl = tuple(slice(int(a), int(a) + n) for a, n in zip(o, PATCH))
    p = M.loc[r.host, 'path']; hm = load_vol(p, 'mag.nii.gz'); hph = load_vol(p, 'phase.nii.gz')
    host_m, host_p = hm[sl][..., 4][:, :, 8], hph[sl][..., 4][:, :, 8]; sm, sp = z['mag'][i][4][:, :, 8], z['phase'][i][4][:, :, 8]
    sph, dB = z['sph'][i].astype(np.float32)[:, :, 8], z['dB'][i][:, :, 8]; t0 = tissue2d(host_m)
    slice_img = hm[:, :, zc, 4].copy(); del hm, hph; gc.collect()
    fig = plt.figure(figsize=(FIG_W, 3.05))
    H_ = 0.29; W_ = H_ * 3.05 / FIG_W                       # square panels
    ax0 = fig.add_axes([0.0, 0.03, 0.255, 0.74])
    ax0.imshow(np.rot90(slice_img), cmap='gray', vmin=0, vmax=np.percentile(slice_img, 99.5)); off(ax0)
    ny = slice_img.shape[1]; cx, cy = o[0] + HALF[0], ny - 1 - (o[1] + HALF[1])
    ax0.add_patch(Circle((cx, cy), 14, fill=False, ec=MARK, lw=1.5))
    xm, ym = 0.30, 0.47
    axm = fig.add_axes([xm, ym, W_, H_]); axp = fig.add_axes([xm, 0.08, W_, H_])
    axm.imshow(np.rot90(host_m / t0), cmap='gray', vmin=0, vmax=1.5); frame(axm, MARK); scalebar(axm)
    axp.imshow(np.rot90(hp2(host_p)), cmap='coolwarm', vmin=-1, vmax=1); frame(axp, MARK)
    axm.set_ylabel('magnitude', fontsize=8); axp.set_ylabel('phase', fontsize=8)
    for yy_ in (0.0, 1.0):
        fig.add_artist(ConnectionPatch(xyA=(cx, cy), coordsA=ax0.transData, xyB=(0, yy_), coordsB=axm.transAxes, color='0.55', lw=0.9))
    x2, x3 = 0.49, 0.665
    ax2 = fig.add_axes([x2, 0.275, W_, H_]); ax2.imshow(np.rot90(sph), cmap='gray_r', vmin=0, vmax=1); frame(ax2, '0.5', 0.8)
    ax2.text(0.5, -0.07, f'{CHI_PPM[0]} to {CHI_PPM[1]} ppm\nradius {RAD_MM[0]} to {RAD_MM[1]} mm', transform=ax2.transAxes, ha='center', va='top', fontsize=7.5, color='0.3')
    ax3 = fig.add_axes([x3, 0.275, W_, H_]); lim = float(np.round(np.abs(dB).max() * 0.6, 3)) or 0.01
    im3 = ax3.imshow(np.rot90(dB), cmap='RdBu_r', vmin=-lim, vmax=lim); frame(ax3, '0.5', 0.8)
    cax = fig.add_axes([x3 + 0.01, 0.185, W_ - 0.02, 0.028]); cb = fig.colorbar(im3, cax=cax, orientation='horizontal')
    cb.set_ticks([-lim, 0, lim]); cb.set_ticklabels([f'{-lim:g}', '0', f'{lim:g}']); cb.ax.tick_params(labelsize=7.5, length=2)
    cb.set_label('$\\delta b$ (ppm), along\nthis scan’s $B_0$', fontsize=7.5, labelpad=2, linespacing=1.1)
    x4 = 0.874
    ax4m = fig.add_axes([x4, ym, W_, H_]); ax4p = fig.add_axes([x4, 0.08, W_, H_])
    ax4m.imshow(np.rot90(sm / t0), cmap='gray', vmin=0, vmax=1.5); frame(ax4m, C_SYN, 1.5)
    ax4p.imshow(np.rot90(hp2(sp)), cmap='coolwarm', vmin=-1, vmax=1); frame(ax4p, C_SYN, 1.5)
    arrow = dict(arrowstyle='-|>', mutation_scale=11, lw=1.3, color='0.3')
    fig.add_artist(FancyArrowPatch((xm + W_ + 0.012, 0.425), (x2 - 0.012, 0.425), transform=fig.transFigure, **arrow))
    fig.add_artist(FancyArrowPatch((x2 + W_ + 0.012, 0.425), (x3 - 0.012, 0.425), transform=fig.transFigure, **arrow))
    fig.add_artist(FancyArrowPatch((x3 + W_ + 0.012, 0.45), (x4 - 0.014, ym + H_ * 0.5), transform=fig.transFigure, **arrow))
    fig.add_artist(FancyArrowPatch((x3 + W_ + 0.012, 0.40), (x4 - 0.014, 0.08 + H_ * 0.5), transform=fig.transFigure, **arrow))
    heads = [(0.1275, 'Real host scan\n(no CMB)'), (x2 + W_ / 2, 'Susceptibility\nsphere'), (x3 + W_ / 2, 'Field change $\\delta b$\n(dipole kernel)'), (x4 + W_ / 2, 'Synthetic CMB\n(5 echoes, noise)')]
    for k, (x, t) in enumerate(heads, 1):
        fig.text(x, 0.985, str(k), ha='center', va='top', fontsize=8, color='white', fontweight='bold', bbox=dict(boxstyle='circle,pad=0.22', fc='0.3', ec='none'))
        fig.text(x, 0.90, t, ha='center', va='top', fontsize=8.5, color=C_SYN if k == 4 else 'black', linespacing=1.1)
    return savefig(fig, 'Fig1_generator')

def real_lesion_view(row):
    p = M.loc[row.subject, 'path']; mag = load_vol(p, 'mag.nii.gz'); ph = load_vol(p, 'phase.nii.gz')
    cmv = np.asarray(nib.load(os.path.join(p, 'cmb_mask.nii.gz')).dataobj); lab, n = ndimage.label(cmv > 0)
    c2 = recentre(mag, np.round(ndimage.center_of_mass(cmv > 0, lab, int(row.comp))).astype(int))
    out = dict(mag=crop3(mag, c2, (24, 24, 8))[..., 4], ph=crop3(ph, c2, (24, 24, 8))[..., 4], slice=mag[:, :, c2[2], 4].copy(), c=c2)
    del mag, ph; gc.collect(); return out

def fig2():
    # the 7 strongest Definite CMBs, each beside the not-yet-used synthetic CMB with the nearest measured dR2*
    top = realD.dropna(subset=['dR2s']).sort_values('dR2s', ascending=False).head(7)
    SYNC = MS[MS.kind == 'cmb'].dropna(subset=['dR2s']); used, pairs = set(), []
    for _, r in top.iterrows():
        for j in np.argsort((SYNC.dR2s - r.dR2s).abs().values, kind='stable'):
            s = SYNC.iloc[j]
            if (s.host, s.variant, s.id) not in used: used.add((s.host, s.variant, s.id)); pairs.append((r, s)); break
    views = [real_lesion_view(r) for r, _ in pairs]
    fig = plt.figure(figsize=(FIG_W, 3.15))
    x0, gap, w = 0.345, 0.005, 0.0800; hh = w * FIG_W / 3.15
    ys = [0.79 - hh, 0.79 - 2 * hh - 0.012, 0.79 - 3 * hh - 0.045, 0.79 - 4 * hh - 0.057]
    for c_, ((r, s), v) in enumerate(zip(pairs, views)):
        z = np.load(patch_file(s.host, s.variant)); sm, sp = z['mag'][int(s.id)][4][:, :, 8], z['phase'][int(s.id)][4][:, :, 8]
        x = x0 + c_ * (w + gap)
        for k, (img, kind, col) in enumerate(((v['mag'][:, :, 8], 'm', C_REAL), (sm, 'm', C_SYN), (v['ph'][:, :, 8], 'p', C_REAL), (sp, 'p', C_SYN))):
            a = fig.add_axes([x, ys[k], w, hh])
            if kind == 'm': a.imshow(np.rot90(img / tissue2d(img)), cmap='gray', vmin=0, vmax=1.5)
            else: imp = a.imshow(np.rot90(hp2(img)), cmap='coolwarm', vmin=-1, vmax=1)
            frame(a, col, 1.1)
            if k == 0: a.set_title(f'{r.dR2s:.0f} s$^{{-1}}$', fontsize=7.5, pad=2)
            if k == 0 and c_ == 0: scalebar(a, fs=7)
    for k, (t, col) in enumerate((('real\nmagnitude', C_REAL), ('synthetic\nmagnitude', C_SYN), ('real\nphase', C_REAL), ('synthetic\nphase', C_SYN))):
        fig.text(x0 - 0.008, ys[k] + hh / 2, t, ha='right', va='center', fontsize=8, color=col, linespacing=1.05)
    xr = x0 + 7 * (w + gap) + 0.006
    cax = fig.add_axes([xr, ys[3] + 0.01, 0.011, ys[2] + hh - ys[3] - 0.02]); cb = fig.colorbar(imp, cax=cax); cb.set_ticks([-1, 0, 1])
    cb.ax.tick_params(labelsize=7.5, length=2); cb.set_label('high-pass phase (rad)', fontsize=7.5, labelpad=2)
    # whole slice of the real subject: the strongest of the shown lesions that lies above the face
    k_show = next((k for k, v in enumerate(views) if v['c'][2] >= Z_FACE_SAFE), 0); v = views[k_show]
    a = fig.add_axes([0.0, 0.04, 0.235, 0.86]); ny = v['slice'].shape[1]
    a.imshow(np.rot90(v['slice']), cmap='gray', vmin=0, vmax=np.percentile(v['slice'], 99.5)); off(a)
    a.add_patch(Circle((v['c'][0], ny - 1 - v['c'][1]), 14, fill=False, ec=MARK, lw=1.4))
    ia = a.inset_axes([0.56, 0.0, 0.44, 0.44]); ia.imshow(np.rot90(v['mag'][:, :, 8] / tissue2d(v['mag'][:, :, 8])), cmap='gray', vmin=0, vmax=1.5); frame(ia, MARK, 1.4)
    a.set_title(f'real CMB of the {pairs[k_show][0].dR2s:.0f} s$^{{-1}}$ column', fontsize=7.5, pad=2)
    return savefig(fig, 'Fig2_real_vs_synthetic')

def fig6():
    # the Figure 1 style example (clear paramagnetic CMB of median strength on an untilted host) and the mimic of that volume with the nearest core darkness,
    # plus the mean phase over every variant-0 CMB and mimic on hosts whose B0 lies within 2 degrees of the slice axis
    CLEAN = set(MF[(MF.host_role == 'clean_read_negative') & (MF.tilt_deg.abs() < 1e-6)].host) or set(MF.host)
    SYNC = MS[(MS.kind == 'cmb') & (MS.variant == 0) & MS.host.isin(CLEAN) & (MS.ring_e5 < 0) & (MS.axial_e5 > 0) & (MS.shift_mm < 0.3)].dropna(subset=['dR2s'])
    r = SYNC.sort_values('dR2s').iloc[len(SYNC) // 2]; host, cid = r.host, int(r.id)
    msv = MS[(MS.host == host) & (MS.variant == 0)]; mim = msv[msv.kind == 'mimic'].copy(); mim['d'] = (mim.p0_1 - float(r.p0_1)).abs(); mid = int(mim.sort_values('d').iloc[0].id)
    z = np.load(patch_file(host, 0))
    acc = {0: [], 1: []}
    for h in sorted(set(MF[(MF.variant == 0) & (MF.tilt_deg.abs() < 2)].host)):
        zz = np.load(patch_file(h, 0))
        for i in range(len(zz['kind'])): acc[int(zz['kind'][i])].append(hp_phase(zz['mag'][i][4], zz['phase'][i][4]))
    avg = {k: np.mean(v, axis=0) for k, v in acc.items()}; nn = {k: len(v) for k, v in acc.items()}
    lim = float(np.ceil(np.percentile(np.abs(np.concatenate([avg[0][:, 24, :].ravel(), avg[1][:, 24, :].ravel()])), 99.5) * 20) / 20) or 0.2
    asp = VOX[2] / VOX[0]
    fig, axs = plt.subplots(2, 5, figsize=(FIG_W, 3.55), gridspec_kw=dict(wspace=0.05, hspace=0.06, width_ratios=[1, 1, 0.86, 1, 0.86]))
    for row, (k, lab_, col) in enumerate(((cid, 'Synthetic CMB\n(paramagnetic)', C_SYN), (mid, 'Calcification-like\nmimic (diamagnetic)', C_GREY))):
        m5, p5 = z['mag'][k][4], z['phase'][k][4]; hp = hp_phase(m5, p5); img = m5[:, :, 8]
        axs[row, 0].imshow(np.rot90(img / tissue2d(img)), cmap='gray', vmin=0, vmax=1.5, interpolation='lanczos')
        imp = axs[row, 1].imshow(np.rot90(hp[:, :, 8]), cmap='RdBu_r', vmin=-1, vmax=1, interpolation='lanczos')
        axs[row, 2].imshow(hp[:, 24, :].T, cmap='RdBu_r', vmin=-1, vmax=1, origin='lower', aspect=asp, interpolation='lanczos')
        kind = 0 if row == 0 else 1
        axs[row, 3].imshow(np.rot90(avg[kind][:, :, 8]), cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='lanczos')
        ima = axs[row, 4].imshow(avg[kind][:, 24, :].T, cmap='RdBu_r', vmin=-lim, vmax=lim, origin='lower', aspect=asp, interpolation='lanczos')
        for a in axs[row]: off(a)
        axs[row, 0].set_ylabel(lab_, fontsize=8, color=col, fontweight='bold'); axs[row, 0].yaxis.set_visible(True); axs[row, 0].set_yticks([])
        axs[row, 3].text(2, 3, f'mean of {nn[kind]}', fontsize=7.5, va='top', color='black')
        for a in (axs[row, 2], axs[row, 4]):
            a.annotate('', xy=(4, 13.5), xytext=(4, 2.5), arrowprops=dict(arrowstyle='->', color='k', lw=1)); a.text(6.5, 8, '$B_0$', fontsize=8, va='center')
        scalebar(axs[row, 0], fs=7.5)
    for a, t in zip(axs[0], ('Magnitude,\nTE 22.35 ms', 'Phase, axial', 'Phase, coronal', 'Mean phase,\naxial', 'Mean phase,\ncoronal')): a.set_title(t, fontsize=8, pad=3)
    fig.canvas.draw()
    def cbar(im, a_left, a_right, ticks, label):
        p0, p1 = a_left.get_position(), a_right.get_position(); x0_, x1_ = p0.x0 + 0.02, p1.x1 - 0.02
        cax = fig.add_axes([x0_, p0.y0 - 0.075, x1_ - x0_, 0.022]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_ticks(ticks); cb.set_ticklabels([f'{t:g}' for t in ticks]); cb.ax.tick_params(labelsize=7.5, length=2); cb.set_label(label, fontsize=7.5, labelpad=1)
    cbar(imp, axs[1, 1], axs[1, 2], [-1, 0, 1], 'high-pass phase (rad)')
    cbar(ima, axs[1, 3], axs[1, 4], [-lim, 0, lim], 'mean high-pass phase (rad)')
    return savefig(fig, 'Fig6_cmb_vs_mimic')

for nm_, fn in (('Figure 1 (generator)', fig1), ('Figure 2 (real and synthetic CMBs)', fig2), ('Figure 6 (CMB and mimic, with group-average phase)', fig6)):
    try:
        FIGS.append(fn()); check(f'S5 {nm_}', True, os.path.basename(FIGS[-1]))
    except Exception as e:
        plt.close('all'); check(f'S5 {nm_}', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S6  New generator run: variant-0 hosts, wider CMB range and realistic mimics (same positions and draws as the original variant 0)')
NL = NMS = None
try:
    held = []                                                    # HELD_OUT_FOLD was None in the original run
    pool_dr = realD[~realD.subject.isin(held)].dR2s.values      # the 13 Definite targets, in file order, as in the original run
    hosts = pool
    NOISE = {}
    for h in hosts:
        rho = NM[h]['rho_air']
        sgp = (sigma_for_rho(min(max(rho['x'], 0), 0.9)), sigma_for_rho(min(max(rho['y'], 0), 0.9)), sigma_for_rho(min(max(rho['z'], 0), 0.9)))
        NOISE[h] = dict(sg_px=sgp, norm=float(np.sqrt(np.prod([gauss_lag1(s)[1] for s in sgp]))), fallback=np.array(NM[h]['sigma_res_ph']))
    json.dump(dict(VARIANT=0, SEED=SEED, CMB_CHI=WIDE_CHI, MIMIC_CHI=f'normal, mean {MIM_MEAN}, SD {MIM_SD}, clipped to {MIM_CLIP}', RAD_MM=RAD_MM, pool_n=int(len(pool_dr)),
                   note='same random stream as dataset_v2 variant 0; each susceptibility comes from the same uniform draw, mapped to the new range'), open(os.path.join(GEN, 'params.json'), 'w'), indent=1)
    def run_host_new(host, variant=0):
        tag = f'{host}_v{variant}'; pf = os.path.join(GEN, 'patches', f'{tag}.npz'); lf = os.path.join(GEN, 'per_host', f'lesions_{tag}.csv'); mf = os.path.join(GEN, 'per_host', f'measured_{tag}.csv')
        if all(os.path.isfile(x) for x in (pf, lf, mf)): return 'skipped'
        path = M.loc[host, 'path']; nm = NOISE[host]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, variant, int(host[:3]), int(host.split('_')[-1])]))
        mi = nib.load(os.path.join(path, 'mag.nii.gz')); mag = np.asarray(mi.dataobj, dtype=np.float32); phase = load_vol(path, 'phase.nii.gz')
        ig = np.asarray(nib.load(os.path.join(path, 'ignore_mask.nii.gz')).dataobj) > 0
        vox = np.array(mi.header.get_zooms()[:3], float); dv = vox / np.array(UP); co = fine_coords(vox); b0 = b0_of(path); brain = make_brain(mag)
        ratio = ndimage.gaussian_filter(mag[..., 4] / np.maximum(mag[..., 0], 1.0), (1, 1, 0.5)); m1s = ndimage.gaussian_filter(mag[..., 0], (1, 1, 0.5))
        centers = place(N_CMB + N_MIMIC, brain, ratio, m1s, ig, vox, mag.shape[:3], rng)
        mag_s, ph_s = mag.copy(), phase.copy(); A_ = {k: [] for k in ('mag', 'phase', 'phi5', 'dB', 'sph', 'origin', 'kind')}; les_h = []
        for li, c in enumerate(centers):
            kind = 'cmb' if li < N_CMB else 'mimic'
            u = rng.uniform(0.0, 1.0)     # the same draw that rng.uniform(lo, hi) made in the original run (lo + (hi - lo) * u)
            chi = WIDE_CHI[0] + (WIDE_CHI[1] - WIDE_CHI[0]) * u if kind == 'cmb' else float(np.clip(MIM_MEAN + MIM_SD * snorm.ppf(min(max(u, 1e-6), 1 - 1e-6)), *MIM_CLIP))
            rad = rng.uniform(*RAD_MM); jit = rng.uniform(-0.5, 0.5, 3); tgt = float(rng.choice(pool_dr) * rng.lognormal(0.0, 0.15))
            sl = tuple((slice(int(a), int(a) + p) for a, p in zip(c - HALF, PATCH)))
            Sh = np.stack([mag[sl + (e,)] * np.exp(1j * phase[sl + (e,)]) for e in range(5)])
            sg = patch_sigma(Sh)
            if sg is None: sg = nm['fallback']
            A = np.array([np.median(mag[sl + (e,)]) for e in range(5)]); r_use = rad
            while True:
                sph = sphere_mask(co, (HALF + jit) * vox, r_use)
                w = ndimage.gaussian_filter(sph.astype(np.float32), sigma=tuple((EDGE_MM / d for d in dv))); w = (w / w.max()).astype(np.float32)
                delta = dipole_field_ppm(sph.astype(np.float32) * np.float32(chi), dv, b0)
                u0 = np.stack([np.exp(1j * PHASE_SIGN * PHI_PER_PPM[e] * delta).astype(np.complex64) for e in range(5)])
                R2L, tot, F, capped = solve_intrinsic(u0, w, tgt, A, sg)
                if not capped or r_use >= RAD_MM[1] - 1e-06: break
                r_use = min(RAD_MM[1], r_use + GROW_MM)
            for e in range(5):
                amp = sg[e] * np.sqrt(np.clip(1 - np.abs(F[e]) ** 2, 0, None)); Sn = Sh[e] * F[e] + amp * coloured_noise(rng, F[e].shape, nm['sg_px'], nm['norm'])
                mag_s[sl + (e,)] = np.abs(Sn); ph_s[sl + (e,)] = np.angle(Sn)
            A_['mag'].append(np.moveaxis(mag_s[sl], -1, 0).copy()); A_['phase'].append(np.moveaxis(ph_s[sl], -1, 0).copy())
            A_['phi5'].append(block_mean(PHASE_SIGN * PHI_PER_PPM[4] * delta).astype(np.float32)); A_['dB'].append(block_mean(delta).astype(np.float32))
            A_['sph'].append(block_mean(sph.astype(np.float32)).astype(np.float16)); A_['origin'].append(np.array([int(a) for a in c - HALF])); A_['kind'].append(0 if kind == 'cmb' else 1)
            les_h.append(dict(host=host, variant=variant, id=li, kind=kind, centre_vox=(c + jit).round(1).tolist(), chi_ppm=round(chi, 3), radius_drawn=round(rad, 2), radius_used=round(r_use, 2), target_dR2s=round(tgt, 1), predicted_dR2s=round(float(tot), 1), capped=bool(capped)))
        ratio_s = ndimage.gaussian_filter(mag_s[..., 4] / np.maximum(mag_s[..., 0], 1.0), (1, 1, 0.5)); meas = []
        for d, c in zip(les_h, centers):
            m = measure(mag_s, ph_s, ratio_s, brain, c, vox)
            if m: m.update(host=host, variant=variant, id=d['id'], kind=d['kind']); meas.append(m)
        np.savez_compressed(pf, mag=np.stack(A_['mag']), phase=np.stack(A_['phase']), phi5=np.stack(A_['phi5']), dB=np.stack(A_['dB']), sph=np.stack(A_['sph']), origin=np.stack(A_['origin']), kind=np.array(A_['kind'], np.int8))
        pd.DataFrame(les_h).to_csv(lf, index=False); pd.DataFrame(meas, columns=['shift_mm'] + STATS + ['host', 'variant', 'id', 'kind']).to_csv(mf, index=False)
        del mag, phase, mag_s, ph_s, ratio, ratio_s, m1s; gc.collect(); return 'done'
    t0 = time.time(); fails = []
    for k, h in enumerate(hosts, 1):
        t1 = time.time()
        try:
            st_ = run_host_new(h, 0)
        except Exception as e:
            fails.append((h, str(e)[:120])); print(f'      [{k:2d}/{len(hosts)}] FAILED {HCODE.get(h, h)}: {str(e)[:120]}', flush=True); continue
        print(f'      [{k:2d}/{len(hosts)}] {st_:7s} {HCODE.get(h, h)} | {time.time() - t1:.0f} s | about {(time.time() - t0) / k * (len(hosts) - k) / 60:.0f} min left', flush=True)
    NL = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(GEN, 'per_host', 'lesions_*_v0.csv')))], ignore_index=True)
    NMS = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(GEN, 'per_host', 'measured_*_v0.csv')))], ignore_index=True)
    PJ = NL.merge(LD[LD.variant == 0][['host', 'id', 'centre_vox', 'radius_drawn', 'target_dR2s']], on=['host', 'id'], suffixes=('', '_orig'))
    same = float(((PJ.centre_vox == PJ.centre_vox_orig) & (PJ.radius_drawn == PJ.radius_drawn_orig) & (PJ.target_dR2s == PJ.target_dR2s_orig)).mean()) if len(PJ) else 0.0
    check('S6 generator run complete', not fails and len(NL) == int((LD.variant == 0).sum()), f'{len(NL)} lesions in {NL.host.nunique()} volumes, failures {len(fails)}; CMB chi {NL[NL.kind == "cmb"].chi_ppm.min():.2f} to {NL[NL.kind == "cmb"].chi_ppm.max():.2f} ppm, mimic chi median {NL[NL.kind == "mimic"].chi_ppm.median():.3f} ppm')
    check('S6 same positions, radii and dR2* targets as the original variant 0', same >= 0.99, f'{same:.1%} of {len(PJ)} lesions')
except Exception as e:
    check('S6 generator run', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S7  Wider-range CMBs (0.1 to 0.8 ppm) against the real CMBs')
try:
    NLi = NL.set_index(['host', 'id'])
    wc = NMS[NMS.kind == 'cmb'].merge(NL[['host', 'id', 'chi_ppm']], on=['host', 'id']); o0c = MS[(MS.kind == 'cmb') & (MS.variant == 0)]
    files = [(h, 0, os.path.join(GEN, 'patches', f'{h}_v0.npz')) for h in sorted(NL.host.unique())]
    FEAT['new'] = load_syn_crops(files, 'new_run_v0')
    holw = [hollow_ratio(np.load(f)['mag'][i], float(NLi.loc[(h, i), 'radius_used'])) for h, _, f in files for i in range(N_CMB)]
    rows_w, ks_w = realism_checks('wider CMB range, realistic mimics', wc, realD, holw, NL[NL.kind == 'cmb'].predicted_dR2s.values, NMS[NMS.kind == 'mimic']); CHECKS += rows_w
    pd.DataFrame(CHECKS).to_csv(os.path.join(OUT, 'S4_S7_realism_checks.csv'), index=False)
    rows = []
    for st_ in STATS:
        rows.append(dict(measure=STATNAME[st_], real_definite=med_iqr(realD[st_]), real_all19=med_iqr(REAL[st_]), original_v0=med_iqr(o0c[st_]), wide_range=med_iqr(wc[st_]),
                         ks_p_original_v0_vs_13=round(ks_2samp(realD[st_].dropna(), o0c[st_].dropna()).pvalue, 4), ks_p_wide_vs_13=round(ks_w[st_], 4),
                         ks_p_original_v0_vs_19=round(ks_2samp(REAL[st_].dropna(), o0c[st_].dropna()).pvalue, 4), ks_p_wide_vs_19=round(ks_2samp(REAL[st_].dropna(), wc[st_].dropna()).pvalue, 4)))
    W7 = pd.DataFrame(rows); W7.to_csv(os.path.join(OUT, 'S7_wide_range_measures.csv'), index=False); print(W7.to_string(index=False))
    EQ7 = []
    for nm_, S__ in (('original, variant 0', o0c), ('wider range, variant 0', wc)):
        for ref, R__ in (('13 Definite', realD), ('all 19', REAL)):
            for st_ in STATS:
                r = equivalence(R__[st_], R__.subject, S__[st_], S__.host, MARGIN[st_], N_BOOT)
                EQ7.append(dict(synthetic=nm_, reference=ref, measure=STATNAME[st_], n_real=int(R__[st_].notna().sum()), n_synthetic=int(S__[st_].notna().sum()), median_difference=round(r['diff'], 4), ci90_low=round(r['ci90_low'], 4), ci90_high=round(r['ci90_high'], 4), margin=round(r['margin'], 4), equivalent=r['equivalent']))
    pd.DataFrame(EQ7).to_csv(os.path.join(OUT, 'S7_equivalence_variant0.csv'), index=False)
    R_ = FEAT['real']; N_ = FEAT['new']; S_ = FEAT['syn']; defm = (R_['meta'].status == 'Definite').values; ncm = (N_['meta'].kind == 'cmb').values
    v0c = ((S_['meta'].kind == 'cmb') & (S_['meta'].variant == 0)).values
    RES_REAL += realism_test(subset(R_, defm), R_['meta'].code.values[defm], subset(N_, ncm), N_['meta'].host.values[ncm], 'wider range (0.1 to 0.8 ppm), variant 0, 13 Definite'); save_real()
    RES_REAL += realism_test(R_, R_['meta'].code.values, subset(N_, ncm), N_['meta'].host.values[ncm], 'wider range (0.1 to 0.8 ppm), variant 0, all 19'); save_real()
    RES_REAL += realism_test(subset(R_, defm), R_['meta'].code.values[defm], subset(S_, v0c), S_['meta'].host.values[v0c], 'original, variant 0, 13 Definite'); save_real()
    RES_REAL += realism_test(R_, R_['meta'].code.values, subset(S_, v0c), S_['meta'].host.values[v0c], 'original, variant 0, all 19'); save_real()
    check('S7 wider-range CMBs', len(wc) > 0, f'{len(wc)} CMBs; in-plane phase KS p {ks_w["ring_e5"]:.3f} (original v0 {W7.iloc[4].ks_p_original_v0_vs_13:.3f}), dipole lobes {ks_w["axial_e5"]:.3f} (original {W7.iloc[5].ks_p_original_v0_vs_13:.3f}); paramagnetic {pshare(wc):.0f}% (original {pshare(o0c):.0f}%)')
except Exception as e:
    check('S7 wider-range CMBs', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S8  CMBs against mimics with the named classifier (standardise, PCA to 10 for crops, L2 logistic regression, C = 1, balanced weights)')
RES_MIM = []
def mimic_test(F, label, n_rep=N_REP_MIM):
    y = (F['meta'].kind == 'cmb').values.astype(int); g = F['meta'].host.values
    inputs = {'magnitude: core and dark voxels': np.c_[F['core'], F['dark']], 'magnitude crop, 5 echoes': F['mag'], 'phase crop, 5 echoes': F['ph'], 'magnitude + phase crops': np.hstack([F['mag'], F['ph']])}
    for nm_, X in inputs.items():
        aucs, _ = cv_scores(X, y, g, n_rep)
        RES_MIM.append(dict(test=label, input=nm_, n_cmb=int(y.sum()), n_mimic=int((y == 0).sum()), auc_mean=round(float(np.nanmean(aucs)), 3), auc_sd=round(float(np.nanstd(aucs)), 4), repeats=n_rep, sign_correct=np.nan))
        print(f'      {label} | {nm_}: AUC {np.nanmean(aucs):.3f} (SD {np.nanstd(aucs):.4f})', flush=True)
    ds = np.array([dipole_score(c) for c in F['cp5']]); a = roc_auc_score(y, ds); pol = 1 if a >= 0.5 else -1
    sign_ok = float(np.mean((pol * ds > 0) == (y == 1)))
    RES_MIM.append(dict(test=label, input='dipole score (no training)', n_cmb=int(y.sum()), n_mimic=int((y == 0).sum()), auc_mean=round(float(max(a, 1 - a)), 3), auc_sd=np.nan, repeats=0, sign_correct=round(sign_ok, 3)))
    print(f'      {label} | dipole score: AUC {max(a, 1 - a):.3f}, sign correct {sign_ok:.1%}', flush=True)
try:
    S_ = FEAT['syn']
    mimic_test(S_, 'original mimics, all variants (1,960 vs 490)')
    mimic_test(subset(S_, (S_['meta'].variant == 0).values), 'original mimics, variant 0 (392 vs 98)')
    if 'new' in FEAT:
        N_ = FEAT['new']
        mimic_test(concat_feats(subset(S_, ((S_['meta'].kind == 'cmb') & (S_['meta'].variant == 0)).values), subset(N_, (N_['meta'].kind == 'mimic').values)), 'realistic mimics, variant 0 (392 original CMBs vs 98 realistic mimics)')
        mimic_test(N_, 'wider-range CMBs vs realistic mimics, variant 0 (392 vs 98)')
    M8 = pd.DataFrame(RES_MIM); M8.to_csv(os.path.join(OUT, 'S8_cmb_vs_mimic.csv'), index=False)
    old = M8[M8.test.str.startswith('original mimics, all') & (M8.input == 'phase crop, 5 echoes')].auc_mean.iloc[0]
    new_ = M8[M8.test.str.startswith('realistic') & (M8.input == 'phase crop, 5 echoes')].auc_mean
    check('S8 CMB-versus-mimic tests', True, f'original mimics, phase crop AUC {old:.3f} (paper 0.98)' + (f'; realistic mimics, phase crop AUC {new_.iloc[0]:.3f}' if len(new_) else ''))
except Exception as e:
    check('S8 CMB-versus-mimic tests', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

# =====================================================================================================
step('S9  Per-lesion tables (no subject IDs) and the zip')
try:
    REAL.assign(participant=REAL.subject.map(RCODE))[['participant', 'status'] + STATS].to_csv(os.path.join(OUT, 'S9_real_measures_coded.csv'), index=False)
    MS.merge(LD[['host', 'variant', 'id', 'chi_ppm', 'radius_used']], on=['host', 'variant', 'id'], how='left').assign(host=lambda d: d.host.map(HCODE))[['host', 'variant', 'id', 'kind', 'chi_ppm', 'radius_used'] + STATS].to_csv(os.path.join(OUT, 'S9_original_measures_coded.csv'), index=False)
    if NMS is not None:
        NMS.merge(NL[['host', 'id', 'chi_ppm', 'radius_used']], on=['host', 'id']).assign(host=lambda d: d.host.map(HCODE))[['host', 'id', 'kind', 'chi_ppm', 'radius_used'] + STATS].to_csv(os.path.join(OUT, 'S9_new_run_measures_coded.csv'), index=False)
    if 'MO' in globals():
        MO.assign(host=MO.host.map(HCODE))[['host', 'id', 'kind'] + STATS].to_csv(os.path.join(OUT, 'S9_magnitude_only_measures_coded.csv'), index=False)
    pd.DataFrame(RESULTS, columns=['status', 'step', 'detail']).to_csv(os.path.join(OUT, 'summary_pass_fail.csv'), index=False)
    zp = os.path.join(ROOTF, '_paper1_revision.zip')
    keep = sorted(glob.glob(os.path.join(OUT, '*.csv')) + glob.glob(os.path.join(FIGD, '*.png')) + [os.path.join(GEN, 'params.json')])
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in keep:
            if os.path.isfile(f) and nopriv(f): zf.write(f, os.path.relpath(f, ROOTF))
    with zipfile.ZipFile(zp) as zf: names = zf.namelist()
    leak = [n for n in names if any(h in open(os.path.join(ROOTF, n), 'rb').read().decode('latin-1') for h in list(HCODE)[:60] + list(RCODE)) and n.endswith('.csv')]
    check('S9 zip written, no subject or host IDs inside', len(names) > 5 and all(nopriv(n) for n in names) and not leak, f'{zp} ({len(names)} files)' + (f'; IDs found in {leak}' if leak else ''))
except Exception as e:
    check('S9 zip', False, f'{type(e).__name__}: {str(e)[:200]}'); traceback.print_exc()

print(f'\n===== SUMMARY ({(time.time() - T0) / 60:.0f} min) =====')
for st, nm_, d in RESULTS:
    print(f'{st:4s}  {nm_}')
print('\nOUTPUT: Final data/_paper1_revision.zip')
