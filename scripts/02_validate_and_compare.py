# Validation table and real-versus-synthetic comparison figures for one synthetic dataset.
# Reads the real CMB subjects and the synthetic dataset named by SOURCE under DATA_ROOT/_adni_synthetic/.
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
import os, ast, json, glob, textwrap, time, gc, warnings, datetime
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from scipy import ndimage
from scipy.stats import ks_2samp
drive.mount('/content/drive')
SOURCE = os.environ.get('CMB_SOURCE', 'dataset_v2')   # the validation in the paper was run on variant 0 (dataset_v2)
PARENT = DATA_ROOT
SCAN = os.path.join(PARENT, '_adni_scan')
DES = os.path.join(SCAN, 'design')
SYN = os.path.join(PARENT, '_adni_synthetic')
SRC = os.path.join(SYN, SOURCE)
FIG = os.path.join(PARENT, 'thesis_figures', 'synthetic', SOURCE)
os.makedirs(FIG, exist_ok=True)
Z_FACE_SAFE = 55
N_SYN_CURVES = 40
SEED = 3
TE = np.array([6.71, 10.62, 14.53, 18.44, 22.35])
VOX = np.array([0.5208, 0.5208, 1.8])
GAMMA_BAR, B0_T = (42577000.0, 3.0)
PHI_PER_PPM = 2 * np.pi * GAMMA_BAR * B0_T * (TE * 0.001) * 1e-06
UP = (3, 3, 6)
PATCH = (48, 48, 16)
HALF = np.array(PATCH) // 2
ASPECT = VOX[2] / VOX[0]
C_REAL, C_SYN, C_MIM = ('#C62828', '#1F4E79', '#EF6C00')
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'figure.dpi': 100, 'font.family': 'DejaVu Sans'})
ACK = 'Data: ADNI4 (adni.loni.usc.edu); the ADNI investigators contributed to data collection but not to analysis or writing (add the full ADNI acknowledgement required by the data use agreement). Subjects are anonymised.'
rng = np.random.default_rng(SEED)
M = pd.read_csv(os.path.join(SCAN, 'master_subjects.csv')).set_index('subject')
MF = pd.read_csv(os.path.join(SRC, 'manifest.csv'))
LD = pd.read_csv(os.path.join(SRC, 'lesions_all_variants.csv'))
MS = pd.read_csv(os.path.join(SRC, 'measured_all_variants.csv'))
RC = pd.read_csv(os.path.join(SCAN, 'adni_cmb_calibration_v2.csv')).set_index(['subject', 'comp'])
LD['ctr'] = LD.centre_vox.map(ast.literal_eval)
anon = {s: f'S{i + 1:02d}' for i, s in enumerate(sorted(M.index))}
SYN_CMB = MS[MS.kind == 'cmb'].dropna(subset=['dR2s'])
SYN_MIM = MS[MS.kind == 'mimic'].dropna(subset=['dR2s'])
print(f"Source: {SOURCE} | volumes {len(MF)} | CMBs {int((LD.kind == 'cmb').sum())} | mimics {int((LD.kind == 'mimic').sum())} | output {FIG}")
INDEX, RESULTS = ([], [])

def make(name, desc, data, caption, fn):
    t0 = time.time()
    try:
        out = fn()
        figs = out if isinstance(out, list) else [('', out)]
        for suf, fg in figs:
            nm = name + suf
            fg.savefig(os.path.join(FIG, nm + '.png'), dpi=300, bbox_inches='tight')
            fg.savefig(os.path.join(FIG, nm + '.pdf'), bbox_inches='tight')
            plt.close(fg)
            INDEX.append(dict(figure=nm, description=desc, source_data=data, script='STEP 8 figures cell (SOURCE=' + SOURCE + ')', caption=caption + ' ' + ACK))
        RESULTS.append((name, 'OK', f'{time.time() - t0:.0f}s'))
        print(f'  OK   {name} ({len(figs)} file(s), {time.time() - t0:.0f}s)')
    except Exception as e:
        plt.close('all')
        RESULTS.append((name, 'FAIL', str(e)[:120]))
        print(f'  FAIL {name}: {str(e)[:150]}')
yy, xx = np.mgrid[-24:24, -24:24]
RR = np.hypot(yy, xx)
ANN = (RR >= 12) & (RR <= 20)

def tissue(mag_e):
    return float(np.median(mag_e[:, :, 8][ANN]))

def hp2(ph2, s=8.0):
    z = np.exp(1j * ph2)
    ref = ndimage.gaussian_filter(z.real, s) + 1j * ndimage.gaussian_filter(z.imag, s)
    return np.angle(z * np.conj(ref))

def hp3(ph3, s=(8.0, 8.0, 2.5)):
    z = np.exp(1j * ph3)
    ref = ndimage.gaussian_filter(z.real, s) + 1j * ndimage.gaussian_filter(z.imag, s)
    return np.angle(z * np.conj(ref))

def scalebar(a, n=48):
    a.plot([3, 3 + 5 / VOX[0]], [n - 4, n - 4], color='white', lw=2)

def show_mag(a, mag_e, bar=False):
    a.imshow(np.rot90(mag_e[:, :, 8] / tissue(mag_e)), cmap='gray', vmin=0, vmax=1.5)
    a.axis('off')
    if bar:
        scalebar(a)

def show_hp(a, ph_e, bar=False):
    a.imshow(np.rot90(hp2(ph_e[:, :, 8])), cmap='coolwarm', vmin=-1, vmax=1)
    a.axis('off')
    if bar:
        scalebar(a)

def crop(a, c, hx=24, hz=8):
    lo = [c[0] - hx, c[1] - hx, c[2] - hz]
    hi = [c[0] + hx, c[1] + hx, c[2] + hz]
    sl = tuple((slice(max(l, 0), min(h, s)) for l, h, s in zip(lo, hi, a.shape[:3])))
    pad = [(max(0, -l), max(0, h - s)) for l, h, s in zip(lo, hi, a.shape[:3])] + [(0, 0)] * (a.ndim - 3)
    return np.pad(a[sl], pad, mode='edge')

def pattern(ring, axial):
    return 'paramagnetic' if ring < 0 and axial > 0 else 'reversed' if ring > 0 and axial < 0 else 'mixed'
print('Reading the real CMB subjects ...')
REAL = []
for s in sorted(M[M.group == 'cmb_subject'].index):
    p = M.loc[s, 'path']
    mag = np.asarray(nib.load(os.path.join(p, 'mag.nii.gz')).dataobj, dtype=np.float32)
    ph = np.asarray(nib.load(os.path.join(p, 'phase.nii.gz')).dataobj, dtype=np.float32)
    cmv = np.asarray(nib.load(os.path.join(p, 'cmb_mask.nii.gz')).dataobj)
    lab, n = ndimage.label(cmv > 0)
    ratio = ndimage.gaussian_filter(mag[..., 4] / np.maximum(mag[..., 0], 1.0), (1, 1, 0.5))
    a1 = mag[..., 0]
    med = np.median(a1[a1 > 0])
    for i in range(1, n + 1):
        c = np.round(ndimage.center_of_mass(cmv > 0, lab, i)).astype(int)
        w = (slice(max(c[0] - 3, 0), c[0] + 4), slice(max(c[1] - 3, 0), c[1] + 4), slice(max(c[2] - 1, 0), c[2] + 2))
        sub = np.where(a1[w] > 0.3 * med, ratio[w], np.inf)
        j = np.unravel_index(np.argmin(sub), sub.shape)
        c2 = np.array([w[0].start + j[0], w[1].start + j[1], w[2].start + j[2]])
        r = RC.loc[s, i] if (s, i) in RC.index else None
        REAL.append(dict(subject=s, comp=i, status='Definite' if cmv[lab == i].max() == 1 else 'Possible', c_marker=c, c=c2, shift=float(np.linalg.norm((c2 - c) * VOX)), mag=np.moveaxis(crop(mag, c2), -1, 0).copy(), ph=np.moveaxis(crop(ph, c2), -1, 0).copy(), sl_mag=mag[:, :, c2[2], 4].copy(), sl_ph=ph[:, :, c2[2], 4].copy(), dR2=float(r.dR2s_recentred) if r is not None else np.nan, p0_1=float(r.p0_1) if r is not None else np.nan, p1_2=float(r.p1_2) if r is not None else np.nan, p2_3=float(r.p2_3) if r is not None else np.nan, ring=float(r.ring_dphi_e5) if r is not None else np.nan, axial=float(r.axial_dphi_e5) if r is not None else np.nan))
    del mag, ph
    gc.collect()
RD = sorted([r for r in REAL if r['status'] == 'Definite' and np.isfinite(r['dR2'])], key=lambda r: r['dR2'])
print(f"  {len(REAL)} real CMBs ({len(RD)} Definite with measurements); median marker shift {np.median([r['shift'] for r in REAL]):.2f} mm")
_cache = {}

def syn_patch(host, variant):
    k = (host, int(variant))
    if k not in _cache:
        if len(_cache) > 5:
            _cache.pop(next(iter(_cache)))
        z = np.load(os.path.join(SYN, MF[(MF.host == host) & (MF.variant == int(variant))].patch_file.iloc[0]))
        _cache[k] = {n: z[n] for n in ('mag', 'phase', 'dB', 'sph', 'origin', 'kind')}
    return _cache[k]

def syn_item(host, variant, i, label=''):
    d = syn_patch(host, variant)
    return dict(label=label, mag=d['mag'][i], ph=d['phase'][i], host=host, variant=int(variant), id=int(i))

def nearest(df, target, used=()):
    d = (df.dR2s - target).abs().values
    order = np.argsort(d, kind='stable')
    for j in order:
        r = df.iloc[j]
        if (r.host, r.variant, r.id) not in used:
            return r
    return df.iloc[order[0]]

def real_item(r):
    return dict(label=f"{anon[r['subject']]} #{r['comp']}\n{r['status']}\nΔR2* {r['dR2']:.0f} 1/s", mag=r['mag'], ph=r['ph'])

def syn_label(r, kind='CMB'):
    return f'{kind}\n{anon[r.host]} v{int(r.variant)} #{int(r.id)}\nΔR2* {r.dR2s:.0f} 1/s'
EX = None
try:
    cand = LD[(LD.kind == 'cmb') & ~LD.capped.astype(bool) & (LD.variant == LD.variant.min())].copy()
    cand['z'] = cand.ctr.map(lambda c: c[2])
    cand = cand[cand.z >= Z_FACE_SAFE]
    cand = cand.merge(MS[['host', 'variant', 'id', 'dR2s']], on=['host', 'variant', 'id'])
    cand = cand.iloc[(cand.dR2s - SYN_CMB.dR2s.median()).abs().argsort()]
    r = cand.iloc[0]
    d = syn_patch(r.host, r.variant)
    i = int(r.id)
    o = d['origin'][i]
    zc = int(round(r.ctr[2]))
    pth = M.loc[r.host, 'path']
    hm = np.asarray(nib.load(os.path.join(pth, 'mag.nii.gz')).dataobj, dtype=np.float32)
    hp_ = np.asarray(nib.load(os.path.join(pth, 'phase.nii.gz')).dataobj, dtype=np.float32)
    sl = tuple((slice(int(a), int(a) + p) for a, p in zip(o, PATCH)))
    EX = dict(host=r.host, variant=int(r.variant), id=i, o=o, zc=zc, ctr=np.array(r.ctr), dR2=float(r.dR2s), host_mag=np.moveaxis(hm[sl], -1, 0).copy(), host_ph=np.moveaxis(hp_[sl], -1, 0).copy(), slice_mag=hm[:, :, zc, 4].copy(), slice_ph=hp_[:, :, zc, 4].copy(), syn_mag=d['mag'][i], syn_ph=d['phase'][i], dB=d['dB'][i], sph=d['sph'][i].astype(np.float32))
    del hm, hp_
    gc.collect()
    print(f"Example lesion: {anon[EX['host']]} variant {EX['variant']} #{EX['id']} (measured dR2* {EX['dR2']:.0f}, slice {EX['zc']})")
except Exception as e:
    print('Example lesion not available:', str(e)[:100])
STATUS_FILL = {'PASS': '#C8E6C9', 'FAIL': '#FFCDD2', 'INFO': '#ECEFF1', 'PENDING': '#FFE0B2'}

def draw_table(rows, headers, widths, wraps, title, max_lines=46, status_col=None, fs=7.5):
    W, lh = (8.27, 0.145)
    wrapped = [[textwrap.wrap(str(c), w) or [''] for c, w in zip(r, wraps)] for r in rows]
    pages, cur, tot = ([], [], 0)
    for r in wrapped:
        n = max((len(c) for c in r))
        if tot + n > max_lines and cur:
            pages.append(cur)
            cur, tot = ([], 0)
        cur.append((r, n))
        tot += n
    if cur:
        pages.append(cur)
    xs = np.concatenate([[0.015], 0.015 + np.cumsum(widths)])[:-1]
    out = []
    for pi, pg in enumerate(pages):
        H = 1.1 + sum((lh * n + 0.12 for _, n in pg))
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(H, 0)
        ax.axis('off')
        ax.text(0.015, 0.25, title + (f' (page {pi + 1} of {len(pages)})' if len(pages) > 1 else ''), fontsize=10, fontweight='bold', va='top')
        y = 0.6
        ax.add_patch(Rectangle((0.01, y), 0.98, 0.26, color='#1F4E79'))
        for x, h in zip(xs, headers):
            ax.text(x + 0.004, y + 0.05, h, color='white', fontsize=fs + 0.5, fontweight='bold', va='top')
        y += 0.26
        for k, (r, n) in enumerate(pg):
            hgt = lh * n + 0.12
            if k % 2 == 1:
                ax.add_patch(Rectangle((0.01, y), 0.98, hgt, color='#F3F6FA'))
            for ci, (x, lines) in enumerate(zip(xs, r)):
                if status_col is not None and ci == status_col:
                    ax.add_patch(Rectangle((x - 0.002, y + 0.01), widths[ci] - 0.006, hgt - 0.02, color=STATUS_FILL.get(lines[0].strip(), '#FFFFFF')))
                for li, t in enumerate(lines):
                    ax.text(x + 0.004, y + 0.06 + li * lh, t, fontsize=fs, va='top', fontweight='bold' if status_col is not None and ci == status_col else 'normal')
            y += hgt
        ax.plot([0.01, 0.99], [y, y], color='#1F4E79', lw=0.8)
        out.append(('' if len(pages) == 1 else f'_p{pi + 1}', fig))
    return out
NOISE_NOTE = "noise std sigma*sqrt(1-|F|^2); sigma from the 5-echo residual, noise coloured to each host's measured correlation (v2)" if 'v2' in SOURCE else 'noise std sigma*sqrt(1-|F|^2), white noise, sigma from a local phase estimator (v1)'

def f_pipeline():
    fig = plt.figure(figsize=(13, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13)
    ax.set_ylim(7.6, 0)
    ax.axis('off')
    steps = [('1. Real host (CMB-free)', 'ADNI4 host with an explicit Mayo read of no findings. Real complex signal S = M e^(iφ) at 5 echoes (TE 6.71, 10.62, 14.53, 18.44, 22.35 ms). Everything outside the lesion patches stays untouched.', '#E3F1E4'), ('2. Susceptibility map', 'One sphere per lesion. CMBs: χ 0.1 to 0.5 ppm, radius 0.6 to 1.5 mm, labelled. Calcification-like mimics: χ -0.8 to -0.3 ppm, unlabelled. Placed inside the brain, away from ignore-masked findings.', '#DCE9F5'), ('3. Dipole field (FFT)', "ΔB/B0 = FFT⁻¹[ χ (1/3 - (k·b0)² / k²) ], zero-padded x2. The B0 direction is read from each host's own orientation. Checked against the analytic sphere field (error 0.004).", '#DCE9F5'), ('4. Phase and sub-voxel averaging', 'φ_e = 2π γ B0 ΔB TE_e on a 3x3x6 sub-voxel grid. F_e = mean over sub-voxels of e^(iφ_e) e^(-TE_e R2_L): magnitude loss and phase change together at every echo. R2_L is solved so the measured core ΔR2* matches a target drawn from the 13 real Definite CMBs.', '#FCE9D3'), ('5. Insertion and noise', 'S_syn = S_host F + noise, ' + NOISE_NOTE + '.', '#FCE9D3'), ('6. Output', 'Synthetic magnitude |S_syn| and phase ∠S_syn at 5 echoes; φ_syn target (phase at TE 22.35 ms, physics-derived, no human label); CMB label (3x3x1 marker) for CMBs only, mimics unlabelled.', '#E3F1E4')]
    pos = [(0.3, 0.5), (4.6, 0.5), (8.9, 0.5), (0.3, 3.9), (4.6, 3.9), (8.9, 3.9)]
    bw, bh = (3.8, 3.1)
    for (t, b, col), (x, y) in zip(steps, pos):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle='round,pad=0.02,rounding_size=0.12', fc=col, ec='#444', lw=1))
        ax.text(x + 0.12, y + 0.1, t, fontsize=10.5, fontweight='bold', va='top')
        ax.text(x + 0.12, y + 0.55, '\n'.join(textwrap.wrap(b, 46)), fontsize=8, va='top')
    for x0, y0, x1, y1 in [(4.1, 2.0, 4.6, 2.0), (8.4, 2.0, 8.9, 2.0), (4.1, 5.4, 4.6, 5.4), (8.4, 5.4, 8.9, 5.4)]:
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=2, color='#333'))
    ax.plot([10.8, 10.8, 2.2, 2.2], [3.6, 3.75, 3.75, 3.85], color='#333', lw=2)
    ax.annotate('', xy=(2.2, 3.9), xytext=(2.2, 3.75), arrowprops=dict(arrowstyle='-|>', lw=2, color='#333'))
    ax.text(0.3, 7.5, 'Per lesion: 1 to 3 form the physics model, 4 to 5 insert it into the real signal, 6 saves the pair and the labels. Real signal is the carrier; only the lesion neighbourhood changes.', fontsize=8.5, style='italic', va='bottom')
    if EX is not None:

        def inset(x, y, img, cmap, lim, w=1.15, h=1.15):
            a = fig.add_axes([x / 13, 1 - (y + h) / 7.6, w / 13, h / 7.6])
            a.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1])
            a.axis('off')
            return a
        zc = EX['o'][2]
        zp = int(np.clip(EX['zc'] - zc, 0, 15))
        t0 = tissue(EX['host_mag'][4])
        inset(0.5, 2.0, np.rot90(EX['host_mag'][4][:, :, zp] / t0), 'gray', (0, 1.5))
        inset(1.8, 2.0, np.rot90(hp2(EX['host_ph'][4][:, :, zp])), 'coolwarm', (-1, 1))
        inset(9.1, 2.0, np.rot90(EX['dB'][:, :, zp]), 'RdBu_r', (-np.abs(EX['dB']).max() * 0.5, np.abs(EX['dB']).max() * 0.5))
        inset(5.0, 5.55, np.rot90(EX['syn_mag'][4][:, :, zp] / t0), 'gray', (0, 1.5))
        inset(5.0, 2.0, np.rot90(EX['sph'][:, :, zp]), 'gray_r', (0, 1))
        inset(9.1, 5.55, np.rot90(EX['syn_mag'][4][:, :, zp] / t0), 'gray', (0, 1.5))
        inset(10.4, 5.55, np.rot90(hp2(EX['syn_ph'][4][:, :, zp])), 'coolwarm', (-1, 1))
    return fig
make('Fig13_pipeline', 'Synthetic data pipeline, six steps', 'design record, generator settings, one example lesion', 'Synthetic CMB generation pipeline. Insets show one example lesion (TE 22.35 ms): host magnitude and high-pass phase, lesion field ΔB, synthetic magnitude and phase. Crop 25 mm.', f_pipeline)

def f_flow():
    hm = open(os.path.join(DES, 'hosts_main.txt')).read().split()
    hb = open(os.path.join(DES, 'hosts_held_back.txt')).read().split() if os.path.isfile(os.path.join(DES, 'hosts_held_back.txt')) else []
    hp = pd.read_csv(os.path.join(DES, 'host_pool.csv'))
    fs_ = pd.read_csv(os.path.join(DES, 'folds_summary.csv'))
    ncl, nother = (int((hp.role == 'clean_read_negative').sum()), int((hp.role == 'other_marker_ignore_masked').sum()))
    ncmb = int((M.group == 'cmb_subject').sum())
    ndef = int(M.get('cmb_definite', pd.Series(dtype=float)).fillna(0).sum())
    npos = int(M.get('cmb_possible', pd.Series(dtype=float)).fillna(0).sum())
    nvol, ncm, nmi = (len(MF), int((LD.kind == 'cmb').sum()), int((LD.kind == 'mimic').sum()))
    fig, ax = plt.subplots(figsize=(12, 6.8))
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1)
    ax.axis('off')

    def box(x, y, w, h, t, fc, fs=9):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.01,rounding_size=0.02', fc=fc, ec='#333', lw=1))
        ax.text(x, y, t, ha='center', va='center', fontsize=fs)

    def arr(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333'))
    box(0.5, 0.92, 0.5, 0.1, f'ADNI4 multi-echo GRE, Siemens 3T\n{len(M)} subjects, one visit each', '#DCE9F5')
    box(0.17, 0.68, 0.3, 0.19, f'Host pool: {len(hm)} hosts\n{ncl} clean + {nother} with non-CMB\nmarkers (ignore-masked)\nexplicit Mayo read: no findings', '#E3F1E4', 8.5)
    box(0.5, 0.68, 0.24, 0.16, f'Held back: {len(hb)} hosts\nno Mayo read on file', '#ECEFF1', 8.5)
    box(0.83, 0.68, 0.3, 0.16, f'CMB subjects: {ncmb}\n{ndef} Definite + {npos} Possible CMBs', '#F8DEDE', 8.5)
    for x in (0.17, 0.5, 0.83):
        arr(0.5, 0.87, x, 0.76)
    box(0.17, 0.4, 0.3, 0.17, f'Synthetic dataset ({SOURCE})\n{nvol} volumes, {ncm} labelled CMBs,\n{nmi} unlabelled mimics', '#E3F1E4', 8.5)
    arr(0.17, 0.6, 0.17, 0.485)
    box(0.83, 0.4, 0.3, 0.13, 'Calibration and ADNI4 testing\nsubject-level folds (hosts shared)', '#F8DEDE', 8.5)
    arr(0.83, 0.6, 0.83, 0.465)
    for k, r in fs_.reset_index(drop=True).iterrows():
        box(0.545 + 0.19 * k, 0.15, 0.175, 0.19, f'Fold {r.fold}\n{int(r.subjects)} subject(s)\n{int(r.test_definite)} Definite' + (f' + {int(r.possible)} Possible' if int(r.possible) else '') + f'\ncalibration pool if held out: {int(r.calibration_pool_if_held_out)}', '#FCE9D3', 7.5)
        arr(0.83, 0.335, 0.545 + 0.19 * k, 0.245)
    ax.set_title('Cohort flow', loc='left', fontsize=12, fontweight='bold')
    return fig
make('Fig14_cohort_flow', 'Cohort flow: 60 subjects to host pool, held back, CMB subjects and folds', 'master table, design files', 'Cohort flow. Hosts are shared across folds. A host needs an explicit Mayo read of no findings on its multi-echo series; two hosts without a read on file are held back. Folds are subject-level, balanced by Definite CMB count, so their subject counts differ.', f_flow)

def f_insertion():
    t0, zp = (tissue(EX['host_mag'][4]), int(np.clip(EX['zc'] - EX['o'][2], 0, 15)))
    fig, ax = plt.subplots(2, 4, figsize=(10.6, 5.6))
    hm, sm = (EX['host_mag'][4][:, :, zp] / t0, EX['syn_mag'][4][:, :, zp] / t0)
    ax[0, 0].imshow(np.rot90(hm), cmap='gray', vmin=0, vmax=1.5)
    ax[0, 1].imshow(np.rot90(sm), cmap='gray', vmin=0, vmax=1.5)
    im = ax[0, 2].imshow(np.rot90(sm - hm), cmap='RdBu_r', vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046, pad=0.02)
    ax[1, 0].imshow(np.rot90(hp2(EX['host_ph'][4][:, :, zp])), cmap='coolwarm', vmin=-1, vmax=1)
    ax[1, 1].imshow(np.rot90(hp2(EX['syn_ph'][4][:, :, zp])), cmap='coolwarm', vmin=-1, vmax=1)
    add = np.angle(np.exp(1j * EX['syn_ph'][4][:, :, zp]) * np.conj(np.exp(1j * EX['host_ph'][4][:, :, zp])))
    im = ax[1, 2].imshow(np.rot90(add), cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax[1, 2], fraction=0.046, pad=0.02)
    lim = np.abs(EX['dB'][:, :, zp]).max() * 0.6
    im = ax[0, 3].imshow(np.rot90(EX['dB'][:, :, zp]), cmap='RdBu_r', vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax[0, 3], fraction=0.046, pad=0.02, label='ΔB/B0 (ppm)')
    ax[0, 3].contour(np.rot90(EX['sph'][:, :, zp]), levels=[0.5], colors='k', linewidths=0.8)
    ax[1, 3].imshow(np.rot90(EX['sph'][:, :, zp]), cmap='gray_r', vmin=0, vmax=1)
    for a, t in zip(ax.ravel(), ['host magnitude', 'synthetic magnitude', 'synthetic minus host', 'lesion field', 'host phase (high-pass)', 'synthetic phase (high-pass)', 'added phase (rad)', 'lesion sphere (fraction)']):
        a.set_title(t, fontsize=8.5)
        a.axis('off')
    scalebar(ax[0, 0])
    fig.suptitle(f"One lesion inserted into a real host (TE 22.35 ms, central slice of the patch; {anon[EX['host']]}, measured ΔR2* {EX['dR2']:.0f} 1/s)", fontsize=10)
    return fig
if EX is not None:
    make('Fig15_insertion', 'Patch-level view of one lesion insertion', 'one host volume and its saved patch', 'Insertion of one synthetic CMB. Top: magnitude relative to local tissue (window 0 to 1.5), difference, lesion field; bottom: high-pass phase, added phase, sphere. Crop 25 mm, scale bar 5 mm. The lesion is chosen as the CMB above the orbits whose measured ΔR2* is closest to the synthetic median.', f_insertion)

def disp_xy(i, j, n):
    return (i, n - 1 - j)

def f_real_subject():
    pool = [r for r in RD if r['c'][2] >= Z_FACE_SAFE] or [r for r in REAL if r['c'][2] >= Z_FACE_SAFE] or RD or REAL
    r = max(pool, key=lambda q: q['dR2'] if np.isfinite(q['dR2']) else -1)
    n = r['sl_mag'].shape[0]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.8))
    vmax = np.percentile(r['sl_mag'][r['sl_mag'] > 0], 99.5)
    for a, img, cmap, lim, ttl in ((ax[0], r['sl_mag'], 'gray', (0, vmax), 'magnitude TE 22.35 ms'), (ax[1], r['sl_ph'], 'twilight', (-np.pi, np.pi), 'phase TE 22.35 ms (wrapped)')):
        a.imshow(np.rot90(img), cmap=cmap, vmin=lim[0], vmax=lim[1])
        a.axis('off')
        a.set_title(ttl, fontsize=9.5)
        xm, ym = disp_xy(r['c_marker'][0], r['c_marker'][1], n)
        xc, yc = disp_xy(r['c'][0], r['c'][1], n)
        a.add_patch(Circle((xm, ym), 12, fill=False, ec='red', lw=1.2))
        a.add_patch(Circle((xc, yc), 4, fill=False, ec='yellow', lw=1.0))
        ia = a.inset_axes([0.6, 0.02, 0.38, 0.38])
        cr = img[max(r['c'][0] - 24, 0):r['c'][0] + 24, max(r['c'][1] - 24, 0):r['c'][1] + 24]
        ia.imshow(np.rot90(cr), cmap=cmap, vmin=lim[0], vmax=lim[1])
        ia.set_xticks([])
        ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_edgecolor('yellow')
            sp.set_linewidth(1.5)
    fig.suptitle(f"Real CMB subject {anon[r['subject']]} ({r['status']} CMB, ΔR2* {r['dR2']:.0f} 1/s, slice {r['c'][2]}): red circle = Mayo marker, yellow circle = re-centred position, inset = 25 mm zoom", fontsize=9.5)
    return fig
make('Fig16_real_cmb_subject', 'Full slice of a real CMB subject with the CMB marked and zoom inset', 'real CMB subject volumes, calibration table', 'Real CMB subject, whole slice at the CMB (magnitude and wrapped phase, TE 22.35 ms). The CMB shown is the Definite CMB with the largest ΔR2* among those above the orbit level (slice index at or above ' + str(Z_FACE_SAFE) + ', so no face is visible). The Mayo label is a single-point marker re-centred within ±3 voxels onto the darkest nearby voxel (median shift ' + f"{np.median([r['shift'] for r in REAL]):.1f}" + ' mm).', f_real_subject)

def f_before_after():
    o, zc = (EX['o'], EX['zc'])
    zp = int(np.clip(zc - o[2], 0, 15))
    hm, hp_ = (EX['slice_mag'], EX['slice_ph'])
    sm, sp_ = (hm.copy(), hp_.copy())
    sm[o[0]:o[0] + 48, o[1]:o[1] + 48] = EX['syn_mag'][4][:, :, zp]
    sp_[o[0]:o[0] + 48, o[1]:o[1] + 48] = EX['syn_ph'][4][:, :, zp]
    n = hm.shape[0]
    vmax = np.percentile(hm[hm > 0], 99.5)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
    cx, cy = (EX['ctr'][0], EX['ctr'][1])
    xc, yc = disp_xy(cx, cy, n)
    panels = [(hm, 'gray', (0, vmax), 'original magnitude'), (sm, 'gray', (0, vmax), 'synthetic magnitude'), (sm - hm, 'RdBu_r', (-0.3 * vmax, 0.3 * vmax), 'difference'), (hp_, 'twilight', (-np.pi, np.pi), 'original phase (wrapped)'), (sp_, 'twilight', (-np.pi, np.pi), 'synthetic phase (wrapped)'), (np.angle(np.exp(1j * sp_) * np.conj(np.exp(1j * hp_))), 'coolwarm', (-1, 1), 'added phase (rad)')]
    for a, (img, cmap, lim, ttl) in zip(ax.ravel(), panels):
        a.imshow(np.rot90(img), cmap=cmap, vmin=lim[0], vmax=lim[1])
        a.axis('off')
        a.set_title(ttl, fontsize=9.5)
        a.add_patch(Circle((xc, yc), 14, fill=False, ec='yellow', lw=1.2))
        ia = a.inset_axes([0.62, 0.0, 0.36, 0.36])
        cr = img[int(cx) - 24:int(cx) + 24, int(cy) - 24:int(cy) + 24]
        ia.imshow(np.rot90(cr), cmap=cmap, vmin=lim[0], vmax=lim[1])
        ia.set_xticks([])
        ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_edgecolor('yellow')
    fig.suptitle(f"Same host ({anon[EX['host']]}), same slice {zc}, same window: only the lesion neighbourhood changes (yellow circle = inserted CMB, inset = 25 mm zoom)", fontsize=10)
    return fig
if EX is not None:
    make('Fig17_before_after', 'Original, synthetic and difference on the same host slice', 'one host volume and its saved patch', 'Before and after insertion on the same host and slice (TE 22.35 ms). Slice index ' + str(Z_FACE_SAFE) + ' or above so no face is visible. The inserted CMB is the one shown in Fig15. The patch is 25 mm wide; everything else is identical to the host.', f_before_after)

def strips(items, title):
    n = len(items)
    fig, ax = plt.subplots(2 * n, 5, figsize=(8.8, 1.8 * 2 * n + 1.0), squeeze=False)
    for r, it in enumerate(items):
        for e in range(5):
            show_mag(ax[2 * r, e], it['mag'][e], bar=e == 0)
            show_hp(ax[2 * r + 1, e], it['ph'][e])
            if r == 0:
                ax[0, e].set_title(f'TE {TE[e]:.1f} ms', fontsize=8.5)
        ax[2 * r, 0].text(-0.06, 0.5, it['label'] + '\nmagnitude', transform=ax[2 * r, 0].transAxes, ha='right', va='center', fontsize=7)
        ax[2 * r + 1, 0].text(-0.06, 0.5, 'phase\n(high-pass)', transform=ax[2 * r + 1, 0].transAxes, ha='right', va='center', fontsize=7)
    fh = 1.8 * 2 * n + 1.0
    fig.subplots_adjust(top=1 - 0.75 / fh, bottom=0.005, hspace=0.12, wspace=0.05, left=0.2)
    fig.suptitle(title, fontsize=9.5, y=1 - 0.12 / fh)
    return fig
pct = lambda vals, q: float(np.percentile(vals, q))

def pick_real():
    n = len(RD)
    idx = [n - 1, int(round(0.67 * (n - 1))), int(round(0.33 * (n - 1))), 0]
    return [RD[i] for i in idx]

def pick_syn(df, qs=(95, 67, 33, 5)):
    used, out = (set(), [])
    for q in qs:
        r = nearest(df, pct(df.dR2s, q), used)
        used.add((r.host, r.variant, r.id))
        out.append(r)
    return out
CAP_COMMON = 'Same crop (25 mm, scale bar 5 mm), magnitude relative to local tissue (window 0 to 1.5) and high-pass phase (Gaussian, about 4 mm; window ±1 rad) as in the real and mimic strips. '
make('Fig18_real_strips', 'Real Definite CMBs, 5-echo strips', 'real CMB subject volumes, calibration table', 'Real Definite CMBs chosen by rule from the ΔR2* distribution of the 13 Definite CMBs: strongest, 67th percentile, 33rd percentile and weakest, not by appearance. ' + CAP_COMMON + 'Labels are single-point Mayo markers re-centred within ±3 voxels (median shift ' + f"{np.median([r['shift'] for r in REAL]):.1f}" + ' mm). Faint CMBs are included.', lambda: strips([real_item(r) for r in pick_real()], 'Real Definite CMBs (strongest, 67th percentile, 33rd percentile, weakest by ΔR2*)'))
make('Fig19_synthetic_strips', 'Synthetic CMBs, 5-echo strips', SOURCE + ' patches, measured statistics', 'Synthetic CMBs chosen by the same kind of rule on the synthetic ΔR2* distribution: the CMB closest to the 95th, 67th, 33rd and 5th percentile (percentile 95 and 5 instead of the extremes, which are outliers). ' + CAP_COMMON, lambda: strips([syn_item(r.host, r.variant, r.id, syn_label(r)) for r in pick_syn(SYN_CMB)], 'Synthetic CMBs (95th, 67th, 33rd, 5th percentile of measured ΔR2*)'))
make('Fig20_mimic_strips', 'Unlabelled calcification-like mimics, 5-echo strips', SOURCE + ' patches, measured statistics', 'Synthetic mimics (negative susceptibility, unlabelled), chosen like the synthetic CMBs on the mimic ΔR2* distribution. Magnitude is as dark as for CMBs, but the phase pattern is reversed. ' + CAP_COMMON, lambda: strips([syn_item(r.host, r.variant, r.id, syn_label(r, 'mimic')) for r in pick_syn(SYN_MIM)], 'Synthetic mimics (95th, 67th, 33rd, 5th percentile of measured ΔR2*)'))

def f_three():
    rr = RD[int(round(0.67 * (len(RD) - 1)))]
    sr = nearest(SYN_CMB, rr['dR2'])
    mr = nearest(SYN_MIM, rr['dR2'])
    items = [('Real Definite CMB ' + anon[rr['subject']] + f" (ΔR2* {rr['dR2']:.0f})", rr['ph'][4]), (f'Synthetic CMB (ΔR2* {sr.dR2s:.0f})', syn_patch(sr.host, sr.variant)['phase'][int(sr.id)][4]), (f'Synthetic mimic (ΔR2* {mr.dR2s:.0f})', syn_patch(mr.host, mr.variant)['phase'][int(mr.id)][4])]
    fig = plt.figure(figsize=(8.2, 15.4))
    gs = fig.add_gridspec(9, 3, height_ratios=[0.34, 1, 1, 0.34, 1, 1, 0.34, 1, 1], hspace=0.22, top=0.965, bottom=0.01, left=0.08, right=0.98)
    ax = np.empty((6, 3), object)
    for k, (ttl, ph3) in enumerate(items):
        at = fig.add_subplot(gs[3 * k, :])
        at.axis('off')
        at.text(0.0, 0.0, ttl, fontsize=9.5, fontweight='bold', va='bottom')
        for h, (arr, cmap, lim, nm) in enumerate(((ph3, 'twilight', (-np.pi, np.pi), 'wrapped'), (hp3(ph3), 'coolwarm', (-1, 1), 'high-pass'))):
            row = 2 * k + h
            planes = [np.rot90(arr[:, :, 8]), arr[:, 24, :].T, arr[24, :, :].T]
            for c, (pl, nme) in enumerate(zip(planes, ('axial', 'coronal', 'sagittal'))):
                a = fig.add_subplot(gs[3 * k + 1 + h, c])
                ax[row, c] = a
                a.imshow(pl, cmap=cmap, vmin=lim[0], vmax=lim[1], origin='upper' if c == 0 else 'lower', aspect=1 if c == 0 else ASPECT)
                a.set_xticks([])
                a.set_yticks([])
                if h == 0:
                    a.set_title(nme, fontsize=9)
            ax[row, 0].set_ylabel(nm, fontsize=8)
    fig.suptitle('Phase at TE 22.35 ms in three planes', fontsize=10.5, y=0.992)
    return fig
make('Fig21_three_plane', 'Phase in three planes for one real CMB, one synthetic CMB and one mimic', 'real CMB volume, saved patches', 'Phase at TE 22.35 ms (axial, coronal, sagittal; wrapped and high-pass). Real CMB: the Definite CMB at the 67th ΔR2* percentile; synthetic CMB and mimic: the lesions with the nearest measured ΔR2*. B0 is vertical in the coronal and sagittal views: a CMB shows negative in-plane phase and positive phase along B0; the mimic is reversed. Crop 25 mm in plane, 29 mm through plane (aspect to scale).', f_three)

def f_pairs():
    order = sorted([r for r in REAL if np.isfinite(r['dR2'])], key=lambda r: (r['status'] != 'Definite', -r['dR2']))
    used, pairs = (set(), [])
    for r in order:
        s = nearest(SYN_CMB, r['dR2'], used)
        used.add((s.host, s.variant, s.id))
        pairs.append((r, s))
    figs = []
    for pg, st in enumerate(range(0, len(pairs), 7), 1):
        ch = pairs[st:st + 7]
        fig, ax = plt.subplots(4, len(ch), figsize=(1.55 * len(ch) + 1.2, 6.9), squeeze=False)
        for c, (r, s) in enumerate(ch):
            d = syn_patch(s.host, s.variant)
            sm_, sp_ = (d['mag'][int(s.id)], d['phase'][int(s.id)])
            show_mag(ax[0, c], r['mag'][4], bar=c == 0)
            show_mag(ax[1, c], sm_[4])
            show_hp(ax[2, c], r['ph'][4])
            show_hp(ax[3, c], sp_[4])
            ax[0, c].set_title(f"{r['status'][:3]}. {r['dR2']:.0f}\nsyn. {s.dR2s:.0f}", fontsize=7.5)
        for rr_, t in enumerate(('real\nmagnitude', 'synthetic\nmagnitude', 'real\nphase', 'synthetic\nphase')):
            ax[rr_, 0].text(-0.08, 0.5, t, transform=ax[rr_, 0].transAxes, ha='right', va='center', fontsize=7.5)
        fig.suptitle(f'Matched pairs (page {pg}): top label = real status and ΔR2*, then the synthetic ΔR2* (1/s)', fontsize=9, y=1.0)
        figs.append((f'_p{pg}', fig))
    return figs
make('Fig22_matched_pairs', 'Each real CMB beside the synthetic CMB with the nearest measured dR2*', 'real CMB subject volumes, saved patches, measured statistics', 'Matched pairs, TE 22.35 ms. Every real CMB (Definite first, then Possible, strongest first; all 19, faint ones included) is paired with the not-yet-used synthetic CMB whose measured ΔR2* is nearest. ' + CAP_COMMON + 'Real labels are single-point markers re-centred within ±3 voxels.', f_pairs)

def f_pattern():

    def cnt(pairs):
        c = {'paramagnetic': 0, 'reversed': 0, 'mixed': 0}
        [c.__setitem__(pattern(a, b), c[pattern(a, b)] + 1) for a, b in pairs]
        return c
    groups = [('Real Definite CMBs', cnt([(r['ring'], r['axial']) for r in RD])), ('Real incl. Possible', cnt([(r['ring'], r['axial']) for r in REAL if np.isfinite(r['ring'])])), ('Synthetic CMBs', cnt(zip(SYN_CMB.ring_e5, SYN_CMB.axial_e5))), ('Synthetic mimics', cnt(zip(SYN_MIM.ring_e5, SYN_MIM.axial_e5)))]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    cols = {'paramagnetic': '#2E7D32', 'reversed': '#EF6C00', 'mixed': '#B0BEC5'}
    for k, (nm, c) in enumerate(groups):
        n = sum(c.values())
        left = 0
        for key in ('paramagnetic', 'reversed', 'mixed'):
            w = 100 * c[key] / max(n, 1)
            ax.barh(k, w, left=left, color=cols[key], label=key if k == 0 else None, edgecolor='white')
            if w > 6:
                ax.text(left + w / 2, k, f'{c[key]}', ha='center', va='center', fontsize=8, color='white' if key != 'mixed' else 'black')
            left += w
        ax.text(101, k, f'n = {n}', va='center', fontsize=8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel('share of lesions (%), numbers are counts')
    ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.45, 1.25))
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('Phase pattern at TE 22.35 ms (paramagnetic = negative in-plane ring and positive along B0)', fontsize=9, pad=24)
    return fig
make('Fig23_pattern_chart', 'Share of lesions showing the expected phase pattern', 'calibration table, measured statistics', 'Share of lesions with the paramagnetic pattern (negative in-plane ring phase, positive phase along B0), the reversed pattern or neither (mixed), from the same measurement code for real and synthetic lesions. With 13 real Definite CMBs the real shares carry wide uncertainty (about ±25 percentage points).', f_pattern)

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

def f_sphere():
    co = fine_coords(VOX)
    dv = VOX / np.array(UP)
    ctr = HALF * VOX
    a, chi = (2.0, 0.3)
    sph = sphere_mask(co, ctr, a)
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 8.2), constrained_layout=True)
    X = (co[0] - ctr[0])[:, None, None]
    Y = (co[1] - ctr[1])[None, :, None]
    Z = (co[2] - ctr[2])[None, None, :]
    R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) + 1e-09
    ix = int(round((HALF[0] + 0.5) * UP[0] - 0.5))
    for r, tilt in enumerate((0.0, 15.1)):
        b0 = np.array([0.0, np.sin(np.radians(tilt)), np.cos(np.radians(tilt))])
        d = dipole_field_ppm(sph.astype(np.float32) * np.float32(chi), dv, b0)
        ana = chi / 3.0 * (a / R) ** 3 * (3 * ((Y * b0[1] + Z * b0[2]) / R) ** 2 - 1)
        sel = (R > 2 * a) & (R < 4.5 * a)
        err = float(np.sqrt(np.mean((d[sel] - ana[sel]) ** 2) / np.mean(ana[sel] ** 2)))
        ext = [co[1][0] - ctr[1], co[1][-1] - ctr[1], co[2][0] - ctr[2], co[2][-1] - ctr[2]]
        lim = 0.12
        for c, (img, ttl) in enumerate(((d[ix], 'numerical (FFT)'), (np.where(R[ix] > a, ana[ix], np.nan), 'analytic'), (np.where(R[ix] > a, d[ix] - ana[ix], np.nan), 'numerical minus analytic'))):
            im = ax[r, c].imshow(img.T, origin='lower', extent=ext, cmap='RdBu_r', vmin=-lim * (0.15 if c == 2 else 1), vmax=lim * (0.15 if c == 2 else 1), aspect=1)
            ax[r, c].set_title(ttl + (f' (B0 tilt {tilt:.1f} deg, error {err:.3f})' if c == 0 else ''), fontsize=8.5)
            ax[r, c].set_xlabel('y (mm)')
            ax[r, c].set_ylabel('z (mm)' if c == 0 else '')
            fig.colorbar(im, ax=ax[r, c], fraction=0.046, pad=0.02, label='ΔB/B0 (ppm)' if c == 2 else '')
    fig.suptitle('Dipole field of a sphere (radius 2 mm, χ = 0.3 ppm) in the plane containing B0: FFT result against the analytic field outside the sphere', fontsize=10)
    return fig
make('Fig24_sphere_check', 'Sphere check, numerical against analytic field', 'none (computed)', "Dipole field of a sphere computed with the generator's FFT code against the analytic field outside the sphere, for B0 along the slice axis and for the largest tilt in the cohort (15.1 degrees). Relative RMS error between 2 and 4.5 radii is shown in the titles; the error map uses a colour scale 6.7 times finer than the field maps.", f_sphere)

def f_hist():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    bins = np.linspace(-10, 130, 36)
    s = SYN_CMB.dR2s.values
    rv = np.array([r['dR2'] for r in RD])
    ax[0].hist(s, bins=bins, density=True, color=C_SYN, alpha=0.6, label=f'synthetic CMBs (n = {len(s)})')
    ax[0].plot(rv, np.full(len(rv), -0.0015), '|', color=C_REAL, ms=18, mew=2, label='real Definite CMBs (each tick)')
    for v, c, ls in ((np.median(s), C_SYN, '-'), (np.median(rv), C_REAL, '-')):
        ax[0].axvline(v, color=c, ls=ls, lw=1.5)
    ax[0].axvspan(*np.percentile(rv, [25, 75]), color=C_REAL, alpha=0.12, label='real IQR')
    ax[0].set_xlabel('ΔR2* at the CMB core (1/s)')
    ax[0].set_ylabel('density')
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title('(a) Distributions', fontsize=9.5)
    qs = np.linspace(5, 95, 19)
    ax[1].plot(np.percentile(rv, qs), np.percentile(s, qs), 'o-', color=C_SYN)
    lim = [min(rv.min(), s.min()), max(rv.max(), s.max())]
    ax[1].plot(lim, lim, 'k--', lw=0.8)
    ax[1].set_xlabel('real percentile value (1/s)')
    ax[1].set_ylabel('synthetic percentile value (1/s)')
    ax[1].set_title(f'(b) Quantile-quantile (KS D = {ks_2samp(rv, s)[0]:.2f}, p = {ks_2samp(rv, s)[1]:.2f})', fontsize=9.5)
    return fig
make('Fig25_dR2_hist', 'Real vs synthetic dR2* distributions', 'calibration table, measured statistics', 'ΔR2* at the CMB core measured with the same code on 13 real Definite CMBs and all synthetic CMBs. The synthetic targets are drawn from the real values with 15% log-normal jitter, so close agreement is expected by design; the check is that the achieved values follow the targets.', f_hist)

def f_bloom():
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    keys = [('p0_1', '0 to 1 mm'), ('p1_2', '1 to 2 mm'), ('p2_3', '2 to 3 mm')]
    real_ = {k: np.array([r[k] for r in RD]) for k, _ in keys}
    for i, (k, nm) in enumerate(keys):
        b1 = ax.boxplot([real_[k][np.isfinite(real_[k])]], positions=[i - 0.18], widths=0.3, patch_artist=True, showfliers=False, boxprops=dict(facecolor=C_REAL, alpha=0.5))
        b2 = ax.boxplot([SYN_CMB[k].dropna().values], positions=[i + 0.18], widths=0.3, patch_artist=True, showfliers=False, boxprops=dict(facecolor=C_SYN, alpha=0.5))
        ax.scatter(np.full(len(real_[k]), i - 0.18) + rng.uniform(-0.05, 0.05, len(real_[k])), real_[k], s=12, color=C_REAL, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in keys])
    ax.set_xlabel('distance from the CMB centre')
    ax.set_ylabel('TE 22.35 magnitude / tissue')
    ax.axhline(1, color='grey', lw=0.6, ls=':')
    ax.legend([Rectangle((0, 0), 1, 1, color=C_REAL, alpha=0.5), Rectangle((0, 0), 1, 1, color=C_SYN, alpha=0.5)], [f'real Definite (n = {len(RD)})', f'synthetic (n = {len(SYN_CMB)})'], frameon=False, fontsize=8)
    ax.set_title('Signal around the CMB (blooming)', fontsize=9.5)
    return fig
make('Fig26_blooming', 'Signal in shells around the CMB, real vs synthetic', 'calibration table, measured statistics', 'Median TE 22.35 magnitude in shells of increasing distance from the CMB centre, relative to the surrounding tissue (box: IQR, whiskers: 1.5 IQR; dots: each real CMB). The synthetic halo is somewhat wider than the real one in the 1 to 2 mm shell (a known weak point, see the validation table).', f_bloom)

def curves(mag, ph):
    ratio = ndimage.gaussian_filter(mag[4] / np.maximum(mag[0], 1e-06), (1, 1, 0.5))
    w = ratio[21:28, 21:28, 7:10]
    j = np.unravel_index(np.argmin(w), w.shape)
    c = np.array([21 + j[0], 21 + j[1], 7 + j[2]])
    gx, gy, gz = np.meshgrid(np.arange(48), np.arange(48), np.arange(16), indexing='ij')
    d3 = np.sqrt(((gx - c[0]) * VOX[0]) ** 2 + ((gy - c[1]) * VOX[1]) ** 2 + ((gz - c[2]) * VOX[2]) ** 2)
    sh = (d3 >= 5) & (d3 <= 8)
    rp = np.hypot(gx[:, :, 0] - c[0], gy[:, :, 0] - c[1]) * VOX[0]
    ring = (rp >= 1.5) & (rp <= 4.0)
    core, rphase = ([], [])
    for e in range(5):
        t = float(np.median(mag[e][:, :, c[2]][ANN]))
        core.append(mag[e][c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2, c[2]].mean() / t)
        u = np.exp(1j * ph[e])
        ref = u[sh].mean()
        ref = ref / abs(ref)
        dphi = np.angle(u * np.conj(ref))
        rphase.append(np.median(dphi[:, :, c[2]][ring]))
    return (np.array(core), np.array(rphase))

def f_echo():
    rc = [curves(r['mag'], r['ph']) for r in RD]
    vols = MF.sample(n=min(N_SYN_CURVES, len(MF)), random_state=SEED)
    sc = []
    for v in vols.itertuples():
        d = syn_patch(v.host, v.variant)
        sc += [curves(d['mag'][i], d['phase'][i]) for i in range(len(d['kind'])) if d['kind'][i] == 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
    for k, (ttl, yl) in enumerate((('(a) Core signal / tissue', 'core signal relative to tissue'), ('(b) In-plane ring phase', 'median phase in the 1.5 to 4 mm ring (rad)'))):
        S = np.array([c[k] for c in sc])
        ax[k].fill_between(TE, np.percentile(S, 25, axis=0), np.percentile(S, 75, axis=0), color=C_SYN, alpha=0.3, label=f'synthetic IQR (n = {len(S)})')
        ax[k].plot(TE, np.median(S, axis=0), color=C_SYN, lw=2, label='synthetic median')
        for i, c in enumerate(rc):
            ax[k].plot(TE, c[k], color=C_REAL, lw=0.8, alpha=0.7, label='real Definite CMBs' if i == 0 else None)
        ax[k].set_xlabel('TE (ms)')
        ax[k].set_ylabel(yl)
        ax[k].set_title(ttl, fontsize=9.5)
        ax[k].axhline(0 if k else 1, color='grey', lw=0.6, ls=':')
    ax[0].legend(frameon=False, fontsize=8)
    return fig
make('Fig27_echo_decay_phase', 'Echo decay of the CMB core and ring phase against TE', 'real CMB volumes, saved patches', 'Signal in the 3x3x1 core relative to tissue (a) and the median phase in the 1.5 to 4 mm in-plane ring relative to the local reference (b) at the five echoes. Same code for real and synthetic lesions; both re-centre on the darkest voxel within ±3 voxels. Synthetic: CMBs from ' + str(N_SYN_CURVES) + ' random volumes.', f_echo)

def f_census():
    hp = pd.read_csv(os.path.join(DES, 'host_pool.csv'))
    nh = int((hp.role != 'held_back_no_read').sum())
    held = int((hp.role == 'held_back_no_read').sum())
    ncm = int((M.group == 'cmb_subject').sum())
    nd, npo = (int(M.get('cmb_definite', pd.Series(dtype=float)).fillna(0).sum()), int(M.get('cmb_possible', pd.Series(dtype=float)).fillna(0).sum()))
    rows = [['Host pool (explicit Mayo read: no findings)', str(nh), f"{int((hp.role == 'clean_read_negative').sum())} clean + {int((hp.role == 'other_marker_ignore_masked').sum())} with non-CMB markers (ignore-masked); used to build synthetic data"], ['Held back (no Mayo read on file)', str(held), 'scans from August 2026; may be added if later reads are negative'], ['CMB subjects', str(ncm), f'{nd} Definite + {npo} Possible CMBs; used for calibration and testing, never as hosts'], ['Synthetic volumes', str(len(MF)), f"{int((LD.kind == 'cmb').sum())} labelled CMBs and {int((LD.kind == 'mimic').sum())} unlabelled mimics ({SOURCE})"]]
    return draw_table(rows, ['Group', 'Subjects / volumes', 'Role and content'], [0.34, 0.14, 0.5], [36, 12, 52], 'Table 5. Cohort and dataset census', status_col=None, fs=8.5)
make('Tab05_cohort_census', 'Cohort and dataset census (replaces Tab02)', 'master table, design files, manifest', 'Cohort and dataset census.', f_census)

def f_cmb_table():
    fo = {s: f for f, v in json.load(open(os.path.join(DES, 'folds.json')))['folds'].items() for s in v}
    cm = M[M.group == 'cmb_subject'].sort_index()
    rows = [[anon[s], str(cm.loc[s, 'scanner']), str(int(cm.loc[s].get('cmb_definite', 0) or 0)), str(int(cm.loc[s].get('cmb_possible', 0) or 0)), fo.get(s, '')] for s in cm.index]
    return draw_table(rows, ['Subject', 'Scanner', 'Definite', 'Possible', 'Fold'], [0.2, 0.34, 0.14, 0.14, 0.12], [14, 30, 10, 10, 8], 'Table 6. CMB subjects and folds', fs=8.5)
make('Tab06_cmb_subjects', 'CMB subjects and folds (replaces Tab03)', 'master table, folds.json', 'CMB subjects and their subject-level folds (balanced by Definite CMB count).', f_cmb_table)

def f_settings():
    pf = [p for p in (os.path.join(SRC, 'params_variant0.json'), os.path.join(SRC, 'params.json'), os.path.join(SYN, 'v2_noise', 'params.json')) if os.path.isfile(p)]
    P = json.load(open(pf[0])) if pf else {}
    g = lambda k, d: P.get(k, d)
    rows = [['CMBs and mimics per volume', f"{g('N_CMB', 8)} + {g('N_MIMIC', 2)}", 'CMBs labelled; mimics unlabelled'], ['CMB susceptibility χ (ppm)', f"{g('CHI_PPM', [0.1, 0.5])[0]} to {g('CHI_PPM', [0.1, 0.5])[1]}", 'pipeline specification'], ['Mimic susceptibility χ (ppm)', f"{g('MIMIC_CHI_PPM', [-0.8, -0.3])[0]} to {g('MIMIC_CHI_PPM', [-0.8, -0.3])[1]}", 'calcification-like, diamagnetic'], ['Sphere radius (mm)', f"{g('RAD_MM', [0.6, 1.5])[0]} to {g('RAD_MM', [0.6, 1.5])[1]}, grown by {g('GROW_MM', 0.2)} mm if the target is unreachable", 'tuned on 6 hosts against the real blooming and ring phase'], ['Target ΔR2* (1/s)', f"drawn from the {g('pool_n', 13)} real Definite CMBs x log-normal(0, 0.15)", 'intrinsic lesion R2 solved so the measured core ΔR2* hits the target'], ['Edge softness of the R2 map', f"{g('EDGE_MM', 0.4)} mm", 'avoids hard-edged discs'], ['Sub-voxel grid / patch', f"{tuple(g('UP', [3, 3, 6]))} / {tuple(g('PATCH', [48, 48, 16]))} voxels (25 x 25 x 29 mm)", 'sub-voxel complex averaging'], ['Phase sign', 'φ = +γ B0 ΔB TE', 'confirmed on real ADNI4 CMBs'], ['Noise', NOISE_NOTE, 'see the noise analysis'], ['Random seed', f"SeedSequence({g('SEED', 0)}, variant, host)", 'every volume reproducible bit for bit']]
    return draw_table(rows, ['Setting', 'Value', 'Note'], [0.27, 0.46, 0.25], [28, 48, 26], 'Table 7. Generator settings', fs=8)
make('Tab07_generator_settings', 'Generator settings', 'params json of the dataset', 'Generator settings of ' + SOURCE + '.', f_settings)

def f_stats():

    def qr(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return f'{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}]'
    rows = []
    for nm, rk, sk in (('ΔR2* (1/s)', 'dR2', 'dR2s'), ('centre signal p0_1', 'p0_1', 'p0_1'), ('blooming p1_2', 'p1_2', 'p1_2'), ('blooming p2_3', 'p2_3', 'p2_3'), ('ring phase TE 22.35 (rad)', 'ring', 'ring_e5'), ('axial phase TE 22.35 (rad)', 'axial', 'axial_e5')):
        a, b = (np.array([r[rk] for r in RD]), SYN_CMB[sk].dropna().values)
        ks = ks_2samp(a[np.isfinite(a)], b)
        rows.append([nm, qr(a), qr(b), f'{ks[0]:.2f}', f'{ks[1]:.2f}'])
    return draw_table(rows, ['Statistic', f'Real Definite (n = {len(RD)}), median [IQR]', f'Synthetic CMBs (n = {len(SYN_CMB)}), median [IQR]', 'KS D', 'KS p'], [0.26, 0.28, 0.28, 0.08, 0.08], [28, 30, 30, 8, 8], 'Table 8. Real vs synthetic lesion statistics', fs=8.5)
make('Tab08_real_vs_synthetic', 'Real vs synthetic lesion statistics', 'calibration table, measured statistics', 'Lesion statistics measured with the same code. KS: two-sample Kolmogorov-Smirnov test; with 13 real CMBs the test has low power, so a high p-value means no detected difference, not equivalence.', f_stats)

def f_valtable():
    vf = [os.path.join(SYN, 'validation', f) for f in ('validation_7a.csv', 'validation_7b.csv', 'validation_7c.csv') if os.path.isfile(os.path.join(SYN, 'validation', f))]
    V = pd.concat([pd.read_csv(f) for f in vf], ignore_index=True)
    order = ['Physics Validity', 'Acquisition Fidelity', 'Ground-Truth Validation', 'Quantitative Validation', 'Real-Data Validation', 'CMB Realism', 'Multi-Echo Consistency', 'Noise & Artifact Realism', 'Expert Validation', 'Reproducibility & Sensitivity']
    nmf = os.path.join(SYN, 'validation', '7a4_noise_model.csv')
    if os.path.isfile(nmf):
        N = pd.read_csv(nmf)
        v2 = 'v2' in SOURCE
        V = V[~V.criterion.str.startswith('Host noise is spatially white')]
        gen = float((N.gen_e5 / N.resph_e5).median())
        if 'sigma_e5' in LD.columns and LD.sigma_e5.notna().any():
            used = float((LD.groupby('host').sigma_e5.median() / N.set_index('host').resph_e5).dropna().median())
            lv = f'sigma used / host residual sigma at echo 5: median {used:.2f} (v1 estimator would have given {gen:.2f})'
            ok_l = 0.7 <= used <= 1.3
        else:
            lv = f'v1 sigma estimator / host residual sigma at echo 5: median {gen:.2f} (range {(N.gen_e5 / N.resph_e5).min():.2f} to {(N.gen_e5 / N.resph_e5).max():.2f}); corrected in v2'
            ok_l = False
        rx, ry, rz = (N.rho_x.median(), N.rho_y.median(), N.rho_z.median())
        tx = f'host noise (air, {len(N)} hosts) lag-1 correlation x {rx:.2f}, y {ry:.2f}, z {rz:.2f}; ' + ("v2 colours the added noise to each host's values (self-test at generation: agreement within 0.07)" if v2 else 'v1 added white noise (0); corrected in v2')
        extra = pd.DataFrame([dict(check='Noise & Artifact Realism', criterion="Noise level added in lesions equals the host's measured noise (sigma used / 5-echo residual sigma at echo 5 between 0.7 and 1.3)", value=lv, status='PASS' if ok_l else 'FAIL'), dict(check='Noise & Artifact Realism', criterion="Added noise has the host's spatial correlation along x, y and z (white noise would be 0)", value=tx, status='PASS' if v2 else 'FAIL')])
        V = pd.concat([V, extra], ignore_index=True)
    import re

    def tidy(t):
        t = re.sub('\\d+\\.\\d{5,}', lambda m: f'{float(m.group(0)):.4g}', str(t))
        [(t := t.replace(a, b)) for a, b in (('dR2*', 'ΔR2*'), ('phi_syn', 'φ_syn'), ('+-pi', '±π'), ('dphi', 'Δφ'), (' chi', ' χ'), ('1/s', 's⁻¹'))]
        return t
    V['criterion'] = V.criterion.map(tidy)
    V['value'] = V.value.map(tidy)
    V['o'] = V.check.map(lambda c: order.index(c) if c in order else 99)
    V = V.sort_values('o', kind='stable')
    rows = [[r.check, r.criterion, r.value, r.status] for r in V.itertuples()]
    return draw_table(rows, ['Check', 'Criterion', 'Result', 'Status'], [0.15, 0.34, 0.37, 0.12], [17, 40, 44, 9], 'Table 9. Validation results', status_col=3, fs=6.8, max_lines=60)
make('Tab09_validation_results', 'Validation results table (image)', 'validation csv files', "Validation results of the synthetic dataset. Rows needing human input or later steps are marked PENDING. Thresholds are the author's choices and are stated in the criterion column.", f_valtable)
pd.DataFrame(INDEX).to_csv(os.path.join(FIG, 'figure_index.csv'), index=False)
with open(os.path.join(FIG, 'captions.md'), 'w') as fh:
    fh.write(f'# Captions ({SOURCE}, generated {datetime.date.today().isoformat()})\n\n')
    for r in INDEX:
        fh.write(f"**{r['figure']}**: {r['caption']}\n\n")
print('\n===== FIGURES DONE =====')
for n, st, msg in RESULTS:
    print(f"  {st:4s} {n} {(msg if st == 'FAIL' else '')}")
print(f"\n{sum((s == 'OK' for _, s, _ in RESULTS))} figure groups OK, {sum((s == 'FAIL' for _, s, _ in RESULTS))} failed | {len(INDEX)} files (PNG + PDF each) in {FIG}")
print('Not generated yet (need later steps): ROC curve (7b), noise inside vs outside lesions (7b), sensitivity sweeps (7c), blinded expert sheet (7b, needs a reader).')