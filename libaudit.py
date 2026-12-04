# %% [markdown]
# # LibAudit: a self-supervised auditor for mislabelled MS/MS library spectra
#
# Public MS/MS libraries are the training data for nearly every metabolite-annotation model,
# yet some entries carry the wrong structure, the wrong adduct or a spectrum that cannot come
# from the annotated molecule. Existing cleaning pipelines (e.g. matchms) mainly validate *metadata*.
# LibAudit asks a different question: **is this spectrum physically and statistically consistent
# with the structure it is labelled with?**
#
# For every spectrum it computes five evidence signals:
#
# | signal | what it catches |
# |---|---|
# | precursor ppm error (structure + adduct vs measured m/z) | wrong structure / wrong adduct |
# | fragment explainability (intensity explained by sub-formulas of the labelled formula) | fragments impossible for the formula |
# | intensity above the precursor | contamination, wrong precursor |
# | replicate consistency (leave-one-out cosine to other spectra of the same InChIKey-14 + adduct) | isomer swaps, mix-ups |
# | cross-structure conflict (near-identical spectrum at the same m/z labelled with a different formula) | duplicated spectra with conflicting labels |
#
# Because there is no ground truth for "this entry is wrong", the auditor is trained
# **self-supervised**: realistic label errors are injected (near-isobaric structure swap, isomer swap,
# adduct mislabel), a gradient-boosted model learns to detect them from the five signals, and the
# detection quality is reported per error type with cross-validated ROC-AUC. The trained model then
# ranks the *real*, uncorrupted entries by suspicion.
#
# Data: the Enveda CASMI 2026 training library (public reference spectra from several source libraries).
# Output: `libaudit_suspects.csv` (ranked suspicious entries with reasons) and
# `libaudit_library_summary.csv` (suspicion rate per source library).

# %%
import os, re, glob, time, math, json, warnings
from functools import lru_cache
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

try:
    from rdkit import Chem, RDLogger
except ImportError:
    whl = sorted(glob.glob('/kaggle/input/**/rdkit-*cp3%d*.whl' % __import__('sys').version_info[1], recursive=True))
    os.system('pip install -q ' + (whl[-1] if whl else 'rdkit'))
    from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')

SEED = 7
RNG = np.random.default_rng(SEED)
MAX_SPECTRA = int(os.environ.get('LA_MAX_SPECTRA', 80_000))      # audited real spectra
STRUCT_PER_LIB = int(os.environ.get('LA_STRUCT_PER_LIB', 4_000))  # sampled structures per source library
SPEC_PER_STRUCT = int(os.environ.get('LA_SPEC_PER_STRUCT', 8))
CORRUPT_FRAC = float(os.environ.get('LA_CORRUPT_FRAC', 0.06))
FRAG_PPM, FRAG_DA = 10.0, 0.01
BIN = 0.01
NCPU = max(1, os.cpu_count() or 1)
OUT = os.environ.get('LA_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else '.')

MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165218, 'Na': 22.98976928, 'K': 38.96370668}
PROTON = 1.00727646688
ELEMS = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'Si']
ADDUCT_SHIFT = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.98922070, '[M+NH4]+': 18.03382555,
                '[M+K]+': 38.96315806, '[M+HCOO]-': 44.99820285, '[M+FA-H]-': 44.99820285,
                '[M+Cl]-': 34.96940126, '[M]+': -0.00054858, '[M-H2O+H]+': PROTON - 18.0105646863}


def parse_formula(f):
    out = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


# %% [markdown]
# ## 1. Load and sample the library

# %%
def find_train():
    if os.environ.get('LA_TRAIN'):
        return os.environ['LA_TRAIN']
    hits = [p for p in glob.glob('/kaggle/input/**/train.parquet', recursive=True) if 'enveda' in p.lower()]
    if not hits:
        hits = glob.glob('/kaggle/input/**/train.parquet', recursive=True) or glob.glob('**/train.parquet', recursive=True)
    return hits[0]


def load_sample(path):
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(path).schema_arrow.names
    want = ['spectrum_id', 'ingest_lib', 'adduct', 'precursor_mz', 'inchikey14', 'normalized_smiles',
            'ms2_mzs', 'ms2_normalized_intensities']
    extra = [c for c in cols if re.search(r'instrument|collision|energy', c, re.I)]
    use = [c for c in want if c in cols] + extra
    print('columns used:', use)
    meta = pd.read_parquet(path, columns=['ingest_lib', 'inchikey14'])
    print('library size:', len(meta), 'spectra;', meta.inchikey14.nunique(), 'structures')
    print(meta.ingest_lib.value_counts().to_string())
    keep = []
    for lib, g in meta.groupby('ingest_lib'):
        iks = g.inchikey14.drop_duplicates()
        iks = iks.sample(min(STRUCT_PER_LIB, len(iks)), random_state=SEED)
        sub = g[g.inchikey14.isin(set(iks))]
        sub = sub.groupby('inchikey14', group_keys=False).apply(lambda x: x.head(SPEC_PER_STRUCT))
        keep.append(sub.index.values)
    idx = np.concatenate(keep)
    if len(idx) > MAX_SPECTRA:
        idx = RNG.choice(idx, MAX_SPECTRA, replace=False)
    idx = np.sort(idx)
    tbl = pq.read_table(path, columns=use)               # arrow keeps the peak lists compact
    df = tbl.take(idx).to_pandas()
    del tbl
    if 'spectrum_id' not in df:
        df['spectrum_id'] = ['s%07d' % i for i in idx]
    df['row'] = idx
    return df


# %% [markdown]
# ## 2. Structure chemistry (formula, exact mass)

# %%
def _mol_info(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        f = CalcMolFormula(m)
        return f, ExactMolWt(m), int(Chem.GetFormalCharge(m))
    except Exception:
        return None


def chem_table(smiles):
    smiles = sorted(set(smiles))
    with Pool(NCPU) as p:
        info = p.map(_mol_info, smiles, chunksize=500)
    rows = [(s,) + i for s, i in zip(smiles, info) if i is not None]
    return pd.DataFrame(rows, columns=['normalized_smiles', 'formula', 'exact_mass', 'charge']).set_index('normalized_smiles')


# %% [markdown]
# ## 3. Per-spectrum physical signals

# %%
@lru_cache(maxsize=3000)
def heavy_grid(formula):
    comp = parse_formula(formula)
    els = [e for e in ELEMS if comp.get(e, 0) > 0]
    if not els:
        return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), comp.get('H', 0)
    ranges = [np.arange(comp[e] + 1) for e in els]
    size = int(np.prod([len(r) for r in ranges]))
    if size > 200_000:                                  # very large molecules: random sub-grid
        mesh = np.stack([RNG.integers(0, comp[e] + 1, 200_000) for e in els], -1)
    else:
        mesh = np.stack(np.meshgrid(*ranges, indexing='ij'), -1).reshape(-1, len(els))
    m = mesh @ np.array([MONO[e] for e in els])
    col = {e: mesh[:, i] for i, e in enumerate(els)}
    z = np.zeros(len(mesh))
    tet = col.get('C', z) + col.get('Si', z)
    tri = col.get('N', z) + col.get('P', z)
    hal = col.get('F', z) + col.get('Cl', z) + col.get('Br', z) + col.get('I', z)
    return m, tet, tri, hal, comp.get('H', 0)


def physical_signals(args):
    formula, adduct, prec, mzs, ints = args
    mzs = np.asarray(mzs, float); ints = np.asarray(ints, float)
    if len(mzs) == 0 or not formula or any(e not in MONO for e in parse_formula(formula)):
        return np.nan, np.nan, 0
    tot = ints.sum()
    above = ints[(mzs > prec + 0.5)].sum() / tot if tot > 0 else 0.0
    sel = mzs <= prec + 0.02
    mzs, ints = mzs[sel], ints[sel]
    if len(mzs) == 0 or ints.sum() <= 0:
        return np.nan, above, 0
    m, tet, tri, hal, hmax = heavy_grid(formula)
    sign = -1 if str(adduct).endswith('-') else 1
    extra_h = 1 if sign > 0 else 0
    ok = 0.0
    for mz, it in zip(mzs, ints):
        neutral = mz - sign * PROTON
        h = np.rint((neutral - m) / MONO['H'])
        err = np.abs(m + h * MONO['H'] - neutral)
        rdbe = tet - (h + hal) / 2 + tri / 2 + 1
        good = (h >= 0) & (h <= hmax + extra_h) & (err <= max(FRAG_DA, mz * FRAG_PPM * 1e-6)) & (rdbe >= -0.5)
        if good.any():
            ok += it
    return ok / ints.sum(), above, int(len(mzs))


def run_physical(df):
    args = list(zip(df.formula.fillna(''), df.adduct.astype(str), df.precursor_mz.astype(float),
                    df.ms2_mzs, df.ms2_normalized_intensities))
    order = np.argsort(df.formula.fillna('').values, kind='stable')     # same formula -> same worker cache
    with Pool(NCPU) as p:
        res = p.map(physical_signals, [args[i] for i in order], chunksize=200)
    out = np.empty((len(df), 3), float)
    out[order] = np.array(res, float)
    df['explained'], df['above_prec'], df['n_peaks'] = out[:, 0], out[:, 1], out[:, 2]
    return df


def ppm_error(df):
    shift = df.adduct.map(ADDUCT_SHIFT)
    neutral = df.precursor_mz - shift
    df['ppm'] = (neutral - df.exact_mass) / df.exact_mass * 1e6
    df['abs_ppm'] = df.ppm.abs().clip(upper=1e4)
    df['adduct_known'] = shift.notna().astype(int)
    return df


# %% [markdown]
# ## 4. Statistical signals: replicate consistency and cross-structure conflicts

# %%
def spec_vec(mzs, ints):
    if len(mzs) == 0:
        return {}
    b = np.rint(np.asarray(mzs, float) / BIN).astype(np.int64)
    w = np.sqrt(np.maximum(np.asarray(ints, float), 0))
    d = {}
    for k, v in zip(b, w):
        d[k] = d.get(k, 0.0) + v
    n = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return {k: v / n for k, v in d.items()}


def dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def replicate_consistency(df, vecs, key_col='inchikey14'):
    """Leave-one-out cosine of each spectrum to the mean of the other spectra with the same label."""
    loo = np.full(len(df), np.nan); gsize = np.zeros(len(df), int)
    for _, idx in df.groupby([key_col, 'adduct']).indices.items():
        gsize[idx] = len(idx)
        if len(idx) < 2:
            continue
        tot = {}
        for i in idx:
            for k, v in vecs[i].items():
                tot[k] = tot.get(k, 0.0) + v
        for i in idx:
            rest = {k: tot[k] - vecs[i].get(k, 0.0) for k in tot}
            n = math.sqrt(sum(v * v for v in rest.values()))
            loo[i] = dot(vecs[i], rest) / n if n > 0 else np.nan
    return loo, gsize


def cross_conflicts(df, vecs, max_bucket=60):
    """Max cosine to a spectrum at the same precursor (+-0.01) and adduct labelled with a DIFFERENT formula."""
    best = np.zeros(len(df))
    key = np.rint(df.precursor_mz.values / 0.01).astype(np.int64)
    frame = pd.DataFrame({'k': key, 'a': df.adduct.astype(str).values, 'f': df.formula.fillna('').values})
    src = df['row'].values                                   # injected copies share the row of their original
    buckets = {}
    for i, (k, a) in enumerate(zip(frame.k, frame.a)):
        for kk in (k - 1, k, k + 1):
            buckets.setdefault((kk, a), []).append(i)
    for (k, a), idx in buckets.items():
        if len(idx) < 2:
            continue
        idx = idx[:max_bucket]
        fs = frame.f.values[idx]
        if len(set(fs)) < 2:
            continue
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                if fs[x] == fs[y] or src[idx[x]] == src[idx[y]]:
                    continue
                c = dot(vecs[idx[x]], vecs[idx[y]])
                if c > best[idx[x]]: best[idx[x]] = c
                if c > best[idx[y]]: best[idx[y]] = c
    return best


# %% [markdown]
# ## 5. Self-supervised error injection

# %%
def inject_errors(df, chem, frac=CORRUPT_FRAC):
    """Copies of real spectra whose LABEL is replaced by a plausible wrong label."""
    pool = chem.reset_index()
    pool = pool[pool.charge == 0].sort_values('exact_mass').reset_index(drop=True)
    masses = pool.exact_mass.values
    n = int(len(df) * frac)
    base = df.sample(n * 3, random_state=SEED, replace=len(df) < n * 3).reset_index(drop=True)
    by_formula = pool.groupby('formula').normalized_smiles.apply(list).to_dict()
    rows = []
    for i, r in base.iterrows():
        kind = ['near_isobar', 'isomer_swap', 'adduct_mislabel'][i % 3]
        new = r.copy()
        if kind == 'near_isobar':          # different formula, |dm| < 0.05 Da (hard to see from mass alone)
            lo, hi = np.searchsorted(masses, [r.exact_mass - 0.05, r.exact_mass + 0.05])
            cand = pool.iloc[lo:hi]
            cand = cand[cand.formula != r.formula]
            if not len(cand):
                continue
            c = cand.sample(1, random_state=i).iloc[0]
            new['normalized_smiles'], new['formula'], new['exact_mass'] = c.normalized_smiles, c.formula, c.exact_mass
        elif kind == 'isomer_swap':        # same formula, different structure (invisible to mass and formula)
            sm = [s for s in by_formula.get(r.formula, []) if s != r.normalized_smiles]
            if not sm:
                continue
            new['normalized_smiles'] = sm[i % len(sm)]
        else:                               # wrong adduct written in the record
            alt = {'[M+H]+': '[M+Na]+', '[M+Na]+': '[M+H]+', '[M-H]-': '[M+Cl]-', '[M+NH4]+': '[M+H]+'}
            if r.adduct not in alt:
                continue
            new['adduct'] = alt[r.adduct]
        new['corrupt'] = kind
        rows.append(new)
        if len(rows) >= n:
            break
    out = pd.DataFrame(rows)
    # recompute the label-derived InChIKey-14 for swapped structures
    sw = out.corrupt.isin(['near_isobar', 'isomer_swap'])
    def ik(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m)[:14] if m is not None else 'X'
    out.loc[sw, 'inchikey14'] = out.loc[sw, 'normalized_smiles'].map(ik)
    out['spectrum_id'] = out['spectrum_id'].astype(str) + '_' + out['corrupt']
    print('injected errors:', out.corrupt.value_counts().to_dict())
    return out


# %% [markdown]
# ## 6. Run the audit

# %%
FEATS = ['abs_ppm', 'explained', 'above_prec', 'n_peaks', 'loo_cos', 'group_size', 'conflict_cos', 'adduct_known']


def featurise(all_df):
    vecs = [spec_vec(m, i) for m, i in zip(all_df.ms2_mzs, all_df.ms2_normalized_intensities)]
    t = time.time(); all_df = run_physical(all_df); print(f'physical signals {time.time()-t:.0f}s')
    all_df = ppm_error(all_df)
    t = time.time()
    loo, gs = replicate_consistency(all_df, vecs)
    all_df['loo_cos'], all_df['group_size'] = loo, gs
    all_df['conflict_cos'] = cross_conflicts(all_df, vecs)
    print(f'statistical signals {time.time()-t:.0f}s')
    return all_df


def main():
    t0 = time.time()
    path = find_train(); print('train:', path)
    df = load_sample(path)
    print('audit sample:', len(df), 'spectra,', df.inchikey14.nunique(), 'structures')
    chem = chem_table(df.normalized_smiles.dropna())
    df = df.join(chem, on='normalized_smiles')
    df = df[df.formula.notna()].reset_index(drop=True)
    df['corrupt'] = 'clean'
    bad = inject_errors(df, chem)
    all_df = pd.concat([df, bad], ignore_index=True)
    all_df = featurise(all_df)

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    y = (all_df.corrupt != 'clean').astype(int).values
    X = all_df[FEATS].values
    groups = all_df.inchikey14.astype(str).values
    oof = np.zeros(len(all_df))
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=SEED)
        clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    all_df['suspicion_oof'] = oof
    rep = {'overall_auc': float(roc_auc_score(y, oof))}
    clean = all_df.corrupt == 'clean'
    for kind in ['near_isobar', 'isomer_swap', 'adduct_mislabel']:
        m = clean | (all_df.corrupt == kind)
        if (all_df.corrupt == kind).sum() > 10:
            rep[f'auc_{kind}'] = float(roc_auc_score(y[m], oof[m]))
            for f, sgn in [('abs_ppm', 1), ('explained', -1), ('loo_cos', -1), ('conflict_cos', 1)]:
                v = all_df.loc[m, f].fillna(all_df[f].median()).values * sgn
                rep[f'auc_{kind}_{f}_alone'] = float(roc_auc_score(y[m], v))
    print(json.dumps(rep, indent=1))

    # final model on everything, scored on the REAL entries only (out-of-fold scores, no self-scoring)
    real = all_df[clean].copy()
    thr = np.quantile(oof[y == 1], 0.5)               # median score of a known injected error
    real['flag'] = real.suspicion_oof >= thr

    def reasons(r):
        out = []
        if r.adduct_known and r.abs_ppm > 20: out.append(f'precursor {r.ppm:+.0f} ppm from labelled structure')
        if r.explained == r.explained and r.explained < 0.5: out.append(f'only {r.explained:.0%} of fragment intensity explainable by {r.formula}')
        if r.above_prec > 0.05: out.append(f'{r.above_prec:.0%} intensity above precursor')
        if r.loo_cos == r.loo_cos and r.loo_cos < 0.5: out.append(f'cosine {r.loo_cos:.2f} to its own replicates')
        if r.conflict_cos > 0.9: out.append(f'near-identical ({r.conflict_cos:.2f}) to a spectrum labelled with another formula')
        return '; '.join(out) or 'combined weak evidence'
    sus = real.sort_values('suspicion_oof', ascending=False).head(500).copy()
    sus['reasons'] = sus.apply(reasons, axis=1)
    keep = ['spectrum_id', 'ingest_lib', 'inchikey14', 'normalized_smiles', 'formula', 'adduct', 'precursor_mz',
            'suspicion_oof', 'ppm', 'explained', 'above_prec', 'loo_cos', 'group_size', 'conflict_cos', 'reasons']
    sus[keep].to_csv(os.path.join(OUT, 'libaudit_suspects.csv'), index=False)
    summ = real.groupby('ingest_lib').agg(spectra=('flag', 'size'), flagged=('flag', 'mean'),
                                          median_ppm=('abs_ppm', 'median'), median_explained=('explained', 'median'),
                                          median_replicate_cos=('loo_cos', 'median')).sort_values('flagged', ascending=False)
    summ.to_csv(os.path.join(OUT, 'libaudit_library_summary.csv'))
    print(summ.round(3).to_string())
    print(sus[['ingest_lib', 'inchikey14', 'adduct', 'suspicion_oof', 'reasons']].head(25).to_string())
    with open(os.path.join(OUT, 'libaudit_report.json'), 'w') as fh:
        json.dump({**rep, 'n_real': int(clean.sum()), 'n_injected': int((~clean).sum()),
                   'flag_threshold': float(thr), 'flag_rate_real': float(real.flag.mean()),
                   'runtime_s': round(time.time() - t0)}, fh, indent=1)
    plots(all_df, real, summ)
    print(f'done in {time.time()-t0:.0f}s')
    return all_df, rep


def plots(all_df, real, summ):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except Exception:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    y = (all_df.corrupt != 'clean').astype(int)
    for kind, c in [('near_isobar', '#2a78d6'), ('isomer_swap', '#eb6834'), ('adduct_mislabel', '#1baf7a')]:
        m = (all_df.corrupt == 'clean') | (all_df.corrupt == kind)
        if (all_df.corrupt == kind).sum() > 10:
            fpr, tpr, _ = roc_curve(y[m], all_df.suspicion_oof[m]); ax[0].plot(fpr, tpr, label=kind, color=c)
    ax[0].plot([0, 1], [0, 1], ':', color='grey'); ax[0].set_title('Detection of injected label errors (OOF ROC)')
    ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate'); ax[0].legend()
    for kind, c in [('clean', '#52514e'), ('near_isobar', '#2a78d6'), ('isomer_swap', '#eb6834')]:
        v = all_df.loc[all_df.corrupt == kind, 'explained'].dropna()
        ax[1].hist(v, bins=40, alpha=.55, density=True, label=kind, color=c)
    ax[1].set_title('Fragment explainability by label type'); ax[1].set_xlabel('explained intensity fraction'); ax[1].legend()
    summ.flagged.plot.barh(ax=ax[2], color='#6250d6'); ax[2].set_title('Share of real spectra flagged, by source library')
    ax[2].set_xlabel('flag rate')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'libaudit_overview.png'), dpi=140); plt.show()


# %%
if __name__ == '__main__':
    ALL, REPORT = main()
