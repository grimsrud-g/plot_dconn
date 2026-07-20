#!/usr/bin/env python3
"""
Compute and plot an 18×18 network-level connectivity matrix from z-scored dconn files.

For each network, samples up to N_SAMPLE vertices, reads their rows from the dconn,
and averages them into a seed vector. The matrix cell [i,j] is the mean z-scored FC
between network i and network j. Matrix is symmetrized.

Produces:
  - sub-s29_splithalf_{ses}_{task}_parcel_matrix.png   (one per condition)
  - sub-s29_splithalf_all_parcel_matrix.png            (2×2 combined)

Usage:
    python plot_dconn_parcel_matrix.py
"""

import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SUB       = 's29'
N_SAMPLE  = 100   # vertices sampled per network for seed vector
RNG_SEED  = 42

DCONN_ROOT = (
    '/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare'
    '/derivatives/analysis/temp_match_results_splithalf'
)
OUT_DIR = (
    '/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare'
    '/derivatives/analysis/plot_dconn_splithalf'
)
DLABEL_FNAME = (
    'sub-{sub}_ses-{ses}_task-{task}'
    '_ReproTM_template-ABCC2026-a3-9to16_refine-SCAN_minsize-30.dlabel.nii'
)
DCONN_FNAME = 'sub-{sub}_ses-{ses}_task-{task}_stat-zscored.dconn.nii'

CONDITIONS = [
    ('splithalf1', 'task', 'splithalf1 / task'),
    ('splithalf2', 'task', 'splithalf2 / task'),
    ('splithalf1', 'rest', 'splithalf1 / rest'),
    ('splithalf2', 'rest', 'splithalf2 / rest'),
]

# Suppress unlabeled networks in display
SKIP_LABELS = {'unlabelled4', 'unlabelled6', 'unlabelled17'}


def func_dir(sub, ses):
    return os.path.join(DCONN_ROOT, f'sub-{sub}', f'ses-{ses}', 'func')


def short_name(label):
    return (label
            .replace('_net', '')
            .replace('Default_Mode', 'DMN')
            .replace('Visual', 'Vis')
            .replace('Frontoparietal', 'FP')
            .replace('Dorsal_Attention', 'DAN')
            .replace('Ventral_Attention', 'VAN')
            .replace('Salience', 'Sal')
            .replace('Action-Mode', 'AMN')
            .replace('Sensorimotor_Dorsal', 'SMd')
            .replace('Sensorimotor_Lateral', 'SMl')
            .replace('Auditory', 'Aud')
            .replace('Temporal_Pole', 'Tpole')
            .replace('Medial_Temporal_Lobe', 'MTL')
            .replace('Parietal_Memory', 'PMN')
            .replace('Parietal_Occipital', 'PON')
            .replace('Somato-Cognitive-Action', 'SCAN'))


def build_parcel_matrix(sub, ses, task):
    fdir      = func_dir(sub, ses)
    dlabel_p  = os.path.join(fdir, DLABEL_FNAME.format(sub=sub, ses=ses, task=task))
    dconn_p   = os.path.join(fdir, DCONN_FNAME.format(sub=sub, ses=ses, task=task))

    # Load dlabel → vertex-to-label mapping
    dl_img    = nib.load(dlabel_p)
    label_ax  = dl_img.header.get_axis(0)
    label_meta = {k: name for k, (name, _) in label_ax.label[0].items()
                  if k != 0 and name not in SKIP_LABELS}
    data      = dl_img.get_fdata(dtype=np.float32)[0].astype(np.int32)

    # Ordered list of (label_id, short_name)
    network_ids   = sorted(label_meta)
    network_names = [short_name(label_meta[k]) for k in network_ids]

    rng = np.random.default_rng(RNG_SEED)
    dconn = nib.load(dconn_p)
    N     = len(network_ids)
    seed_vecs = np.full((N, dconn.shape[1]), np.nan)

    # For each network, sample vertices and average their dconn rows
    all_vert_idx = {}
    for i, kid in enumerate(network_ids):
        verts = np.where(data == kid)[0]
        if len(verts) == 0:
            continue
        sample = verts if len(verts) <= N_SAMPLE else rng.choice(verts, N_SAMPLE, replace=False)
        rows   = np.array([np.array(dconn.dataobj[int(v), :]) for v in sample])
        seed_vecs[i] = np.nanmean(rows, axis=0)
        all_vert_idx[i] = np.where(data == kid)[0]  # all verts for column averaging

    # Build N×N matrix: mat[i,j] = mean seed_vec_i at network j's greyordinates
    mat = np.full((N, N), np.nan)
    for i in range(N):
        if np.all(np.isnan(seed_vecs[i])):
            continue
        for j in range(N):
            vj = all_vert_idx.get(j)
            if vj is None or len(vj) == 0:
                continue
            mat[i, j] = np.nanmean(seed_vecs[i][vj])

    # Symmetrize
    mat = (mat + mat.T) / 2

    return mat, network_names


def plot_matrix(ax, mat, names, title, norm):
    im  = ax.imshow(mat, cmap='RdBu_r', norm=norm, aspect='auto', interpolation='nearest')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
    ticks = range(len(names))
    ax.set_xticks(ticks); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(names, fontsize=7)
    return im


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sub = SUB

    matrices, name_lists = {}, {}
    for ses, task, label in CONDITIONS:
        key = f'{ses}_{task}'
        print(f'  Building matrix: {label} ...')
        mat, names = build_parcel_matrix(sub, ses, task)
        matrices[key]   = mat
        name_lists[key] = names
        print(f'    → {mat.shape[0]}×{mat.shape[0]}, range {np.nanmin(mat):.2f}–{np.nanmax(mat):.2f}')

    # Shared colormap centred at 0
    all_vals = np.concatenate([m[~np.isnan(m)].ravel() for m in matrices.values()])
    vabs     = np.percentile(np.abs(all_vals), 95)
    norm     = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)

    # Individual per-condition figures
    for ses, task, label in CONDITIONS:
        key  = f'{ses}_{task}'
        names = name_lists[key]
        n    = len(names)
        fig, ax = plt.subplots(figsize=(0.55 * n + 2, 0.55 * n + 2))
        fig.patch.set_facecolor('white')
        im = plot_matrix(ax, matrices[key], names, f'sub-{sub}  |  {label}', norm)
        plt.colorbar(im, ax=ax, label='mean z-scored FC', shrink=0.8, pad=0.02)
        plt.tight_layout()
        out = os.path.join(OUT_DIR, f'sub-{sub}_splithalf_{key}_parcel_matrix.png')
        plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f'  saved → {out}')

    # Combined 2×2
    fig, axes = plt.subplots(2, 2, figsize=(22, 20))
    fig.patch.set_facecolor('white')
    fig.suptitle(f'sub-{sub}  |  parcellated connectivity (z-scored)', fontsize=14,
                 fontweight='bold', y=1.01)
    im = None
    for (ses, task, label), ax in zip(CONDITIONS, axes.flat):
        key   = f'{ses}_{task}'
        names = name_lists[key]
        im    = plot_matrix(ax, matrices[key], names, label, norm)
    if im is not None:
        plt.colorbar(im, ax=axes, label='mean z-scored FC', shrink=0.6, pad=0.02)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f'sub-{sub}_splithalf_all_parcel_matrix.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  saved → {out}')


if __name__ == '__main__':
    main()
