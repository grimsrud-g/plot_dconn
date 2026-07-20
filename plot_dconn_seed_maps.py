#!/usr/bin/env python3
"""
Plot network seed connectivity maps from z-scored dconn files (sub-s29).

For each network, samples up to N_SAMPLE vertices and averages their dconn rows
into a single seed connectivity map, then renders it on the fsLR 32k inflated surface
using a diverging RdBu_r colormap.

Produces per-condition figures (rows = networks, columns = 4 surface views):
  - sub-s29_splithalf_{ses}_{task}_seed_maps.png

Usage:
    python plot_dconn_seed_maps.py
"""

import io, os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.collections import PolyCollection
from PIL import Image

SUB      = 's29'
N_SAMPLE = 100
RNG_SEED = 42
SSAA     = 4   # lower than dlabel plots — continuous maps need less AA

XCPD = (
    '/oak/stanford/groups/russpold/users/grimsrud/projects/pfm_compare'
    '/derivatives/xcpd_26.0.2'
)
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
DCONN_FNAME  = 'sub-{sub}_ses-{ses}_task-{task}_stat-zscored.dconn.nii'

CONDITIONS = [
    ('splithalf1', 'task', 'splithalf1 / task'),
    ('splithalf2', 'task', 'splithalf2 / task'),
    ('splithalf1', 'rest', 'splithalf1 / rest'),
    ('splithalf2', 'rest', 'splithalf2 / rest'),
]

SKIP_LABELS = {'unlabelled4', 'unlabelled6', 'unlabelled17'}

STRUCT = {
    'L': 'CIFTI_STRUCTURE_CORTEX_LEFT',
    'R': 'CIFTI_STRUCTURE_CORTEX_RIGHT',
}
N_VERTS  = 32492
BG_COLOR = np.array([0.78, 0.78, 0.78, 1.0])

PANELS = [
    ('L', 'lateral', 'LH lateral'),
    ('L', 'medial',  'LH medial'),
    ('R', 'lateral', 'RH lateral'),
    ('R', 'medial',  'RH medial'),
]
VIEW_DIR = {
    ('L', 'lateral'): np.array([ 1.,  0.,  0.]),
    ('L', 'medial'):  np.array([-1.,  0.,  0.]),
    ('R', 'lateral'): np.array([-1.,  0.,  0.]),
    ('R', 'medial'):  np.array([ 1.,  0.,  0.]),
}
FLIP_Y = {
    ('L', 'lateral'): False,
    ('L', 'medial'):  True,
    ('R', 'lateral'): True,
    ('R', 'medial'):  False,
}

FS_TITLE   = 14
FS_COL_HDR = 9
FS_ROW_LBL = 9


def surf_path(sub, hemi):
    return (
        f'{XCPD}/sub-{sub}/anat/'
        f'sub-{sub}_hemi-{hemi}_space-fsLR_den-32k_desc-hcp_inflated.surf.gii'
    )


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


def extract_cortex_values(seed_vec, dconn_img, hemi):
    """Map the 91k seed vector onto 32k cortical vertices for one hemisphere."""
    brain_ax = dconn_img.header.get_axis(1)
    values   = np.full(N_VERTS, np.nan)
    for name, slc, model in brain_ax.iter_structures():
        if name == STRUCT[hemi]:
            values[model.vertex] = seed_vec[slc]
            break
    return values


def draw_panel_continuous(ax, sub, hemi, view, values, norm, cmap):
    coords, faces = nib.load(surf_path(sub, hemi)).agg_data()

    # Per-face mean value (NaN → BG)
    face_vals = np.nanmean(values[faces], axis=1)

    def val_to_rgba(v):
        if np.isnan(v):
            return BG_COLOR
        return np.array(cmap(norm(v)))

    face_rgba = np.array([val_to_rgba(v) for v in face_vals])

    # Backface culling
    v0, v1, v2  = coords[faces[:, 0]], coords[faces[:, 1]], coords[faces[:, 2]]
    normals     = np.cross(v1 - v0, v2 - v0)
    vdir        = VIEW_DIR[(hemi, view)]
    visible     = (normals @ vdir) < 0
    faces_vis   = faces[visible]
    face_rgba_v = face_rgba[visible]
    normals_vis = normals[visible]

    # Lambertian shading
    light      = vdir + np.array([0., 0., 0.5])
    light     /= np.linalg.norm(light)
    norms_unit = normals_vis / (np.linalg.norm(normals_vis, axis=1, keepdims=True) + 1e-9)
    diffuse    = np.clip(-(norms_unit @ light), 0, 1)
    shading    = 0.4 + 0.6 * diffuse
    shaded     = face_rgba_v.copy()
    shaded[:, :3] *= shading[:, np.newaxis]
    shaded     = np.clip(shaded, 0, 1)

    # Painter's sort
    depth     = coords[faces_vis].mean(axis=1)[:, 0]
    sort_desc = vdir[0] > 0
    order     = np.argsort(-depth) if sort_desc else np.argsort(depth)

    flip_y = FLIP_Y[(hemi, view)]
    tris   = coords[faces_vis[order]][:, :, 1:].copy()
    if flip_y:
        tris[:, :, 0] *= -1

    ax.add_collection(PolyCollection(
        tris, facecolors=shaded[order],
        edgecolors='none', linewidths=0,
        antialiaseds=False, rasterized=True,
    ))
    ax.autoscale()
    ax.set_aspect('equal')
    ax.axis('off')


def _save_ssaa(fig, path):
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150 * SSAA, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    Image.MAX_IMAGE_PIXELS = None
    hi = Image.open(buf)
    lo = hi.resize((hi.width // SSAA, hi.height // SSAA), Image.LANCZOS)
    lo.save(path)
    print(f'  saved → {path}')


def compute_seed_vectors(sub, ses, task):
    """Return list of (network_name, seed_vec_91k) for each network."""
    fdir     = os.path.join(DCONN_ROOT, f'sub-{sub}', f'ses-{ses}', 'func')
    dlabel_p = os.path.join(fdir, DLABEL_FNAME.format(sub=sub, ses=ses, task=task))
    dconn_p  = os.path.join(fdir, DCONN_FNAME.format(sub=sub, ses=ses, task=task))

    dl_img   = nib.load(dlabel_p)
    label_ax = dl_img.header.get_axis(0)
    label_meta = {k: name for k, (name, _) in label_ax.label[0].items()
                  if k != 0 and name not in SKIP_LABELS}
    data     = dl_img.get_fdata(dtype=np.float32)[0].astype(np.int32)

    rng   = np.random.default_rng(RNG_SEED)
    dconn = nib.load(dconn_p)

    results = []
    for kid in sorted(label_meta):
        name  = short_name(label_meta[kid])
        verts = np.where(data == kid)[0]
        if len(verts) == 0:
            continue
        sample = verts if len(verts) <= N_SAMPLE else rng.choice(verts, N_SAMPLE, replace=False)
        rows   = np.array([np.array(dconn.dataobj[int(v), :]) for v in sample])
        seed   = np.nanmean(rows, axis=0)
        results.append((name, seed, dconn))

    return results, dconn


def plot_condition(sub, ses, task, label):
    print(f'  Computing seed vectors: {label} ...')
    results, dconn_img = compute_seed_vectors(sub, ses, task)

    # Shared colormap: symmetric around 0, using 95th percentile of all seed values
    all_vals = np.concatenate([s[~np.isnan(s)] for _, s, _ in results])
    vabs     = np.percentile(np.abs(all_vals), 95)
    norm     = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
    cmap     = cm.RdBu_r

    n_nets = len(results)
    col_titles = ['LH lateral', 'LH medial', 'RH lateral', 'RH medial']

    fig, axes = plt.subplots(n_nets, 4, figsize=(18, 4.0 * n_nets))
    fig.patch.set_facecolor('white')
    fig.suptitle(f'sub-{sub}  |  seed connectivity  |  {label}',
                 fontsize=FS_TITLE, fontweight='bold', y=1.01)

    if n_nets == 1:
        axes = axes[np.newaxis, :]

    for row, (net_name, seed_vec, _) in enumerate(results):
        print(f'    rendering {net_name} ...')
        for col, (ax, (hemi, view, _)) in enumerate(zip(axes[row], PANELS)):
            vals = extract_cortex_values(seed_vec, dconn_img, hemi)
            draw_panel_continuous(ax, sub, hemi, view, vals, norm, cmap)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=FS_COL_HDR, pad=4, fontweight='bold')

    plt.tight_layout(rect=[0.07, 0, 0.96, 0.99])

    # Row labels
    for row, (net_name, _, _) in enumerate(results):
        ax0      = axes[row][0]
        bbox     = ax0.get_position()
        row_mid  = (bbox.y0 + bbox.y1) / 2
        fig.text(0.01, row_mid, net_name, fontsize=FS_ROW_LBL, fontweight='bold',
                 va='center', ha='left', rotation=90)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=axes[:, -1], label='mean z-scored FC', shrink=0.8, pad=0.02)

    key     = f'{ses}_{task}'
    out_png = os.path.join(OUT_DIR, f'sub-{sub}_splithalf_{key}_seed_maps.png')
    _save_ssaa(fig, out_png)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sub = SUB
    for ses, task, label in CONDITIONS:
        plot_condition(sub, ses, task, label)


if __name__ == '__main__':
    main()
