"""Model order, names, colours and plot style shared by all report figures and tables.

Order: each teacher followed by its students, then the labels-only (CE) students, then the 15-epoch teacher
(Experiment 4) and its students. Colour = which teacher (blue: pretrained, orange: scratch, grey/green: none,
purple: 15-epoch); line and marker = role (teacher, KD, KD + corrupt, CE, CE + corrupt).
"""
import os
from pathlib import Path
import matplotlib as mpl

MODELS = ['teacher', 'student_kd', 'student_kd_corrupt0.5',
          'teacher_scratch', 'student_kd_scratch', 'student_kd_scratch_corrupt0.5',
          'student_ce', 'student_ce_corrupt0.5',
          'teacher_ep15', 'student_kd_ep15', 'student_kd_corrupt0.5_ep15']
NAMES = {'teacher': 'Teacher (pretrained, 60 ep.)', 'student_kd': 'Student KD', 'student_kd_corrupt0.5': 'Student KD + corrupt',
         'teacher_scratch': 'Teacher (scratch)', 'student_kd_scratch': 'Student KD (scr.)',
         'student_kd_scratch_corrupt0.5': 'Student KD + corrupt (scr.)',
         'student_ce': 'Student CE', 'student_ce_corrupt0.5': 'Student CE + corrupt',
         'teacher_ep15': 'Teacher (pretrained, 15 ep.)', 'student_kd_ep15': 'Student KD (15-ep.)',
         'student_kd_corrupt0.5_ep15': 'Student KD + corrupt (15-ep.)'}
SHORT = {'teacher': 'T-pre', 'student_kd': 'S-KD', 'student_kd_corrupt0.5': 'S-KD+c',
         'teacher_scratch': 'T-scr', 'student_kd_scratch': 'S-KD', 'student_kd_scratch_corrupt0.5': 'S-KD+c',
         'student_ce': 'S-CE', 'student_ce_corrupt0.5': 'S-CE+c',
         'teacher_ep15': 'T-pre15', 'student_kd_ep15': 'S-KD', 'student_kd_corrupt0.5_ep15': 'S-KD+c'}
GROUP = {'teacher': 'pre', 'student_kd': 'pre', 'student_kd_corrupt0.5': 'pre',
         'teacher_scratch': 'scr', 'student_kd_scratch': 'scr', 'student_kd_scratch_corrupt0.5': 'scr',
         'student_ce': 'ce', 'student_ce_corrupt0.5': 'ce',
         'teacher_ep15': 'ep15', 'student_kd_ep15': 'ep15', 'student_kd_corrupt0.5_ep15': 'ep15'}
COL = {'teacher': '#1b4f9c', 'student_kd': '#3d8fd6', 'student_kd_corrupt0.5': '#7ab8ec',
       'teacher_scratch': '#b34700', 'student_kd_scratch': '#e8771e', 'student_kd_scratch_corrupt0.5': '#f5ad62',
       'student_ce': '#555555', 'student_ce_corrupt0.5': '#2e9e5b',
       'teacher_ep15': '#5b2c8f', 'student_kd_ep15': '#9364c9', 'student_kd_corrupt0.5_ep15': '#c29ce8'}


def role(m):
    if m.startswith('teacher'): return 'teacher'
    return ('ce' if '_ce' in m else 'kd') + ('c' if 'corrupt' in m else '')


ROLE = {'teacher': dict(ls='-', marker='o', lw=2.4), 'kd': dict(ls='--', marker='s', lw=1.8),
        'kdc': dict(ls='-', marker='^', lw=1.8), 'ce': dict(ls=':', marker='v', lw=1.8), 'cec': dict(ls='-.', marker='D', lw=1.8)}


def kw(m): return dict(color=COL[m], label=NAMES[m], ms=5, **ROLE[role(m)])


def apply():
    mpl.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
                         'legend.fontsize': 9, 'legend.frameon': False, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': .25, 'grid.linestyle': '-', 'axes.axisbelow': True,
                         'figure.dpi': 110, 'savefig.bbox': 'tight', 'savefig.pad_inches': .03,
                         'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def save(fig, path):
    """Save a figure as PDF; with PREVIEW=<dir> also save a PNG there for checking."""
    import matplotlib.pyplot as plt
    path = Path(path); fig.savefig(path)
    if os.environ.get('PREVIEW'): fig.savefig(Path(os.environ['PREVIEW']) / (path.stem + '.png'), dpi=110)
    plt.close(fig); print('wrote', path.name)
