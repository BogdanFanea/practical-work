"""Extra report figures: dataset, training curves, spectrograms, summary, per-class results.

Run from the project root: python report/analysis.py   (needs the GPU once, for per-class predictions)
"""
import re, sys
from pathlib import Path

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, torch

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent))
from config import FSD, CACHE, RUNS, SR  # noqa: E402
from data import Clips, degrade  # noqa: E402
from models import Cnn14, Student, LogMel, load  # noqa: E402
from train import predict  # noqa: E402

sys.path.insert(0, str(R))
import style  # noqa: E402
from style import MODELS, NAMES, GROUP, COL, WIDTH, kw  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
style.apply()
MODELS = [m for m in MODELS if (RUNS / 'eval' / f'{m}.csv').exists()]
classes = (CACHE / 'classes.txt').read_text().split('\n')
nice = [c.replace('_', ' ') for c in classes]


def save(fig, name): fig.tight_layout(); style.save(fig, R / name)


# ---------------------------------------------------------------- dataset
meta = next(FSD.rglob('train_post_competition.csv')).parent
tr = pd.read_csv(meta / 'train_post_competition.csv'); te = pd.read_csv(meta / 'test_post_competition_scoring_clips.csv')
dur = {s: np.diff(np.load(CACHE / f'{s}.npz')['off']) / SR for s in ('train', 'val', 'test')}
fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 4.6), gridspec_kw={'width_ratios': [1.3, 1]})
cnt = tr.groupby(['label', 'manually_verified']).size().unstack(fill_value=0).loc[lambda d: d.sum(1).sort_values().index]
a.barh([c.replace('_', ' ') for c in cnt.index], cnt[1], color='C0', label='manually verified')
a.barh([c.replace('_', ' ') for c in cnt.index], cnt[0], left=cnt[1], color='C0', alpha=.35, label='not verified')
a.set_xlabel('clips (train + validation)'); a.legend(loc='lower right'); a.tick_params(axis='y', labelsize=6)
a.set_title('(a) Clips per class', loc='left'); a.grid(axis='y', visible=False)
bins = np.logspace(np.log10(0.3), np.log10(30), 30)
b.hist(np.concatenate([dur['train'], dur['val']]), bins, histtype='step', lw=1.3, label='train + val', density=True)
b.hist(dur['test'], bins, histtype='step', lw=1.3, label='test', density=True)
b.axvline(5, color='k', ls='--', lw=1); b.text(5.3, b.get_ylim()[1] * .97, '5 s crop', va='top', fontsize=8)
b.set_xscale('log'); b.set_xticks([.3, .5, 1, 2, 5, 10, 30], ['0.3', '0.5', '1', '2', '5', '10', '30']); b.minorticks_off()
b.set_xlabel('clip duration (s, log scale)'); b.set_ylabel('density'); b.legend(loc='upper right', bbox_to_anchor=(1, .9)); b.set_title('(b) Clip durations', loc='left')
save(fig, 'fig_data.pdf')
print('durations: median train %.1f s, test %.1f s; share of train clips > 5 s: %.2f; verified share %.2f' % (
    np.median(dur['train']), np.median(dur['test']), (dur['train'] > 5).mean(), tr.manually_verified.mean()))

# ---------------------------------------------------------------- training curves
fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
for name in [m for m in MODELS if GROUP[m] != 'ep15']:  # the 15-epoch runs are compared in Experiment 4
    log = (RUNS / f'{name}.log').read_text()
    v = 100 * np.array([float(x) for x in re.findall(r'val_acc ([\d.]+)', log)])
    ax = axs[0] if name.startswith('teacher') else axs[1]
    k = kw(name); k.pop('marker'); k['lw'] = min(k['lw'], 1.3)
    if ax is axs[0]:  # teachers: raw curve
        ax.plot(range(1, len(v) + 1), v, **k)
    else:  # students: 5-epoch running mean, the raw curves overlap too much to read
        ax.plot(range(1, len(v) + 1), np.convolve(np.pad(v, 2, mode='edge'), np.ones(5) / 5, 'valid'), **k)
for ax, t in zip(axs, ['(a) Teachers', '(b) Students (5-epoch mean)']):
    ax.set_xlabel('epoch'); ax.set_title(t, loc='left'); ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(loc='lower right', fontsize=6.5)
axs[0].set_ylabel('validation accuracy (clean)'); axs[0].set_ylim(0, 100); axs[1].set_ylim(50, 85)
save(fig, 'fig_training.pdf')

# ---------------------------------------------------------------- spectrograms of one test clip
clips, y = Clips('test').full()
pick = next(i for i, x in enumerate(clips) if classes[y[i]] == 'Trumpet' and 3 * SR < len(x) < 5 * SR)
x = clips[pick]
views = [('clean', None, None), ('noise 10 dB SNR', 'noise_snr_db', 10), ('low-pass 2 kHz', 'lowpass_hz', 2000),
         ('MP3 24 kbps', 'mp3_kbps', 24), ('clipping at 10%', 'clip_of_peak', 0.1)]
mel = LogMel().mel
fig, axs = plt.subplots(1, 5, figsize=(WIDTH, 1.75), sharey=True)
top = 10 * torch.log10(mel(torch.from_numpy(x)).clamp_min(1e-10)).max().item()  # common colour scale
for ax, (t, k, l) in zip(axs, views):
    w = x if k is None else degrade(x, k, l, np.random.default_rng(pick))
    s = 10 * torch.log10(mel(torch.from_numpy(w)).clamp_min(1e-10)).numpy()
    ax.imshow(s, origin='lower', aspect='auto', vmin=top - 90, vmax=top, cmap='magma',
              extent=[0, len(w) / SR, 0, 64])
    ax.set_title(t, fontsize=8); ax.set_xlabel('time (s)'); ax.grid(False)
axs[0].set_ylabel('mel band')
save(fig, 'fig_spectrograms.pdf')
print('spectrogram clip:', classes[y[pick]], len(x) / SR, 's')

# ---------------------------------------------------------------- summary
df = pd.read_csv(RUNS / 'results.csv')
cor = df[df.degradation != 'clean']
clean = df[df.degradation == 'clean'].set_index('model').acc
fam = cor.groupby(['model', 'degradation']).acc.mean().unstack()[['noise_snr_db', 'lowpass_hz', 'mp3_kbps', 'clip_of_peak']]
order = MODELS
fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 6.6), gridspec_kw={'height_ratios': [1, 1]})
i = np.arange(len(order)); deg = {m: cor[cor.model == m].acc.mean() for m in order}
a.bar(i - .2, [100 * clean[m] for m in order], .4, label='clean', color='0.8')
a.bar(i + .2, [100 * deg[m] for m in order], .4, label='mean of 24 degraded sets', color=[COL[m] for m in order])
for j, m in enumerate(order):
    a.text(j - .2, 100 * clean[m] + 1, f'{100 * clean[m]:.0f}', ha='center', fontsize=5.5, color='0.35')
    a.text(j + .2, 100 * deg[m] + 1, f'{100 * deg[m]:.0f}', ha='center', fontsize=5.5)
def wrap(m): return NAMES[m].replace(' (', '\n(').replace(' + ', '\n+ ').replace(', ', ',\n')


a.set_xticks(i, [wrap(m) for m in order], fontsize=5.5)
for xv in [j - .5 for j in range(1, len(order)) if GROUP[order[j]] != GROUP[order[j - 1]]]: a.axvline(xv, color='0.5', lw=.8, ls='--')
a.grid(axis='x', visible=False)
a.set_ylabel('test accuracy'); a.set_ylim(0, 105); a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
a.legend(loc='lower right', ncol=2, bbox_to_anchor=(1, 1)); a.set_title('(a) Clean versus degraded accuracy', loc='left')
rel = fam.loc[order].div(clean[order], axis=0)
im = b.imshow(rel.values.T, cmap='RdYlGn', vmin=.2, vmax=1, aspect='auto')
for r in range(len(order)):
    for c in range(4): b.text(r, c, f'{100 * rel.values[r, c]:.0f}', ha='center', va='center', fontsize=7)
b.set_yticks(range(4), ['noise', 'low-pass', 'MP3', 'clipping']); b.grid(False)
b.set_xticks(range(len(order)), [wrap(m) for m in order], fontsize=5.5)
for xv in [j - .5 for j in range(1, len(order)) if GROUP[order[j]] != GROUP[order[j - 1]]]: b.axvline(xv, color='white', lw=2)
b.set_title('(b) Accuracy kept under each degradation, as % of the model\'s clean accuracy', loc='left')
fig.colorbar(im, ax=b, fraction=.025, pad=.01, format=PercentFormatter(1, decimals=0))
save(fig, 'fig_summary.pdf')

# ---------------------------------------------------------------- per-class accuracy and agreement (GPU)
cache = RUNS / 'preds.npz'
conds = [('clean', None, None), ('noise10', 'noise_snr_db', 10), ('lowpass2k', 'lowpass_hz', 2000)]
models = ['teacher', 'student_kd', 'student_ce_corrupt0.5', 'student_kd_corrupt0.5']
if cache.exists(): P = dict(np.load(cache))
else:
    P = {}
    for c, k, l in conds:
        xs = clips if k is None else [degrade(x, k, l, np.random.default_rng(i)) for i, x in enumerate(clips)]
        for m in models:
            P[f'{m}|{c}'] = predict(load(Cnn14 if m.startswith('teacher') else Student, RUNS / f'{m}.pt'), xs).numpy()
    np.savez(cache, **P)
yy = y.numpy()


# within-group comparisons need contrasting colours rather than the shades of one teacher's colour
CMP = {'teacher': '#1b4f9c', 'student_kd': '#b0b0b0', 'student_kd_corrupt0.5': '#d6604d', 'student_ce_corrupt0.5': '#2e9e5b'}


def per_class(m, c): hit = P[f'{m}|{c}'].argmax(1) == yy; return np.array([hit[yy == k].mean() for k in range(len(classes))])


fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 8.4), sharey=True)
gain = per_class('student_kd_corrupt0.5', 'noise10') - per_class('student_kd', 'noise10')
o = np.argsort(gain)
for ax, c, t in zip(axs, ['noise10', 'lowpass2k'], ['(a) White noise, 10 dB SNR', '(b) Low-pass, 2 kHz']):
    for j, m in enumerate(['teacher', 'student_kd', 'student_kd_corrupt0.5']):
        ax.barh(np.arange(len(classes)) + (j - 1) * .27, 100 * per_class(m, c)[o], .27, color=CMP[m], label=NAMES[m])
    ax.set_title(t, loc='left'); ax.set_xlabel('per-class test accuracy'); ax.set_xlim(0, 100); ax.grid(axis='y', visible=False)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
axs[0].set_yticks(range(len(classes)), [nice[k] for k in o], fontsize=6.5); axs[0].set_ylim(-.6, len(classes) - .4)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.025))
save(fig, 'fig_perclass.pdf')

print('agreement with the teacher (top-1), and accuracy:')
for c, *_ in conds:
    t = P[f'teacher|{c}'].argmax(1)
    print(c, {m: (round(float((P[f'{m}|{c}'].argmax(1) == t).mean()), 3), round(float((P[f'{m}|{c}'].argmax(1) == yy).mean()), 3)) for m in models})
g2 = per_class('student_kd_corrupt0.5', 'lowpass2k') - per_class('student_kd', 'lowpass2k')
for nm, g in [('noise10', gain), ('lowpass2k', g2)]:
    print(nm, 'largest gains:', [(nice[k], round(float(g[k]), 2)) for k in np.argsort(-g)[:5]],
          'smallest:', [(nice[k], round(float(g[k]), 2)) for k in np.argsort(g)[:5]])
for c in ['noise10', 'lowpass2k']:
    for m in ['teacher', 'student_kd', 'student_kd_corrupt0.5']:
        pc = per_class(m, c); print(c, m, 'worst:', [(nice[k], round(float(pc[k]), 2)) for k in np.argsort(pc)[:4]])

# ---------------------------------------------------------------- prediction collapse and over-confidence
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
fig, ax4 = plt.subplots(2, 2, figsize=(WIDTH, 5.2)); axs = [ax4[0, 0], ax4[0, 1], ax4[1, 0]]; leg = ax4[1, 1]; leg.axis('off')
for ax, c, t in zip(axs[:2], ['noise10', 'lowpass2k'], ['(a) Predicted classes, noise 10 dB', '(b) Predicted classes, low-pass 2 kHz']):
    shares = {m: np.bincount(P[f'{m}|{c}'].argmax(1), minlength=len(classes)) / len(yy) for m in ['teacher', 'student_kd', 'student_kd_corrupt0.5']}
    top = np.argsort(-shares['student_kd'])[:6]
    for j, (m, s_) in enumerate(shares.items()):
        ax.bar(np.arange(6) + (j - 1) * .27, 100 * s_[top], .27, color=CMP[m], label=NAMES[m])
    ax.plot(np.arange(6), 100 * (np.bincount(yy, minlength=len(classes)) / len(yy))[top], 'k_', ms=10, mew=1.5, label='true share of the class')
    ax.set_xticks(range(6), [nice[k] for k in top], rotation=30, ha='right', fontsize=7)
    ax.yaxis.set_major_locator(MultipleLocator(5)); ax.yaxis.set_major_formatter(PercentFormatter(decimals=0)); ax.grid(axis='x', visible=False)
    ax.set_title(t, loc='left')
axs[0].set_ylabel('share of test predictions')
ax = axs[2]
for m in models:
    for c, mk in zip(['clean', 'noise10', 'lowpass2k'], 'os^'):
        p_ = P[f'{m}|{c}']; ax.plot(100 * (p_.argmax(1) == yy).mean(), 100 * p_.max(1).mean(), mk, color=CMP[m], ms=5.5, mec='white', mew=.5)
ax.plot([0, 100], [0, 100], 'k--', lw=.8); ax.set_xlim(20, 100); ax.set_ylim(20, 100)
ax.text(64, 56, 'perfectly calibrated', rotation=45, fontsize=7, color='0.4', ha='center', va='center')
ax.text(40, 99, 'over-confident', fontsize=7, color='0.4', va='top')
for f in (ax.xaxis, ax.yaxis): f.set_major_formatter(PercentFormatter(decimals=0))
ax.set_xlabel('test accuracy'); ax.set_ylabel('mean confidence'); ax.set_title('(c) Confidence versus accuracy', loc='left')
h, l = axs[0].get_legend_handles_labels()
l1 = leg.legend(h, l, loc='upper left', bbox_to_anchor=(0, 1.02), title='(a, b)', alignment='left', fontsize=7.5)
leg.add_artist(l1)
leg.legend([Line2D([], [], color=CMP[m], marker='o', ls='') for m in models] + [Line2D([], [], color='k', marker=mk, ls='') for mk in 'os^'],
           [NAMES[m] for m in models] + ['clean', 'noise 10 dB', 'low-pass 2 kHz'], loc='upper left', bbox_to_anchor=(0, .5), title='(c)', alignment='left', fontsize=7.5, ncol=2)
save(fig, 'fig_collapse.pdf')
