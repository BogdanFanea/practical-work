"""How soft are each teacher's targets? Teacher outputs on the clean training set (centre 5 s crop), at T=1 and T=4."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, torch

R = Path(__file__).resolve().parent; sys.path.insert(0, str(R.parent))
from config import RUNS, CROP, DEV
from data import Clips, fit
from models import Cnn14, load
import style  # noqa: E402
style.apply()

TEACHERS = {'teacher_ep15': 'Pretrained, 15 ep.', 'teacher': 'Pretrained, 60 ep.', 'teacher_scratch': 'Scratch, 60 ep.'}
cache = RUNS / 'soft.npz'
if not cache.exists():
    clips, y = Clips('train').full()
    x = torch.from_numpy(np.stack([fit(c, CROP) for c in clips]))
    out = {'y': y.numpy()}
    for t in TEACHERS:
        m = load(Cnn14, RUNS / f'{t}.pt').to(DEV).eval()
        with torch.no_grad(), torch.autocast('cuda'):
            out[t] = torch.cat([m(x[i:i + 64].to(DEV)).float().cpu() for i in range(0, len(x), 64)]).numpy()
        del m; torch.cuda.empty_cache()
    np.savez(cache, **out)
z = np.load(cache); y = z['y']


def stats(logits, T):
    p = torch.softmax(torch.from_numpy(logits) / T, 1).numpy()
    ent = -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])  # normalised entropy, 0 = one-hot, 1 = uniform
    true = p[np.arange(len(y)), y]
    return p, ent, true


rows = []
fig, axs = plt.subplots(1, 3, figsize=(style.WIDTH, 2.5))
for t, name in TEACHERS.items():
    lg = z[t]; acc = (lg.argmax(1) == y).mean()
    p1, e1, t1 = stats(lg, 1); p4, e4, t4 = stats(lg, 4)
    rows.append((name, acc, t1.mean(), e1.mean(), t4.mean(), 1 - t4.mean(), e4.mean()))
    axs[0].hist(p1.max(1), bins=40, range=(0, 1), histtype='step', lw=1.2, color=style.COL[t], label=name)
    axs[1].hist(e4, bins=40, range=(0, 1), histtype='step', lw=1.2, color=style.COL[t], label=name)
    axs[2].plot(np.arange(1, 11), np.sort(p4, 1)[:, ::-1][:, :10].mean(0), 'o-', ms=2.5, lw=1.2, color=style.COL[t], label=name)
axs[0].set(title='(a) Top-1 probability, $T=1$', xlabel='max. probability', ylabel='training clips', yscale='log')
axs[1].set(title='(b) Soft-label entropy, $T=4$', xlabel='normalised entropy', ylabel='training clips')
axs[2].set(title='(c) Mean sorted soft label, $T=4$', xlabel='rank', ylabel='probability', yscale='log')
for ax in axs: t = ax.get_title(); ax.set_title(''); ax.set_title(t, loc='left')
axs[2].set_xticks(range(1, 11)); axs[2].legend(fontsize=7); fig.tight_layout(); style.save(fig, R / 'fig_soft.pdf')

lines = [r'\begin{tabular}{lrrrrr}', r'\toprule',
         r' & Train & $T{=}1$ & \multicolumn{3}{c}{$T{=}4$} \\', r'\cmidrule(lr){3-3}\cmidrule(lr){4-6}',
         r'Teacher & acc.\ (\%) & $p_\mathrm{true}$ & $p_\mathrm{true}$ & Off-target & Entropy \\', r'\midrule']
for name, acc, t1, e1, t4, off, e4 in rows:
    lines.append(f'{name} & {100 * acc:.1f} & {t1:.3f} & {t4:.3f} & {off:.3f} & {e4:.3f}' + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
(R / 'table_soft.tex').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
