"""Build the report's accuracy curves and tables from runs/results.csv."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.ticker import PercentFormatter

from style import MODELS, NAMES, SHORT, GROUP, WIDTH, kw, apply, save

apply()
R = Path(__file__).resolve().parent
df = pd.read_csv(R.parent / 'runs/results.csv')
MODELS = [m for m in MODELS if m in set(df.model)]
KINDS = {'noise_snr_db': ('White noise', 'SNR (dB)', 'dB'), 'lowpass_hz': ('Low-pass filter', 'cutoff (kHz)', 'kHz'),
         'mp3_kbps': ('MP3 compression', 'bitrate (kbit/s)', 'kbps'), 'clip_of_peak': ('Clipping', 'fraction of peak', '')}
acc = {(r.model, r.degradation, r.level): r.acc for r in df.itertuples()}
cor = df[df.degradation != 'clean']


def lv(k, l): return f'{l / 1000:g}' if k == 'lowpass_hz' else f'{l:g}'


def figure(models, path):
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.9), sharey=True)
    for ax, (k, (title, xl, _)) in zip(axs.flat, KINDS.items()):
        levels = list(dict.fromkeys(df[df.degradation == k].level))
        for m in models:
            ax.plot(range(len(levels) + 1), [100 * acc[m, 'clean', 0]] + [100 * acc[m, k, l] for l in levels], **kw(m))
        ax.axvspan(-.4, .4, color='0.93', zorder=0)  # shade the clean reference point
        ax.set_xticks(range(len(levels) + 1), ['clean'] + [lv(k, l) for l in levels])
        ax.set_xlim(-.4, len(levels) + .3)
        ax.set_title(title, loc='left'); ax.set_xlabel(xl + r'  $\rightarrow$ more severe')
        ax.set_ylim(0, 100); ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for ax in axs[:, 0]: ax.set_ylabel('test accuracy')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, .08 if len(models) <= 3 else .13, 1, 1), h_pad=1.2)
    fig.legend(h, l, loc='lower center', ncol=3, handlelength=3, columnspacing=1.5)
    save(fig, R / path)


figure(['teacher', 'student_kd', 'student_kd_corrupt0.5'], 'fig_pre.pdf')
figure(['teacher', 'teacher_scratch', 'student_kd_scratch', 'student_kd_scratch_corrupt0.5'], 'fig_scr.pdf')
figure(['student_ce', 'student_ce_corrupt0.5', 'student_kd', 'student_kd_corrupt0.5', 'student_kd_scratch_corrupt0.5'], 'fig_ce.pdf')
figure(['teacher', 'student_kd', 'student_kd_corrupt0.5', 'teacher_ep15', 'student_kd_ep15', 'student_kd_corrupt0.5_ep15'], 'fig_epochs.pdf')

# ---------------------------------------------------------------- full table: every model and condition
groups = [('pre', 'Pretrained teacher and its students'), ('scr', 'Scratch teacher and its students'), ('ce', 'No teacher'),
          ('ep15', '15-epoch teacher (Exp.~4)')]
cols = [[m for m in MODELS if GROUP[m] == g] for g, _ in groups]
lines = [r'\begin{tabular}{ll' + '|'.join('r' * len(c) for c in cols) + '}', r'\toprule',
         ' & & ' + ' & '.join(rf'\multicolumn{{{len(c)}}}{{c}}{{{t}}}' for c, (_, t) in zip(cols, groups)) + r' \\']
pos, rule = 3, []
for c in cols: rule.append(rf'\cmidrule(lr){{{pos}-{pos + len(c) - 1}}}'); pos += len(c)
lines += [''.join(rule), 'Degradation & Level & ' + ' & '.join(SHORT[m] for c in cols for m in c) + r' \\', r'\midrule']
order = [m for c in cols for m in c]
for k, (title, _, unit) in [('clean', ('Clean', '', ''))] + list(KINDS.items()):
    for l in dict.fromkeys(df[df.degradation == k].level):
        vals = [acc[m, k, l] for m in order]; best = max(vals)
        cells = [(r'\textbf{%.1f}' if v == best else '%.1f') % (100 * v) for v in vals]
        lines.append(f'{title} & {"" if k == "clean" else (lv(k, l) + " " + unit).strip()} & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
lines.append(r'\multicolumn{2}{l}{Mean of 24 degraded sets} & ' + ' & '.join(f'{100 * cor[cor.model == m].acc.mean():.1f}' for m in order) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
(R / 'table_full.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- summary table
fam = cor.groupby(['model', 'degradation']).acc.mean()
map3 = df[df.degradation == 'clean'].set_index('model').map3
lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r'Model & Clean & Noise & Low-pass & MP3 & Clipping & Mean & MAP@3 \\']
for g, t in groups:
    lines += [r'\midrule', rf'\multicolumn{{8}}{{l}}{{\emph{{{t}}}}} \\']
    for m in [m for m in MODELS if GROUP[m] == g]:
        lines.append(f'\\quad {NAMES[m]} & {100 * acc[m, "clean", 0]:.1f} & ' + ' & '.join(f'{100 * fam[m, k]:.1f}' for k in KINDS)
                     + f' & {100 * cor[cor.model == m].acc.mean():.1f} & {100 * map3[m]:.1f}' + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
(R / 'table_summary.tex').write_text('\n'.join(lines) + '\n')
