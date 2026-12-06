"""Knowledge distillation on FSDKaggle2018 (DCASE 2018 Task 2).

CNN14 teacher (PANNs, AudioSet-pretrained) is fine-tuned on clean audio, a MobileNetV3 student is
trained from scratch on clean audio with the teacher's soft labels, and both are tested on clean and
degraded test audio (white noise, low-pass, MP3, clipping).
Files: config.py (paths), data.py (data + degradations), models.py, train.py, kd.py (command line + evaluation).

    python kd.py prep                      # unzip data, resample to 32 kHz, cache arrays
    python kd.py teacher                   # fine-tune CNN14            -> runs/teacher.pt
    python kd.py student                   # distil MobileNetV3          -> runs/student_kd.pt
    python kd.py student --alpha 0         # same student, labels only   -> runs/student_ce.pt
    python kd.py eval                      # clean + degraded test       -> runs/results.csv
    python kd.py teacher --scratch         # CNN14 without AudioSet pretraining -> runs/teacher_scratch.pt
    python kd.py student --scratch         # student distilled from the scratch teacher
    python kd.py student --corrupt 0.5     # teacher hears clean audio, student hears degraded audio half the time
Add --limit N to cap batches per epoch (timing pilot).
"""
import argparse

import numpy as np, pandas as pd

from config import RUNS, DEGRADATIONS, DEV
from data import prep, Clips, degrade
from models import Cnn14, Student, n_classes, load
from train import train, predict, metrics


def evaluate(a):
    (RUNS / 'eval').mkdir(exist_ok=True)  # one csv per model; models already evaluated are skipped
    models = {p.stem: load(Cnn14 if p.stem.startswith('teacher') else Student, p) for p in sorted(RUNS.glob('*.pt'))
              if not (RUNS / 'eval' / f'{p.stem}.csv').exists()}
    for k, m in models.items(): print(k, f'{sum(p.numel() for p in m.parameters()) / 1e6:.2f}M params')
    clips, y = Clips('test').full()
    conds = [('clean', 0)] + [(k, l) for k, ls in DEGRADATIONS.items() for l in ls]
    rows = []
    for kind, level in conds:
        xs = clips if kind == 'clean' else [degrade(x, kind, level, np.random.default_rng(i)) for i, x in enumerate(clips)]
        for name, m in models.items():
            rows.append({'model': name, 'degradation': kind, 'level': level, **metrics(predict(m, xs), y)}); print(rows[-1])
    for name, d in pd.DataFrame(rows, columns=['model', 'degradation', 'level', 'acc', 'map3']).groupby('model'):
        d.to_csv(RUNS / 'eval' / f'{name}.csv', index=False)
    df = pd.concat(pd.read_csv(f) for f in sorted((RUNS / 'eval').glob('*.csv'))); df.to_csv(RUNS / 'results.csv', index=False)
    print(df.pivot_table(index=['degradation', 'level'], columns='model', values='acc', sort=False).round(3).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['prep', 'teacher', 'student', 'eval'])
    p.add_argument('--epochs', type=int); p.add_argument('--lr', type=float); p.add_argument('--batch', type=int, default=32)
    p.add_argument('--alpha', type=float, default=0.5); p.add_argument('--T', type=float, default=4.0)
    p.add_argument('--scratch', action='store_true', help='teacher without AudioSet pretraining')
    p.add_argument('--corrupt', type=float, default=0, help='student: probability of degrading its input (teacher hears clean)')
    p.add_argument('--teacher', help='student: name of the teacher checkpoint in runs/ (default: teacher or teacher_scratch)')
    p.add_argument('--name', help='output name for the checkpoint, instead of the default')
    p.add_argument('--limit', type=int, default=0); p.add_argument('--workers', type=int, default=4); p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(); RUNS.mkdir(exist_ok=True)
    if a.cmd == 'prep': prep(a)
    elif a.cmd == 'teacher':
        a.epochs, a.lr = a.epochs or 60, a.lr or (1e-3 if a.scratch else 1e-4)
        m = Cnn14(n_classes()) if a.scratch else Cnn14(n_classes()).load_panns()
        train(m.to(DEV), RUNS / f'{a.name or "teacher" + "_scratch" * a.scratch}.pt', a)
    elif a.cmd == 'student':  # --scratch: distil from the scratch teacher
        a.epochs, a.lr = a.epochs or 60, a.lr or 2e-3
        name = f'student_{"kd" if a.alpha > 0 else "ce"}{"_scratch" * a.scratch}{f"_corrupt{a.corrupt:g}" if a.corrupt else ""}'
        train(Student(n_classes()).to(DEV), RUNS / f'{a.name or name}.pt', a,
              load(Cnn14, RUNS / f'{a.teacher or "teacher" + "_scratch" * a.scratch}.pt') if a.alpha > 0 else None)
    else: evaluate(a)
