# Audio knowledge distillation under degraded audio

A CNN14 teacher (PANNs, AudioSet-pretrained) is fine-tuned on FSDKaggle2018 (DCASE 2018 Task 2, 41 classes).
A MobileNetV3-Small student is trained from scratch, with and without the teacher's soft labels, on clean audio
or with randomly degraded input (corruption-aware distillation: the teacher hears the clean clip). A second CNN14 is
trained from scratch, and a 15-epoch teacher is compared with a 60-epoch one. Each model is tested on clean audio and on
degraded test audio:

| Degradation | Levels (mild to severe) |
|---|---|
| White noise | SNR 30, 20, 10, 5, 0, -5 dB |
| Low-pass | 12, 8, 4, 2, 1, 0.5 kHz cutoff |
| MP3 | 128, 64, 48, 32, 24, 16 kbps |
| Clipping | at 80%, 50%, 30%, 20%, 10%, 5% of the clip's peak |

## Setup

PyTorch with CUDA, plus `pip install -r requirements.txt`. The experiments were run on a single NVIDIA RTX 3080 (10 GB);
training and evaluating all eleven models takes about four hours. The report is built with [Tectonic](https://tectonic-typesetting.github.io): `tectonic report/report.tex`.

Data (official Zenodo releases, kept as released under `data/`):
- `data/FSDKaggle2018/`: the four zips from https://zenodo.org/records/2552860
- `data/panns/Cnn14_mAP=0.431.pth` from https://zenodo.org/records/3987831

## Run

```
python kd.py prep                # unzip, resample to 32 kHz, 10% stratified validation split
python kd.py teacher             # pretrained CNN14, 60 epochs: runs/teacher.pt
python kd.py student             # KD student (alpha 0.5, T 4): runs/student_kd.pt
python kd.py student --alpha 0   # labels-only student: runs/student_ce.pt
python kd.py teacher --scratch   # CNN14 without AudioSet pretraining: runs/teacher_scratch.pt
python kd.py student --scratch   # student distilled from the scratch teacher
python kd.py student --corrupt 0.5            # corruption-aware KD: teacher hears clean audio, student hears a random degradation half the time
python kd.py student --scratch --corrupt 0.5  # the same from the scratch teacher
python kd.py student --alpha 0 --corrupt 0.5  # same corruptions, labels only (augmentation control)
python kd.py teacher --epochs 15 --name teacher_ep15                 # shorter-trained teacher (soft-label experiment)
python kd.py student --teacher teacher_ep15 --name student_kd_ep15  # its KD student
python kd.py student --teacher teacher_ep15 --corrupt 0.5 --name student_kd_corrupt0.5_ep15  # its corruption-aware student
python kd.py eval                # runs/results.csv (accuracy and MAP@3); models already evaluated are skipped
python report/make_figures.py    # accuracy curves and tables for report/report.tex
python report/analysis.py        # data, training, spectrogram, summary and error-analysis figures
python report/softlabels.py      # how soft each teacher's labels are on the training set
```

The training corruption (`--corrupt p`) picks one of white noise (0-30 dB SNR), low-pass (1-12 kHz), MP3 (16-128 kbps) or clipping (5-80% of the peak) at a random strength, independently of the test levels.

Report: [report/report.pdf](report/report.pdf).

Code: `config.py` (paths, constants), `data.py` (data preparation, degradations), `models.py` (CNN14, MobileNetV3, log-mel front end), `train.py` (training loop, KD loss), `kd.py` (command line, evaluation). The report is in `report/`.

Training uses random 5 s crops.
Evaluation runs on whole clips. The checkpoint with the best validation accuracy is kept.
