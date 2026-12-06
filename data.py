"""FSDKaggle2018 preparation, loading and audio degradations."""
import io, zipfile

import lameenc, numpy as np, pandas as pd, soundfile as sf, torch, torchaudio
from sklearn.model_selection import train_test_split

from config import FSD, CACHE, SR, CROP


def prep(a):
    for z in sorted(FSD.glob('*.zip')):
        if not (FSD / z.stem).exists():
            print('unzip', z.name); zipfile.ZipFile(z).extractall(FSD)
    train = pd.read_csv(next(FSD.rglob('train_post_competition.csv')))
    test = pd.read_csv(next(FSD.rglob('test_post_competition_scoring_clips.csv')))
    classes = sorted(train.label.unique())
    tr, va = train_test_split(train, test_size=0.1, stratify=train.label, random_state=0)
    CACHE.mkdir(parents=True, exist_ok=True)
    resamplers = {}
    for name, df, folder in [('train', tr, 'audio_train'), ('val', va, 'audio_train'), ('test', test, 'audio_test')]:
        clips, labels = [], []
        for f, lab in zip(df.fname, df.label):
            x, sr = sf.read(FSD / f'FSDKaggle2018.{folder}' / f, dtype='float32', always_2d=True)
            r = resamplers.setdefault(sr, torchaudio.transforms.Resample(sr, SR))
            clips.append(r(torch.from_numpy(x.mean(1))).numpy().astype(np.float16)); labels.append(classes.index(lab))
        np.save(CACHE / f'{name}.npy', np.concatenate(clips))
        np.savez(CACHE / f'{name}.npz', off=np.cumsum([0] + [len(c) for c in clips]), y=np.array(labels), fname=df.fname.values)
        print(name, len(clips), 'clips', f'{sum(map(len, clips)) / SR / 3600:.1f} h')
    (CACHE / 'classes.txt').write_text('\n'.join(classes))


def fit(x, n, rng=None):  # crop (random if rng) or zero-pad to n samples
    if len(x) > n:
        s = rng.integers(len(x) - n + 1) if rng is not None else (len(x) - n) // 2
        return x[s:s + n]
    return np.pad(x, (0, n - len(x)))


class Clips(torch.utils.data.Dataset):
    def __init__(self, split, corrupt=0.):  # corrupt > 0: also return a randomly degraded copy for the student
        z = np.load(CACHE / f'{split}.npz'); self.off, self.y, self.split, self.audio = z['off'], z['y'], split, None
        self.corrupt = corrupt

    def __len__(self): return len(self.y)

    def __getitem__(self, i):
        if self.audio is None: self.audio = np.load(CACHE / f'{self.split}.npy', mmap_mode='r')
        rng = np.random.default_rng()
        x = fit(np.asarray(self.audio[self.off[i]:self.off[i + 1]], np.float32), CROP, rng)
        if not self.corrupt: return torch.from_numpy(x), self.y[i]
        xs = random_degrade(x, rng) if rng.random() < self.corrupt else x
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(xs, np.float32)), self.y[i]

    def full(self):  # whole clips, for evaluation
        a = np.load(CACHE / f'{self.split}.npy', mmap_mode='r')
        return [np.asarray(a[s:e], np.float32) for s, e in zip(self.off[:-1], self.off[1:])], torch.as_tensor(self.y)


def degrade(x, kind, level, rng):
    if kind == 'noise_snr_db':
        return x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt((x ** 2).mean() / 10 ** (level / 10))
    if kind == 'lowpass_hz':
        X = np.fft.rfft(x); X[np.fft.rfftfreq(len(x), 1 / SR) > level] = 0
        return np.fft.irfft(X, len(x)).astype(np.float32)
    if kind == 'clip_of_peak':
        t = level * np.abs(x).max(); return np.clip(x, -t, t)
    if kind == 'mp3_kbps':
        e = lameenc.Encoder(); e.set_bit_rate(level); e.set_in_sample_rate(SR); e.set_channels(1); e.set_quality(2)
        y, sr = sf.read(io.BytesIO(bytes(e.encode((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()) + e.flush())), dtype='float32')
        y = y.mean(1) if y.ndim > 1 else y
        if sr != SR: y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
        return fit(y, len(x))
    raise ValueError(kind)


def random_degrade(x, rng):  # training: one of the four degradations at a random strength
    k = rng.integers(4)
    if k == 0: return degrade(x, 'noise_snr_db', rng.uniform(0, 30), rng)
    if k == 1: return degrade(x, 'lowpass_hz', 1000 * 12 ** rng.uniform(), rng)  # 1-12 kHz
    if k == 2: return degrade(x, 'mp3_kbps', int(rng.choice([16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128])), rng)
    return degrade(x, 'clip_of_peak', 0.05 * 16 ** rng.uniform(), rng)  # 5-80% of the peak
