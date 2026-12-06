"""CNN14 teacher (PANNs layout), MobileNetV3 student and the shared log-mel front end."""
import torch, torch.nn as nn, torch.nn.functional as F, torchaudio, torchvision

from config import CACHE, CKPT, SR, DEV


class LogMel(nn.Module):  # PANNs front end: 32 kHz, 1024 FFT, hop 320, 64 mels 50-14000 Hz, dB
    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=320, f_min=50, f_max=14000,
                                                        n_mels=64, norm='slaney', mel_scale='slaney')
        self.bn0 = nn.BatchNorm2d(64)

    def forward(self, w):  # (B, samples) -> (B, 1, frames, 64), normalised per mel bin
        with torch.autocast('cuda', enabled=False):
            x = 10 * torch.log10(self.mel(w.float()).clamp_min(1e-10)).transpose(1, 2).unsqueeze(1)
        return self.bn0(x.transpose(1, 3)).transpose(1, 3)


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.conv2, self.bn2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)

    def forward(self, x, pool):
        return F.avg_pool2d(F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))), pool)


class Cnn14(nn.Module):  # layer names match the PANNs checkpoint
    def __init__(self, n):
        super().__init__()
        self.front = LogMel()
        self.blocks = nn.ModuleList(ConvBlock(i, o) for i, o in zip([1, 64, 128, 256, 512, 1024], [64, 128, 256, 512, 1024, 2048]))
        self.fc1, self.head = nn.Linear(2048, 2048), nn.Linear(2048, n)

    def forward(self, w):
        x = self.front(w)
        for k, b in enumerate(self.blocks): x = F.dropout(b(x, (2, 2) if k < 5 else (1, 1)), 0.2, self.training)
        x = x.mean(3); x = x.max(2)[0] + x.mean(2)
        return self.head(F.dropout(F.relu(self.fc1(F.dropout(x, 0.5, self.training))), 0.5, self.training))

    def load_panns(self):
        sd = torch.load(CKPT, map_location='cpu', weights_only=True)['model']
        ren = {}
        for k, v in sd.items():
            if k.startswith('conv_block'):
                n, rest = k[len('conv_block'):].split('.', 1); ren[f'blocks.{int(n) - 1}.{rest}'] = v
            elif k.startswith(('bn0.', 'fc1.')):
                ren[('front.' if k.startswith('bn0') else '') + k] = v
        missing, _ = self.load_state_dict(ren, strict=False)
        assert all(k.startswith(('head.', 'front.mel.')) for k in missing), missing
        return self


class Student(nn.Module):  # MobileNetV3-Small, 1 input channel, random init
    def __init__(self, n):
        super().__init__()
        self.front, self.net = LogMel(), torchvision.models.mobilenet_v3_small(num_classes=n)
        self.net.features[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)

    def forward(self, w): return self.net(self.front(w))


def n_classes(): return len((CACHE / 'classes.txt').read_text().split('\n'))


def load(cls, path):
    m = cls(n_classes()).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV, weights_only=True)); return m.eval()
