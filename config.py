"""Paths and constants shared by all scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FSD, CACHE, RUNS = ROOT / 'data/FSDKaggle2018', ROOT / 'data/cache', ROOT / 'runs'
CKPT = ROOT / 'data/panns/Cnn14_mAP=0.431.pth'
SR, CROP, DEV = 32000, 5 * 32000, 'cuda'
DEGRADATIONS = {'noise_snr_db': [30, 20, 10, 5, 0, -5], 'lowpass_hz': [12000, 8000, 4000, 2000, 1000, 500],
                'mp3_kbps': [128, 64, 48, 32, 24, 16], 'clip_of_peak': [0.8, 0.5, 0.3, 0.2, 0.1, 0.05]}
