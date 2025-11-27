# sad.py
import torch
import torchaudio
from typing import List, Tuple

@torch.no_grad()
def frame_rms_db(x: torch.Tensor, frame_length: int = 4096, hop_length: int = 2048, eps: float = 1e-9) -> torch.Tensor:
    """
    x: [T] mono waveform in [-1,1]
    returns db per frame: [F]
    """
    if x.dim() != 1:
        x = x.mean(dim=0)  # stereo -> mono
    x = x.unsqueeze(0).unsqueeze(0)  # [1,1,T]
    w = torch.hann_window(frame_length, periodic=True, device=x.device)
    # unfold framing
    frames = x.unfold(dimension=-1, size=frame_length, step=hop_length).squeeze(0).squeeze(0)  # [F, frame]
    if frames.numel() == 0:
        return torch.empty(0)
    frames = frames * w
    rms = torch.sqrt((frames ** 2).mean(dim=-1) + eps)  # [F]
    db = 20.0 * torch.log10(rms + eps)
    return db

def compute_activity_mask(
    wav: torch.Tensor,
    frame_length: int = 4096,
    hop_length: int = 2048,
    db_thresh: float = -50.0,
    min_run_frames: int = 2,
) -> torch.Tensor:
    """
    returns bool mask [F]: True = active
    """
    db = frame_rms_db(wav, frame_length, hop_length)
    if db.numel() == 0:
        return torch.zeros(0, dtype=torch.bool)
    mask = db >= db_thresh
    # kısa tekil aktiflikleri filtrele (min_run_frames)
    if mask.any():
        # run-length smoothing
        runs = []
        start = 0
        cur = mask[0].item()
        for i in range(1, mask.numel()):
            if mask[i].item() != cur:
                runs.append((cur, start, i))
                start = i
                cur = mask[i].item()
        runs.append((cur, start, mask.numel()))
        for val, s, e in runs:
            if val and (e - s) < min_run_frames:
                mask[s:e] = False
    return mask

def active_segments_from_track(
    target_path: str,
    seg_seconds: float = 8.0,
    sr: int = 44100,
    db_thresh: float = -50.0,
) -> List[Tuple[int, int]]:
    """
    target_path: hedef kaynak wav (MUSDB stem)
    returns list of (start_sample, end_sample) aktif segmentleri
    """
    wav, file_sr = torchaudio.load(target_path)
    if file_sr != sr:
        wav = torchaudio.functional.resample(wav, file_sr, sr)
    wav = wav.mean(dim=0)  # mono
    # activity mask (frame domain)
    frame_length = 4096
    hop_length = 2048
    mask = compute_activity_mask(wav, frame_length, hop_length, db_thresh=db_thresh)
    if mask.numel() == 0 or not mask.any():
        return []
    # mask -> sample ranges
    frame_starts = torch.arange(0, mask.numel()) * hop_length
    seg_len = int(seg_seconds * sr)
    out = []
    # kaydırarak 8s pencere; pencerenin %40'ı aktifse segmenti al
    step = seg_len // 2
    t = 0
    T = wav.numel()
    while t + seg_len <= T:
        # pencereye düşen frame indeksleri
        start_f = int((t) // hop_length)
        end_f = int((t + seg_len) // hop_length)
        end_f = min(end_f, mask.numel())
        if end_f > start_f:
            active_ratio = mask[start_f:end_f].float().mean().item()
            if active_ratio >= 0.40:
                out.append((t, t + seg_len))
        t += step
    return out
