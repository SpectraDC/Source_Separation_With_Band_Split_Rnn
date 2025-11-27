# band_utils.py (Vokal Şeması Eklendi)

import torch
import typing as tp

def get_fftfreq(sr: int = 44100, n_fft: int = 2048) -> torch.Tensor:
    """
    Torch ile librosa.fft_frequencies fonksiyonunu taklit eder.
    """
    out = sr * torch.fft.fftfreq(n_fft)[:n_fft // 2 + 1]
    out[-1] = sr // 2
    return out

def get_subband_indices(
        freqs: torch.Tensor,
        splits: tp.List[tp.Tuple[int, int]],
) -> tp.List[tp.Tuple[int, int]]:
    """
    Verilen frekans kesim noktalarına göre alt bantların FFT bin indekslerini hesaplar.
    splits: [(end_freq, step), ...]
    """
    indices = []
    start_freq, start_index = 0, 0
    for end_freq, step in splits:
        bands = torch.arange(start_freq + step, end_freq + step, step)
        start_freq = end_freq
        for band in bands:
            end_index = freqs[freqs < band].shape[0]
            if end_index > start_index:
                indices.append((start_index, end_index))
            start_index = end_index

    # Spektrumun geri kalanını son bant olarak ekle
    if freqs.shape[0] > start_index:
        indices.append((start_index, freqs.shape[0]))

    return indices

def freq2bands(
        bandsplits: tp.List[tp.Tuple[int, int]],
        sr: int = 44100,
        n_fft: int = 2048
) -> tp.List[tp.Tuple[int, int]]:
    """
    Verilen kesim noktalarına göre bantların başlangıç ve bitiş FFT indekslerini döndürür.
    """
    freqs = get_fftfreq(sr=sr, n_fft=n_fft)
    band_indices = get_subband_indices(freqs, bandsplits)
    return band_indices


# ================= PRESET ŞEMALAR =================

def bsrnn_band_splits(sr: int = 44100):
    """
    BSRNN makalesine benzer genel amaçlı band şeması.
    Daha düşük frekanslarda ince, yükseklerde geniş bantlar.
    """
    return [
        (250, 25),     # 0–250 Hz
        (1000, 100),   # 250–1k
        (4000, 500),   # 1k–4k
        (8000, 500),   # 4k–8k
        (sr // 2, 1000)  # 8k–22k
    ]

# --- YENİ EKLENEN BÖLÜM: Vokal İçin Optimize Edilmiş Şema ---
def vocal_v7_band_splits(sr: int = 44100):
    """
    BSRNN makalesinde (Bölüm V-A, "V7") vokaller için en iyi sonucu
    verdiği belirtilen, düşük frekanslarda çok daha hassas olan bant şeması.
    """
    return [
        (1000, 100),      # 0 - 1 kHz arası, her 100 Hz'de bir
        (4000, 250),      # 1 kHz - 4 kHz arası, her 250 Hz'de bir
        (8000, 500),      # 4 kHz - 8 kHz arası, her 500 Hz'de bir
        (16000, 1000),    # 8 kHz - 16 kHz arası, her 1 kHz'de bir
        (20000, 2000),    # 16 kHz - 20 kHz arası, her 2 kHz'de bir
        (sr // 2, 2100)   # Geri kalanı (kabaca)
    ]
# --- YENİ EKLENEN BÖLÜM BİTTİ ---


def uniform_band_splits(sr: int = 44100, step: int = 200):
    """
    Uniform sabit bant genişliği şeması.
    step: her bandın genişliği (Hz)
    """
    return [(sr // 2, step)]