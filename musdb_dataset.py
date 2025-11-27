import os
import random
import torch
import torchaudio
import torchaudio.functional as F
from torch.utils.data import Dataset


def apply_silence_replacement(wav: torch.Tensor, p: float = 0.1) -> torch.Tensor:
    """
    Belirli bir oranda wave tensor’unu sessizlikle değiştirir.

    Args:
        wav (Tensor): [C, T] wave tensor.
        p (float): sessizlik oranı (örn. 0.1 = %10 sessizlik).

    Returns:
        Tensor: sessizlik augmentasyonu uygulanmış wave.
    """
    if random.random() < p:
        return torch.zeros_like(wav)
    return wav


class MUSDBDatasetFromIndex(Dataset):
    """
    SAD tabanlı index dosyasından segmentleri okuyan dataset sınıfı.
    Index formatı:
        mixture_path    start    end    target_source    track_id
    """

    def __init__(self,
                 index_file_path: str,
                 split: str = 'train',
                 sample_rate: int = 44100,
                 augment: bool = True,
                 steps_per_epoch: int = None,
                 silence_replace_p: float = 0.0):
        """
        Args:
            index_file_path (str): SAD ile oluşturulmuş index dosyası.
            split (str): 'train' veya 'validation'.
            sample_rate (int): hedef örnekleme oranı.
            augment (bool): augmentasyon uygulanacak mı?
            steps_per_epoch (int, optional): eğitim için kullanılacak segment sayısı.
            silence_replace_p (float): sessizlik augmentasyonu oranı.
        """
        super().__init__()
        self.index_file_path = index_file_path
        self.split = split
        self.sample_rate = sample_rate
        self.augment = augment
        self.silence_replace_p = silence_replace_p
        self.steps_per_epoch = steps_per_epoch

        # kaynak isimleri
        self.sources = ["vocals", "bass", "drums", "other"]

        # index dosyasını oku
        with open(index_file_path, "r") as f:
            self.lines = [line.strip().split("\t") for line in f if line.strip()]

        if not self.lines:
            raise RuntimeError(f"Index dosyası boş: {index_file_path}")

        print(f"[Dataset] {len(self.lines)} segment bulundu ({split}).")

    def __len__(self):
        if self.steps_per_epoch is not None and self.split == "train":
            return self.steps_per_epoch
        return len(self.lines)

    def _apply_augmentations(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Tek bir wave tensora augmentasyon uygular.

        Args:
            wav (Tensor): [C, T] stereo veya mono dalga.

        Returns:
            Tensor: augment edilmiş dalga.
        """
        original_len = wav.shape[-1]

        # 1. Gain
        if random.random() < 0.5:
            gain_db = random.uniform(-6, 6)
            wav = wav * (10 ** (gain_db / 20))

        # 2. Channel Flip
        if random.random() < 0.5 and wav.shape[0] == 2:
            wav = torch.flip(wav, dims=[0])

        # 3. Pitch Shift
        if random.random() < 0.5:
            shift_steps = random.uniform(-2, 2)  # yarım ton
            wav = F.pitch_shift(wav, self.sample_rate, n_steps=shift_steps)

        # 4. Time Stretch
        if random.random() < 0.5:
            rate = random.uniform(0.8, 1.2)
            stretched = F.speed(wav, self.sample_rate, factor=rate)[0]
            # yeniden uzunluk ayarlama
            if stretched.shape[-1] > original_len:
                start_idx = (stretched.shape[-1] - original_len) // 2
                wav = stretched[:, start_idx:start_idx + original_len]
            else:
                pad = original_len - stretched.shape[-1]
                wav = torch.nn.functional.pad(stretched, (pad // 2, pad - pad // 2))

        # 5. Silence Replacement
        wav = apply_silence_replacement(wav, p=self.silence_replace_p)

        return wav

    def __getitem__(self, idx):
        if self.steps_per_epoch is not None and self.split == "train":
            idx = random.randint(0, len(self.lines) - 1)

        mix_path, start, end, target_source, track_id = self.lines[idx]
        start, end = int(start), int(end)

        # mixture yükle
        mix_wav, sr = torchaudio.load(mix_path)
        if sr != self.sample_rate:
            mix_wav = torchaudio.functional.resample(mix_wav, sr, self.sample_rate)
        mix_seg = mix_wav[:, start:end]  # [C, T]

        # target yükle
        tr_dir = os.path.dirname(mix_path)
        cand = [
            os.path.join(tr_dir, f"{target_source}.wav"),
            os.path.join(tr_dir, f"{target_source}.stem.wav"),
            os.path.join(tr_dir, f"{target_source}.FLAC"),
        ]
        tgt_path = next((c for c in cand if os.path.exists(c)), None)
        if tgt_path is None:
            raise FileNotFoundError(f"[Dataset] Target bulunamadı: {target_source} in {tr_dir}")

        tgt_wav, sr_tgt = torchaudio.load(tgt_path)
        if sr_tgt != self.sample_rate:
            tgt_wav = torchaudio.functional.resample(tgt_wav, sr_tgt, self.sample_rate)
        tgt_seg = tgt_wav[:, start:end]

        # augmentasyon uygula (sadece training split’te)
        if self.augment and self.split == "train":
            mix_seg = self._apply_augmentations(mix_seg)
            tgt_seg = self._apply_augmentations(tgt_seg)

        # stereo → mono
        mix_seg = mix_seg.mean(dim=0, keepdim=True)  # [1, T]
        tgt_seg = tgt_seg.mean(dim=0, keepdim=True)  # [1, T]

        return {
            "mixture": mix_seg,
            "targets": tgt_seg,
            "source": target_source,
            "track_id": track_id
        }
