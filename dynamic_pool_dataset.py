# dynamic_pool_dataset.py (Hızlandırma İçin Gerekli Kısımlar Yorum Satırına Alındı)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import json
import os
import random
import torchaudio
import threading
import queue
from typing import List

class DynamicMixingDataset(Dataset):
    # __init__ ve _filler_thread_func metodları aynı kalacak
    def __init__(self,
                 data_root: str,
                 split: str,
                 target_source: str,
                 other_sources: List[str],
                 pool_size: int = 256,
                 train_seg_duration_seconds: float = 3.0,
                 sample_rate: int = 44100,
                 steps_per_epoch: int = 1000,
                 augment: bool = True):
        super().__init__()
        
        self.target_source = target_source
        self.all_sources = [target_source] + other_sources
        self.sample_rate = sample_rate
        self.steps_per_epoch = steps_per_epoch
        self.augment = augment
        self.train_seg_samples = int(train_seg_duration_seconds * sample_rate)
        
        self.pools = {source: queue.Queue(maxsize=pool_size) for source in self.all_sources}
        self.threads = []

        print(f"[{self.__class__.__name__}] Anlık karıştırma için hazırlanıyor. Hedef: '{target_source}'")

        for source in self.all_sources:
            metadata_path = os.path.join(data_root, split, source, 'metadata.json')
            if not os.path.exists(metadata_path):
                raise FileNotFoundError(
                    f"Metadata dosyası bulunamadı: {metadata_path}. "
                    "Lütfen precompute_segments.py betiğini tüm kaynaklar için çalıştırdığınızdan emin olun."
                )

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            thread = threading.Thread(
                target=self._filler_thread_func,
                args=(metadata, self.pools[source]),
                daemon=True
            )
            thread.start()
            self.threads.append(thread)
            print(f" -> '{source}' için veri havuzu doldurucu başlatıldı (Havuz boyutu: {pool_size}).")

    def _filler_thread_func(self, metadata, pool):
        while True:
            track_info = random.choice(metadata)
            try:
                segments_list = torch.load(track_info['precomputed_path'])
                random.shuffle(segments_list)
                for segment_info in segments_list:
                    pool.put(segment_info['tensor'].to(torch.float32))
            except (FileNotFoundError, RuntimeError):
                continue

    def __len__(self):
        return self.steps_per_epoch

    def __getitem__(self, idx):
        segments = {source: self.pools[source].get() for source in self.all_sources}
        min_len = min(s.shape[-1] for s in segments.values())
        train_len = min(min_len, self.train_seg_samples)

        processed_segments = {}
        for source, seg in segments.items():
            if seg.shape[-1] > train_len:
                start_idx = random.randint(0, seg.shape[-1] - train_len)
                processed_segments[source] = seg[start_idx : start_idx + train_len]
            else:
                processed_segments[source] = seg

        if self.augment:
            for source in self.all_sources:
                seg = processed_segments[source]
                
                # 1. Gain (Aktif)
                gain_db = random.uniform(-6, 6)
                seg = seg * (10 ** (gain_db / 20))

                # 2. Source dropout (Aktif)
                if source != self.target_source and random.random() < 0.25:
                    seg = torch.zeros_like(seg)
                
                # ✨ --- HIZLANDIRMA İÇİN DEVRE DIŞI BIRAKILDI --- ✨
                # # 3. Time stretch (DEVRE DIŞI)
                # if random.random() < 0.05:
                #     rate = random.uniform(0.95, 1.05)
                #     try:
                #         n_fft = 1024
                #         hop_length = n_fft // 4
                #         original_len = seg.shape[-1]
                        
                #         window = torch.hann_window(n_fft, device=seg.device)

                #         spec = torch.stft(seg, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
                #         stretched_spec = torchaudio.functional.phase_vocoder(
                #             spec, rate=rate, phase_advance=torch.linspace(0, torch.pi * hop_length, spec.shape[-2])
                #         )
                #         stretched_wav = torch.istft(stretched_spec, n_fft=n_fft, hop_length=hop_length, window=window, length=int(original_len * (1/rate)))

                #         if stretched_wav.shape[-1] > original_len:
                #             start = (stretched_wav.shape[-1] - original_len) // 2
                #             seg = stretched_wav[start : start + original_len]
                #         else:
                #             pad_len = original_len - stretched_wav.shape[-1]
                #             seg = F.pad(stretched_wav, (pad_len // 2, pad_len - (pad_len // 2)))
                #     except Exception:
                #         pass

                # # 4. Pitch shift (DEVRE DIŞI)
                # if random.random() < 0.05:
                #     n_steps = random.uniform(-1, 1)
                #     try:
                #         seg = torchaudio.functional.pitch_shift(seg.unsqueeze(0), self.sample_rate, n_steps=n_steps).squeeze(0)
                #     except Exception:
                #         pass
                
                processed_segments[source] = seg
        
        target_wav = processed_segments[self.target_source]
        mixture_wav = torch.stack(list(processed_segments.values())).sum(dim=0)

        max_val = max(torch.abs(mixture_wav).max(), torch.abs(target_wav).max(), 1e-8)
        mixture_wav /= max_val
        target_wav /= max_val
        
        return {
            "mixture": mixture_wav.unsqueeze(0),
            "targets": target_wav.unsqueeze(0)
        }