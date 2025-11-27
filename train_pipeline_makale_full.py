import os
import json
import random
import shutil
import argparse
from datetime import datetime
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import museval

# --- Gerekli Yerel Modüller ---
from models import BandSplitBSRNN
from band_utils import freq2bands, bsrnn_band_splits, vocal_v7_band_splits
from predict_overlap import predict_full_track_overlap
from dynamic_pool_dataset import DynamicMixingDataset
from logging_utils import plot_spectrogram_to_image
from ema import EMA

def set_seed(seed=42):
    """Tekrarlanabilir sonuçlar için seed ayarlar."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def multi_resolution_stft_loss(y_true, y_pred, fft_sizes=[1024, 2048, 512], hop_sizes=[120, 240, 50], win_lengths=[600, 1200, 240]):
    """Farklı çözünürlüklerde STFT kaybı hesaplayarak daha sağlam bir metrik sunar."""
    loss = 0.0
    y_true_squeezed = y_true.squeeze(1)
    y_pred_squeezed = y_pred.squeeze(1)
    for fft_size, hop_size, win_length in zip(fft_sizes, hop_sizes, win_lengths):
        window = torch.hann_window(win_length, device=y_true.device)
        stft_true = torch.stft(y_true_squeezed, n_fft=fft_size, hop_length=hop_size, win_length=win_length, window=window, return_complex=True)
        stft_pred = torch.stft(y_pred_squeezed, n_fft=fft_size, hop_length=hop_size, win_length=win_length, window=window, return_complex=True)
        loss += F.l1_loss(torch.abs(stft_true), torch.abs(stft_pred))
    return loss / len(fft_sizes)

def weighted_separation_loss(y_true, y_pred, alpha=1.0, beta=1.0):
    """Zaman domeni ve çok-çözünürlüklü STFT kayıplarını birleştiren ağırlıklı kayıp."""
    time_loss = F.l1_loss(y_pred, y_true)
    mr_stft_loss = multi_resolution_stft_loss(y_true, y_pred)
    total_loss = alpha * time_loss + beta * mr_stft_loss
    return total_loss, {"time_loss": time_loss.item(), "mr_stft_loss": mr_stft_loss.item()}

def get_config(target_source: str, band_scheme: str) -> Dict[str, Any]:
    """Checkpoint ile uyumlu ve makalelere sadık hiperparametre seti."""
    SAMPLE_RATE, N_FFT, HOP_LENGTH = 44100, 2048, 512

    if band_scheme == 'vocal_v7' and target_source == 'vocals':
        splits = vocal_v7_band_splits(SAMPLE_RATE)
    else:
        splits = bsrnn_band_splits(SAMPLE_RATE)

    return {
        "audio": {"n_fft": N_FFT, "hop_length": HOP_LENGTH, "sample_rate": SAMPLE_RATE},
        "model": {
            "band_bins_dict": {target_source: freq2bands(splits, n_fft=N_FFT, sr=SAMPLE_RATE)},
            "n_fft": N_FFT,
            # ✨ Checkpoint ile uyumlu olması için orijinal (büyük) model ayarları
            "feature_dim": 192,
            "hidden_dim": 384,
            "num_layers": 12
        },
        # ✨ Pratik kullanım için daha yönetilebilir bir değer
        "dataset": {"steps_per_epoch": 5000},
        "dataloader": {"batch_size": 4, "num_workers": 0},
        "optimizer": {
            # ✨ Stabilite için 1e-4 iyi bir başlangıç noktasıdır
            "lr": 1e-4,
            "betas": (0.9, 0.999),
            "weight_decay": 1e-4
        },
        "scheduler": {
            "warmup_epochs": 10,
            "gamma": 0.98
        },
        "training": {
            "epochs": 120,
            "eval_interval": 5,
            "grad_clip": 5.0,
            "accumulate_steps": 4 # Efektif batch size = 4 * 4 = 16
        },
        "loss_weights": {"alpha_time": 1.0, "beta_stft": 1.0}
    }


def save_checkpoint(state: dict, is_best: bool, local_path: str, drive_path: str):
    """Checkpoint'i önce yerel diske, eğer en iyi model ise ayrıca Google Drive'a kaydeder."""
    local_filepath = os.path.join(local_path, 'checkpoint.pt')
    torch.save(state, local_filepath)
    if is_best:
        best_local_filepath = os.path.join(local_path, 'best_model.pt')
        shutil.copyfile(local_filepath, best_local_filepath)
        print(f"🏆 Yeni en iyi model bulundu ve yerel diske kaydedildi: {best_local_filepath}")
        try:
            os.makedirs(drive_path, exist_ok=True)
            drive_filepath = os.path.join(drive_path, 'best_model.pt')
            shutil.copyfile(best_local_filepath, drive_filepath)
            print(f"🚀 En iyi model Google Drive'a başarıyla kopyalandı: {drive_filepath}")
        except Exception as e:
            print(f"⚠️ HATA: En iyi model Google Drive'a kopyalanamadı: {e}")

def train_one_epoch(model, dataloader, optimizer, device, epoch, writer, config, ema):
    """Bir epoch'luk eğitim döngüsü."""
    model.train()
    scaler = torch.amp.GradScaler(enabled=(device.type == 'cuda'))
    pbar = tqdm(dataloader, desc=f"🚂 Eğitim Epoch {epoch}")
    accumulate_steps = config['training']['accumulate_steps']
    loss_weights = config['loss_weights']
    optimizer.zero_grad()
    for i, batch in enumerate(pbar):
        global_step = (epoch - 1) * len(dataloader) + i
        mixture, true_target = batch['mixture'].to(device), batch['targets'].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            est_target = model(mixture)['wav']
            loss, loss_dict = weighted_separation_loss(
                true_target, est_target,
                alpha=loss_weights['alpha_time'], 
                beta=loss_weights['beta_stft']
            )
            loss = loss / accumulate_steps
        scaler.scale(loss).backward()
        if (i + 1) % accumulate_steps == 0:
            if config['training']['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config['training']['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema is not None:
                ema.update()
        pbar.set_postfix(loss=f"{loss.item() * accumulate_steps:.4f}", time=f"{loss_dict['time_loss']:.4f}", stft=f"{loss_dict['mr_stft_loss']:.4f}")
        writer.add_scalar('Loss/Step/Total', loss.item() * accumulate_steps, global_step)
        writer.add_scalar('Loss/Step/Time', loss_dict['time_loss'], global_step)
        writer.add_scalar('Loss/Step/MR_STFT', loss_dict['mr_stft_loss'], global_step)
    writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)

def evaluate(model, dataloader, device, writer, epoch, config, ema, subset_size=20):
    """Modeli değerlendirme ve TensorBoard'a loglama."""
    model.eval()
    if ema is not None:
        ema.apply_shadow()
    all_sdrs = []
    sr = config['audio']['sample_rate']
    try:
        with torch.no_grad():
            for i, batch in enumerate(tqdm(dataloader, desc="🧪 Değerlendirme")):
                if i >= subset_size: break
                mixture, true_target = batch['mixture'][0], batch['targets'][0]
                mixture_mono, true_target_mono = mixture.mean(dim=0), true_target.mean(dim=0)
                est_target = predict_full_track_overlap(model, mixture_mono, device).squeeze(0).cpu()
                min_len = min(est_target.shape[-1], true_target_mono.shape[-1])
                est_target, true_target_mono = est_target[..., :min_len], true_target_mono[..., :min_len]
                try:
                    sdr, _, _, _, _ = museval.metrics.bss_eval(true_target_mono.unsqueeze(0).numpy(), est_target.unsqueeze(0).numpy())
                    if np.isfinite(sdr).all(): all_sdrs.extend(sdr)
                except Exception: pass
    finally:
        if ema is not None:
            ema.restore()
    mean_sdr = np.nanmean(all_sdrs) if all_sdrs else -1.0
    print(f"\n✅ Epoch {epoch} Değerlendirme Sonucu - Ortalama SDR (EMA): {mean_sdr:.3f} dB\n")
    if writer is not None: writer.add_scalar('Metrics/SDR_EMA', mean_sdr, epoch)
    return mean_sdr

def main(args):
    """Ana eğitim fonksiyonu."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = get_config(args.target_source, args.band_scheme)
    
    run_name = f"{args.target_source}_{args.band_scheme}_{datetime.now().strftime('%Y%m%d-%H%M')}"
    local_dir = os.path.join("/content/BSRNN_Local_Outputs", run_name)
    drive_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(local_dir, exist_ok=True); os.makedirs(drive_dir, exist_ok=True)
    
    with open(os.path.join(local_dir, "config.json"), "w") as f: json.dump(config, f, indent=4)
    writer = SummaryWriter(log_dir=local_dir)
    print(f"💻 Cihaz: {device}\n📂 Yerel Loglar ve Checkpointler: {local_dir}\n🚗 Drive'a Kaydedilecek En İyi Model Yolu: {drive_dir}")
    
    model = BandSplitBSRNN(**config['model']).to(device)
    print(f"🧠 Model oluşturuldu. Parametre: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    ema = EMA(model, decay=0.999)
    optimizer = torch.optim.AdamW(model.parameters(), **config['optimizer'])
    
    sched_conf = config['scheduler']
    lr_lambda_func = lambda epoch: (epoch + 1) / sched_conf['warmup_epochs'] if epoch < sched_conf['warmup_epochs'] else sched_conf['gamma'] ** (epoch - sched_conf['warmup_epochs'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_func)
    
    start_epoch, best_sdr = 1, -np.inf
    
    # ✨ --- BASİTLEŞTİRİLMİŞ VE DÜZELTİLMİŞ CHECKPOINT YÜKLEME KODU --- ✨
    if args.resume_from:
        print(f"=> Checkpoint yükleniyor: '{args.resume_from}'")
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_sdr = checkpoint.get('best_sdr', -np.inf)
        if 'ema_state_dict' in checkpoint:
            ema.load_state_dict(checkpoint['ema_state_dict'])

        print(f"=> Checkpoint başarıyla yüklendi. Eğitim {start_epoch}. epoch'tan devam edecek.")

        if args.fine_tune_lr:
            print("\n>>> İNCE AYAR MODU AKTİF: ÖĞRENME ORANI MANUEL OLARAK AYARLANIYOR <<<\n")
            optimizer.param_groups[0]['lr'] = args.fine_tune_lr
            print(f"Yeni öğrenme oranı başarıyla ayarlandı: {optimizer.param_groups[0]['lr']}")
        else:
            print("Normal devam etme modu: Scheduler durumu senkronize ediliyor...")
            for _ in range(start_epoch - 1):
                scheduler.step()
        
    target = args.target_source 
    all_sources = ['vocals', 'bass', 'drums', 'other']
    other_sources = [s for s in all_sources if s != target]

    train_set = DynamicMixingDataset(
        data_root=args.data_root, 
        split='train', 
        target_source=target, 
        other_sources=other_sources, 
        steps_per_epoch=config['dataset']['steps_per_epoch']
    )
    val_set = DynamicMixingDataset(
        data_root=args.data_root, 
        split='test', 
        target_source=target, 
        other_sources=other_sources, 
        augment=False, 
        steps_per_epoch=200 
    )
    train_loader = DataLoader(train_set, shuffle=True, **config['dataloader'])
    val_loader = DataLoader(val_set, batch_size=1, num_workers=config['dataloader']['num_workers'])
    
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        print(f"\n--- Epoch {epoch}/{config['training']['epochs']} | LR: {optimizer.param_groups[0]['lr']:.6f} ---")
        train_one_epoch(model, train_loader, optimizer, device, epoch, writer, config, ema)
        
        is_best = False
        if epoch % config['training']['eval_interval'] == 0:
            current_sdr = evaluate(model, val_loader, device, writer, epoch, config, ema)
            if current_sdr > best_sdr:
                best_sdr, is_best = current_sdr, True
                
        save_checkpoint(
            state={'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'best_sdr': best_sdr, 'ema_state_dict': ema.state_dict()},
            is_best=is_best,
            local_path=local_dir, 
            drive_path=drive_dir
        )
        
        if not args.fine_tune_lr:
            scheduler.step()
        
    writer.close()
    print("✅ Eğitim tamamlandı.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Nihai BSRNN Eğitim Betiği")
    parser.add_argument("--target_source", required=True, choices=['vocals', 'bass', 'drums', 'other'])
    parser.add_argument("--musdb_root", required=True, help="Orijinal MUSDB18-HQ veri setinin yolu.")
    parser.add_argument("--data_root", required=True, help="Tüm kaynakların bulunduğu Precomputed ana klasörü (Colab diski veya Drive).")
    parser.add_argument("--output_dir", default="/content/drive/MyDrive/BSRNN_Experiments", help="Google Drive'da çıktıların kaydedileceği ana klasör.")
    parser.add_argument("--band_scheme", default="bsrnn", choices=['bsrnn', 'vocal_v7'])
    parser.add_argument("--resume_from", type=str, default=None, help="Eğitime devam edilecek checkpoint dosyasının tam yolu.")
    # ✨ --- İNCE AYAR İÇİN YENİ ARGÜMAN --- ✨
    parser.add_argument("--fine_tune_lr", type=float, default=None, help="Eğitimi checkpoint'ten başlatırken öğrenme oranını manuel olarak bu değere ayarlar.")
    
    args = parser.parse_args()
    main(args)