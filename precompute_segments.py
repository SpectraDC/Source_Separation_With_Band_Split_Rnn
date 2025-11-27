# precompute_segments.py (Çoklu Kaynak İşleme için Güncellendi)

import os
import json
import argparse
import torch
import torchaudio
from tqdm import tqdm
from collections import defaultdict

def main(args):
    """
    Verilen bir indeks dosyasındaki segmentleri, --sources ile belirtilen
    tüm kaynaklar için şarkı bazında gruplayarak .pt dosyaları olarak işler.
    Her kaynak kendi alt klasörüne kaydedilir (örn: .../train/vocals/, .../train/bass/).
    """
    
    # ✨ YENİ: Birden çok kaynak üzerinde döngü
    for source_name in args.sources:
        print(f"\nProcessing source: '{source_name}'...")
        
        # Her kaynak için ayrı bir çıktı klasörü oluştur
        source_output_dir = os.path.join(args.output_dir, source_name)
        os.makedirs(source_output_dir, exist_ok=True)
        
        # İlgili kaynak için indeks dosyasının yolu
        index_file = os.path.join(args.index_dir, f"{args.split}_{source_name}_segment_index.txt")
        if not os.path.exists(index_file):
            print(f"⚠️  İndeks dosyası bulunamadı, atlanıyor: {index_file}")
            continue

        track_segments_map = defaultdict(list)

        print(f"[INFO] İndeks dosyası okunuyor: {index_file}")
        with open(index_file, "r") as f:
            lines = f.readlines()

        print(f"[INFO] {len(lines)} segment bulundu. '{source_name}' için ön işleme başlatılıyor...")

        for line in tqdm(lines, desc=f"Segmentler işleniyor ({source_name})"):
            try:
                # İndeks formatı: "mix_path\tstart\tend\ttarget_source\ttrack_id"
                mix_path, start, end, _, track_id = line.strip().split("\t")
                start, end = int(start), int(end)
            except ValueError:
                print(f"Hatalı formatlı satır atlanıyor: {line.strip()}")
                continue
            
            # Hedef kaynak dosyasının (stem) yolunu oluştur
            stem_dir = os.path.dirname(mix_path)
            cand_stems = [
                os.path.join(stem_dir, f"{source_name}.wav"),
                os.path.join(stem_dir, f"{source_name}.stem.wav"),
            ]
            stem_file = next((f for f in cand_stems if os.path.exists(f)), None)

            if not stem_file:
                continue

            try:
                wav, sr = torchaudio.load(stem_file)
                segment_wav = wav[:, start:end]
            except Exception as e:
                print(f"⚠️  Ses dosyası yüklenemedi, atlanıyor: {stem_file} ({e})")
                continue

            if sr != args.sample_rate:
                segment_wav = torchaudio.functional.resample(segment_wav, sr, args.sample_rate)

            if segment_wav.dim() > 1 and segment_wav.shape[0] > 1:
                segment_wav = segment_wav.mean(dim=0)
            
            segment_wav = segment_wav.to(torch.float16).contiguous()

            segment_data = {
                "tensor": segment_wav,
                "start_sample": start, "end_sample": end,
                "source_name": source_name
            }
            track_segments_map[track_id].append(segment_data)

        print(f"\n[INFO] {len(track_segments_map)} şarkı için '{source_name}' segmentleri gruplandı.")
        
        metadata = []
        for track_id, segments_list in tqdm(track_segments_map.items(), desc=f"Dosyalar yazılıyor ({source_name})"):
            if not segments_list: continue

            precomputed_path = os.path.join(source_output_dir, f"{track_id}.pt")
            torch.save(segments_list, precomputed_path)

            metadata.append({
                "track_id": track_id,
                "precomputed_path": precomputed_path,
                "num_segments": len(segments_list),
                "source": source_name
            })

        meta_path = os.path.join(source_output_dir, "metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"\n[SUCCESS] '{source_name}' kaynağı için işlem tamamlandı!")
        print(f"[INFO] Precomputed veri klasörü: {source_output_dir}")
        print(f"[INFO] Metadata dosyası: {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tüm kaynaklar için segmentleri ön-işler ve kaydeder.")
    parser.add_argument("--index_dir", type=str, required=True, help="prepare_data_sad.py tarafından oluşturulan indeks dosyalarının bulunduğu klasör.")
    parser.add_argument("--output_dir", type=str, required=True, help="Oluşturulacak .pt dosyalarının ve metadata.json'ların kaydedileceği ana klasör.")
    parser.add_argument("--split", type=str, required=True, choices=['train', 'test'], help="Veri setinin hangi bölümü (train/test).")
    parser.add_argument("--sample_rate", type=int, default=44100, help="Hedef örnekleme oranı.")
    # ✨ YENİ: Artık birden çok kaynak belirtilebilir
    parser.add_argument("--sources", nargs='+', default=['vocals', 'bass', 'drums', 'other'], help="İşlenecek kaynakların listesi.")
    
    args = parser.parse_args()
    main(args)