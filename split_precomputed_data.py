# split_precomputed_data.py

import os
import json
import random
import shutil
import argparse
from tqdm import tqdm

def split_metadata_and_files(data_root: str, split_ratio: float = 0.15, seed: int = 42):
    """
    Mevcut .../Precomputed_Data/train klasörünü train ve validation olarak böler.
    .pt dosyalarını taşır ve metadata.json dosyalarını günceller.
    """
    
    train_root = os.path.join(data_root, 'train')
    validation_root = os.path.join(data_root, 'validation')

    if not os.path.exists(train_root):
        print(f"HATA: '{train_root}' klasörü bulunamadı. Lütfen veri yolunu kontrol edin.")
        return

    print(f"'{train_root}' klasörü train ve validation olarak bölünecek...")

    # Train klasöründeki kaynakları bul (vocals, bass, etc.)
    sources = [s for s in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, s))]

    for source in sources:
        print(f"\nProcessing source: '{source}'")
        
        train_source_dir = os.path.join(train_root, source)
        validation_source_dir = os.path.join(validation_root, source)
        os.makedirs(validation_source_dir, exist_ok=True)

        # Orjinal train metadata'sını yükle
        train_metadata_path = os.path.join(train_source_dir, 'metadata.json')
        if not os.path.exists(train_metadata_path):
            print(f" -> Uyarı: '{train_metadata_path}' bulunamadı, bu kaynak atlanıyor.")
            continue
            
        with open(train_metadata_path, 'r') as f:
            full_metadata = json.load(f)

        # Metadata listesini karıştır ve böl
        random.seed(seed)
        random.shuffle(full_metadata)
        
        val_size = int(len(full_metadata) * split_ratio)
        
        validation_metadata = full_metadata[:val_size]
        new_train_metadata = full_metadata[val_size:]

        print(f" -> Toplam {len(full_metadata)} parça bulundu. Ayrılıyor: {len(new_train_metadata)} train, {len(validation_metadata)} validation.")

        # Validation dosyalarını taşı ve metadata'yı güncelle
        print(" -> Validation dosyaları taşınıyor...")
        for item in tqdm(validation_metadata):
            original_pt_path = item['precomputed_path']
            filename = os.path.basename(original_pt_path)
            new_pt_path = os.path.join(validation_source_dir, filename)
            
            # .pt dosyasını .../train/vocals/ dizininden .../validation/vocals/ dizinine taşı
            if os.path.exists(original_pt_path):
                shutil.move(original_pt_path, new_pt_path)
            
            # Metadatadaki dosya yolunu yeni konumuyla güncelle
            item['precomputed_path'] = new_pt_path

        # Yeni metadata dosyalarını kaydet
        with open(os.path.join(validation_source_dir, 'metadata.json'), 'w') as f:
            json.dump(validation_metadata, f, indent=4)
            
        with open(train_metadata_path, 'w') as f: # Orjinalin üzerine yaz
            json.dump(new_train_metadata, f, indent=4)
            
        print(f" -> '{source}' için bölme işlemi tamamlandı.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Önceden işlenmiş train verisini train ve validation olarak ayırır.")
    parser.add_argument("--data_root", required=True, help="'Precomputed_Data' klasörünün yolu.")
    args = parser.parse_args()
    
    split_metadata_and_files(args.data_root)