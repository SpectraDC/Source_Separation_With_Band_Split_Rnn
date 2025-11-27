# prepare_data.py  (EK)
import os, json, glob
from sad import active_segments_from_track

def build_indices_with_sad(
    musdb_root: str,
    split: str,
    target_source: str,
    out_index_file: str,
    seg_seconds: float = 8.0,
    db_thresh: float = -50.0,
    sr: int = 44100,
):
    """
    MUSDB yapısında hedef kaynak için aktif segmentleri çıkartıp index yazar.
    Index formatı: satır başına "track_path start_sample end_sample"
    """
    assert target_source in ["vocals", "bass", "drums", "other"]
    # MUSDB18-HQ tipik dizin: <musdb_root>/<split>/<track>/<stems>.wav
    split_dir = os.path.join(musdb_root, split)
    tracks = sorted([d for d in glob.glob(os.path.join(split_dir, "*")) if os.path.isdir(d)])
    lines = []
    for tr in tracks:
        # hedef kaynağın wav'ı
        cand = [
            os.path.join(tr, f"{target_source}.wav"),
            os.path.join(tr, f"{target_source}.stem.wav"),
            os.path.join(tr, f"{target_source}.FLAC"),
        ]
        target_path = next((c for c in cand if os.path.exists(c)), None)
        if target_path is None:
            print(f"[SAD] hedef bulunamadı: {tr}")
            continue
        segments = active_segments_from_track(target_path, seg_seconds=seg_seconds, sr=sr, db_thresh=db_thresh)
        for (s, e) in segments:
            # mixture yolunu da tutalım (dataset’te karışımı buradan okuyorsun)
            mix_cand = [
                os.path.join(tr, "mixture.wav"),
                os.path.join(tr, "mixture.stem.wav"),
                os.path.join(tr, "mixture.FLAC"),
            ]
            mix_path = next((c for c in mix_cand if os.path.exists(c)), None)
            if mix_path is None:
                continue
            lines.append(f"{mix_path}\t{s}\t{e}\t{target_source}\t{tr}")

    with open(out_index_file, "w") as f:
        f.write("\n".join(lines))
    print(f"[SAD] wrote {len(lines)} lines to {out_index_file}")
