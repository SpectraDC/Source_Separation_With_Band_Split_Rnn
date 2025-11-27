# prepare_data_sad.py
import os, glob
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
    Index formatı: "mix_path  start_sample  end_sample  target_source  track_id"
    """
    split_dir = os.path.join(musdb_root, split)
    tracks = sorted([d for d in glob.glob(os.path.join(split_dir, "*")) if os.path.isdir(d)])
    lines = []
    for tr in tracks:
        cand = [os.path.join(tr, f"{target_source}.wav"),
                os.path.join(tr, f"{target_source}.stem.wav"),
                os.path.join(tr, f"{target_source}.FLAC")]
        target_path = next((c for c in cand if os.path.exists(c)), None)
        if target_path is None:
            continue

        segments = active_segments_from_track(target_path, seg_seconds=seg_seconds, sr=sr, db_thresh=db_thresh)
        for (s, e) in segments:
            mix_cand = [os.path.join(tr, "mixture.wav"),
                        os.path.join(tr, "mixture.stem.wav"),
                        os.path.join(tr, "mixture.FLAC")]
            mix_path = next((c for c in mix_cand if os.path.exists(c)), None)
            if mix_path is None:
                continue
            track_id = os.path.basename(tr)
            lines.append(f"{mix_path}\t{s}\t{e}\t{target_source}\t{track_id}")

    with open(out_index_file, "w") as f:
        f.write("\n".join(lines))
    print(f"[SAD] {target_source} için {len(lines)} segment kaydedildi → {out_index_file}")


if __name__ == "__main__":
    musdb_root = "/content/musdb18hq"
    output_dir = "/content/BSRNN_Indexes"
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "test"]:
        for src in ["vocals", "bass", "drums", "other"]:
            out_path = os.path.join(output_dir, f"{split}_{src}_segment_index.txt")
            build_indices_with_sad(musdb_root, split, src, out_path)
