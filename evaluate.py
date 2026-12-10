import argparse
import json
from pathlib import Path

import torch

from src.datasets import CustomDirAudioDataset
from src.metrics import MOSMetric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = MOSMetric(device=device)
    rows = []
    for item in CustomDirAudioDataset(args.audio_dir):
        audio, sample_rate = item["audio"], item["sample_rate"]
        length = torch.tensor([audio.shape[-1]])
        mos = metric(audio.unsqueeze(0), length, sample_rate)
        row = {
            "name": item["name"],
            "mos": mos,
            "seconds": audio.shape[-1] / sample_rate,
        }
        rows.append(row)
        print(f"{item['name']}: NISQA MOS={mos:.3f}", flush=True)
    if not rows:
        raise ValueError(f"No audio files in {args.audio_dir}")
    result = {
        "metric": "NISQA MOS",
        "samples": rows,
        "mean_mos": sum(row["mos"] for row in rows) / len(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Mean NISQA MOS: {result['mean_mos']:.3f}")


if __name__ == "__main__":
    main()
