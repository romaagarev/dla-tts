import json
import random
import wave
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LJSpeechDataset(BaseDataset):
    def __init__(
        self,
        part="train",
        data_dir=None,
        p=0.0,
        val_size=100,
        test_size=100,
        split_seed=42,
        min_audio_length=2.0,
        *args,
        **kwargs,
    ):

        self.p = p
        self._data_dir = (
            Path(data_dir)
            if data_dir is not None
            else ROOT_PATH / "data/datasets/ljspeech"
        )
        index = [
            entry
            for entry in self._get_or_load_index()
            if entry["audio_len"] >= min_audio_length
        ]
        train_size = len(index) - val_size - test_size

        random.Random(split_seed).shuffle(index)
        partitions = {
            "train": index[:train_size],
            "val": index[train_size : train_size + val_size],
            "test": index[train_size + val_size :],
        }
        super().__init__(partitions[part], *args, **kwargs)

    def _get_or_load_index(self):
        self._data_dir.mkdir(parents=True, exist_ok=True)
        index_path = self._data_dir / "index.json"
        if index_path.exists():
            with index_path.open(encoding="utf-8") as file:
                index = json.load(file)
        else:
            index = self._create_index()
            with index_path.open("w", encoding="utf-8") as file:
                json.dump(index, file, ensure_ascii=False, indent=2)
        return index

    def _create_index(self):
        wav_dir = self._data_dir / "wavs"
        wav_dir.mkdir(exist_ok=True)
        dataset = load_dataset(
            "MikhailT/lj-speech", split="full", streaming=True
        ).cast_column("audio", Audio(decode=False))
        index = []
        for recording in tqdm(dataset, desc="Preparing LJ Speech"):
            audio_path = wav_dir / recording["file"]
            audio_path.write_bytes(recording["audio"]["bytes"])

            with wave.open(str(audio_path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            index.append(
                {
                    "path": str(audio_path),
                    "text": recording["normalized_text"],
                    "audio_len": duration,
                }
            )

        index.sort(key=lambda entry: entry["path"])
        return index

    @torch.no_grad()
    def get_spectrogram(self, batch, acoustic_model=None):
        if torch.rand(()).item() < self.p:
            return acoustic_model.forward_teacher_forcing(
                batch["text"],
                batch["target_spectrogram"],
                batch["spectrogram_length"],
            )
        return super().get_spectrogram(batch, acoustic_model)
