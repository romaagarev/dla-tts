from pathlib import Path

import torchaudio
from torch.utils.data import Dataset


class CustomDirAudioDataset(Dataset):
    def __init__(self, audio_dir, target_sr=22050):
        self._index = sorted(
            path
            for path in Path(audio_dir).iterdir()
            if path.is_file() and path.suffix.lower() in [".mp3", ".wav", ".flac", ".m4a"]
        )
        self.target_sr = target_sr

    def __getitem__(self, ind):
        path = self._index[ind]
        audio, sample_rate = torchaudio.load(path)
        audio = audio[:1]
        if sample_rate != self.target_sr:
            audio = torchaudio.functional.resample(audio, sample_rate, self.target_sr)
        return {
            "audio": audio,
            "audio_path": str(path),
            "name": path.stem,
            "sample_rate": self.target_sr,
        }

    def __len__(self):
        return len(self._index)
