from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir):
        self._index = sorted((Path(data_dir) / "transcriptions").glob("*.txt"))

    def __getitem__(self, ind):
        path = self._index[ind]
        return {
            "text": path.read_text(encoding="utf-8").strip(),
            "name": path.stem,
        }

    def __len__(self):
        return len(self._index)
