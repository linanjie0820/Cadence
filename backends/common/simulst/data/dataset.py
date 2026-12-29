import json
import os
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset


class IndexedDataset(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = np.load(self.path.with_suffix(".idx.npy"), mmap_mode="r")
        self._lengths = np.load(self.path.with_suffix(".lengths.npy"), mmap_mode="r")
        if len(self.offsets) != len(self._lengths):
            raise ValueError("Dataset index/length mismatch")
        self._file = None
        self._pid = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._file is None or self._pid != os.getpid():
            if self._file is not None:
                self._file.close()
            self._file = self.path.open("rb")
            self._pid = os.getpid()
        self._file.seek(int(self.offsets[index]))
        return json.loads(self._file.readline())

    def lengths(self):
        return self._lengths

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_pid"] = None
        return state

    def __del__(self):
        f = getattr(self, "_file", None)
        if f is not None:
            f.close()
