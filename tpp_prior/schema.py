"""
schema.py
=========
Unified data structures and PyTorch collation utilities for heterogeneous,
multi-scale asynchronous event streams.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class EventStream:
    """
    Canonical representation of a single irregular multivariate event stream.

    Attributes:
        timestamps: Monotonic continuous event times t_1 < t_2 < ... < t_N.
        dt: Inter-event times (t_i - t_{i-1}) with t_0 = 0.0.
        marks: Discrete integer event type indices k_i in [0, num_marks - 1].
        num_marks: Vocabulary cardinality K for this specific stream.
        horizon: Observation window upper bound T >= t_N.
        compensators: Exact ground-truth integrated intensity Lambda*(t_{i-1}, t_i).
        intensities: Ground-truth conditional intensity lambda*(t_i^-) at each event.
        family: Generative point-process family name.
        time_scale: Order-of-magnitude scale factor applied to this stream.
        metadata: Hyperparameters and structural descriptors of the generating program.
    """

    timestamps: np.ndarray
    dt: np.ndarray
    marks: np.ndarray
    num_marks: int
    horizon: float
    compensators: np.ndarray
    intensities: np.ndarray
    family: str
    time_scale: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.timestamps.shape[0])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamps": self.timestamps.tolist(),
            "dt": self.dt.tolist(),
            "marks": self.marks.tolist(),
            "num_marks": int(self.num_marks),
            "horizon": float(self.horizon),
            "compensators": self.compensators.tolist(),
            "intensities": self.intensities.tolist(),
            "family": self.family,
            "time_scale": float(self.time_scale),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EventStream":
        return cls(
            timestamps=np.asarray(payload["timestamps"], dtype=np.float64),
            dt=np.asarray(payload["dt"], dtype=np.float64),
            marks=np.asarray(payload["marks"], dtype=np.int64),
            num_marks=int(payload["num_marks"]),
            horizon=float(payload["horizon"]),
            compensators=np.asarray(payload["compensators"], dtype=np.float64),
            intensities=np.asarray(payload["intensities"], dtype=np.float64),
            family=str(payload["family"]),
            time_scale=float(payload.get("time_scale", 1.0)),
            metadata=dict(payload.get("metadata", {})),
        )


class EventStreamDataset(Dataset):
    """PyTorch Dataset wrapping a corpus of heterogeneous EventStream objects."""

    def __init__(self, streams: List[EventStream], max_seq_len: int = 512):
        self.streams = [s for s in streams if len(s) >= 2]
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.streams)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.streams[idx]
        n = min(len(s), self.max_seq_len)
        return {
            "dt": torch.from_numpy(s.dt[:n].astype(np.float32)),
            "timestamps": torch.from_numpy(s.timestamps[:n].astype(np.float32)),
            "marks": torch.from_numpy(s.marks[:n].astype(np.int64)),
            "compensators": torch.from_numpy(s.compensators[:n].astype(np.float32)),
            "num_marks": s.num_marks,
            "family": s.family,
            "time_scale": s.time_scale,
        }


def collate_event_streams(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Collate variable-length, variable-vocabulary event streams into padded batches
    compatible with SurF / Transformer foundation-model training.
    """
    bsz = len(batch)
    max_len = max(item["dt"].shape[0] for item in batch)

    dt = torch.zeros((bsz, max_len), dtype=torch.float32)
    timestamps = torch.zeros((bsz, max_len), dtype=torch.float32)
    marks = torch.zeros((bsz, max_len), dtype=torch.long)
    compensators = torch.zeros((bsz, max_len), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    num_marks = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        n = item["dt"].shape[0]
        dt[i, :n] = item["dt"]
        timestamps[i, :n] = item["timestamps"]
        marks[i, :n] = item["marks"]
        compensators[i, :n] = item["compensators"]
        mask[i, :n] = True
        num_marks[i] = item["num_marks"]

    return {
        "dt": dt,
        "timestamps": timestamps,
        "marks": marks,
        "compensators": compensators,
        "mask": mask,
        "num_marks": num_marks,
    }


def save_corpus_jsonl(streams: List[EventStream], path: str) -> None:
    """Serialize a list of EventStream records into a unified JSONL shard."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for stream in streams:
            f.write(json.dumps(stream.to_dict()) + "\n")


def load_corpus_jsonl(path: str, limit: Optional[int] = None) -> List[EventStream]:
    """Load EventStream records from a harmonized JSONL shard."""
    streams: List[EventStream] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if line.strip():
                streams.append(EventStream.from_dict(json.loads(line)))
    return streams
