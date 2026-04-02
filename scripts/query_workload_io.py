import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class VectorDataset:
    path: Path
    fmt: str
    dim: int
    size: int
    data: np.memmap
    element_bytes: int
    native_dtype: np.dtype

    @classmethod
    def open(
        cls,
        path: str,
        fmt: str | None = None,
        dim: int | None = None,
        size: int | None = None,
    ) -> "VectorDataset":
        p = Path(path)
        if fmt is None:
            suffix = p.suffix.lower()
            if suffix == ".bvecs":
                fmt = "bvecs"
            elif suffix == ".fvecs":
                fmt = "fvecs"
            elif suffix == ".fbin":
                fmt = "fbin"
            else:
                raise ValueError(f"Cannot infer vector format from suffix: {suffix}")

        if fmt == "bvecs":
            raw = np.memmap(p, dtype=np.uint8, mode="r")
            dim = raw[:4].view(np.int32)[0]
            stride = dim + 4
            size = raw.size // stride
            data = raw.reshape(size, stride)[:, 4:]
            return cls(
                path=p,
                fmt=fmt,
                dim=int(dim),
                size=int(size),
                data=data,
                element_bytes=1,
                native_dtype=np.dtype(np.uint8),
            )

        if fmt == "fvecs":
            raw = np.memmap(p, dtype=np.float32, mode="r")
            dim = raw[:1].view(np.int32)[0]
            stride = dim + 1
            size = raw.size // stride
            data = raw.reshape(size, stride)[:, 1:]
            return cls(
                path=p,
                fmt=fmt,
                dim=int(dim),
                size=int(size),
                data=data,
                element_bytes=4,
                native_dtype=np.dtype(np.float32),
            )

        if fmt in ("fbin", "i8bin", "u8bin"):
            with p.open("rb") as f:
                header = f.read(8)
            if len(header) != 8:
                raise ValueError(f"File is too small to contain xbin header: {p}")
            size, dim = struct.unpack("ii", header)
            if size <= 0 or dim <= 0:
                raise ValueError(f"Invalid xbin header for {p}: size={size}, dim={dim}")

            if fmt == "fbin":
                dtype = np.float32
                element_bytes = 4
            elif fmt == "i8bin":
                dtype = np.int8
                element_bytes = 1
            else:
                dtype = np.uint8
                element_bytes = 1

            data = np.memmap(p, dtype=dtype, mode="r", offset=8, shape=(size, dim))
            return cls(
                path=p,
                fmt=fmt,
                dim=int(dim),
                size=int(size),
                data=data,
                element_bytes=element_bytes,
                native_dtype=np.dtype(dtype),
            )

        if fmt == "rawf32":
            if dim is None:
                raise ValueError("dim is required for rawf32 datasets")
            file_size = p.stat().st_size
            payload_bytes = file_size
            if size is None:
                if payload_bytes % (dim * 4) == 0:
                    size = payload_bytes // (dim * 4)
                elif payload_bytes > 4 and (payload_bytes - 4) % (dim * 4) == 0:
                    size = (payload_bytes - 4) // (dim * 4)
                    data = np.memmap(p, dtype=np.float32, mode="r", offset=4, shape=(size, dim))
                    return cls(
                        path=p,
                        fmt=fmt,
                        dim=int(dim),
                        size=int(size),
                        data=data,
                        element_bytes=4,
                        native_dtype=np.dtype(np.float32),
                    )
                else:
                    raise ValueError(
                        f"Cannot infer rawf32 size from file {p} with dim={dim}"
                    )
            data = np.memmap(p, dtype=np.float32, mode="r", shape=(size, dim))
            return cls(
                path=p,
                fmt=fmt,
                dim=int(dim),
                size=int(size),
                data=data,
                element_bytes=4,
                native_dtype=np.dtype(np.float32),
            )

        raise ValueError(f"Unsupported format: {fmt}")

    def load_rows(
        self,
        indices: np.ndarray,
        out_dtype: np.dtype = np.float32,
        chunk_size: int = 131072,
    ) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        order = np.argsort(indices)
        sorted_indices = indices[order]
        sorted_out = np.empty((indices.size, self.dim), dtype=out_dtype)
        for start in range(0, indices.size, chunk_size):
            end = min(start + chunk_size, indices.size)
            sorted_out[start:end] = self.data[sorted_indices[start:end]].astype(out_dtype, copy=False)
        out = np.empty_like(sorted_out)
        out[order] = sorted_out
        return out

    def load_range(
        self,
        start: int,
        end: int,
        out_dtype: np.dtype = np.float32,
    ) -> np.ndarray:
        return self.data[start:end].astype(out_dtype, copy=False)

    @property
    def vector_bytes(self) -> int:
        return int(self.dim) * int(self.element_bytes)


def write_raw_float_vectors(path: str | Path, vectors: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(vectors, dtype=np.float32)
    arr.tofile(p)


def write_raw_vectors(path: str | Path, vectors: np.ndarray, dtype: np.dtype | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(vectors, dtype=dtype if dtype is not None else vectors.dtype)
    arr.tofile(p)


def write_indices(path: str | Path, indices: np.ndarray, dtype=np.int64) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(indices, dtype=dtype).tofile(p)


def write_ivecs(path: str | Path, indices: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    idx = np.asarray(indices, dtype=np.int32)
    k = idx.shape[1]
    header = np.full((idx.shape[0], 1), k, dtype=np.int32)
    payload = np.concatenate([header, idx], axis=1)
    payload.tofile(p)


def write_json(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True))


def batched(iterable: Iterable[int], batch_size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
