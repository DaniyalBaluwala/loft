"""SSD storage for a chat's full KV cache (native mode) and its text (both modes).

One file per chat; chunk c lives at offset c * stride. Inside a chunk, per layer: K then V, each
(kv_heads, chunk, head_dim) in the model's KV dtype. Writes and reads bypass the OS page cache
(F_NOCACHE on macOS, posix_fadvise DONTNEED on Linux) so the chat really leaves RAM and every fetch
is a real SSD read.
"""
import math
import os
import sys
import time

import numpy as np

_F_NOCACHE = 48  # macOS


def _nocache(fd):
    if sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(fd, _F_NOCACHE, 1)


def _drop_cache(fd):
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class KVStore:
    def __init__(self, root, n_layers, kv_heads, head_dim, elem_bytes=2, chunk=32):
        os.makedirs(root, exist_ok=True)
        self.root, self.L, self.H, self.hd, self.chunk, self.eb = root, n_layers, kv_heads, head_dim, chunk, elem_bytes
        self.bytes_per_token = n_layers * 2 * kv_heads * head_dim * elem_bytes
        self.stride = chunk * self.bytes_per_token
        self.stats = {"bytes_written": 0, "bytes_read": 0, "read_s": 0.0, "reads": 0}

    def path(self, chat_id):
        return os.path.join(self.root, f"{chat_id}.kv")

    def write(self, chat_id, kv, start_token=0):
        """kv: per layer (k, v), each torch (1, H, T, hd), for tokens [start_token, start_token+T)."""
        import torch
        assert start_token % self.chunk == 0
        T = kv[0][0].shape[2]
        n = math.ceil(T / self.chunk)
        dt = kv[0][0].dtype
        k = torch.stack([x[0][0] for x in kv]).to("cpu")
        v = torch.stack([x[1][0] for x in kv]).to("cpu")
        pad = n * self.chunk - T
        if pad:
            z = torch.zeros(self.L, self.H, pad, self.hd, dtype=dt)
            k, v = torch.cat([k, z], 2), torch.cat([v, z], 2)
        k = k.view(self.L, self.H, n, self.chunk, self.hd).permute(2, 0, 1, 3, 4)
        v = v.view(self.L, self.H, n, self.chunk, self.hd).permute(2, 0, 1, 3, 4)
        x = torch.stack([k, v], 2).contiguous()
        blob = x.view(torch.uint8).numpy().tobytes()
        p = self.path(chat_id)
        with open(p, "r+b" if os.path.exists(p) else "wb") as f:
            _nocache(f.fileno())
            f.seek(start_token // self.chunk * self.stride)
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            _drop_cache(f.fileno())
        self.stats["bytes_written"] += len(blob)

    def delete(self, chat_id):
        if os.path.exists(self.path(chat_id)):
            os.remove(self.path(chat_id))

    def _read(self, path, c):
        fd = os.open(path, os.O_RDONLY)
        try:
            _nocache(fd)
            t = time.perf_counter()
            buf = os.pread(fd, self.stride, c * self.stride)
            dt = time.perf_counter() - t
            _drop_cache(fd)
        finally:
            os.close(fd)
        self.stats["bytes_read"] += len(buf)
        self.stats["read_s"] += dt
        self.stats["reads"] += 1
        return buf

    def read_all(self, chat_id, n_tokens, dtype, device, scheduler):
        """Load the chat's whole KV back (exact). Returns per-layer (k, v) on device."""
        import torch
        n = math.ceil(n_tokens / self.chunk)
        futs = [scheduler.submit_kv(self._read, self.path(chat_id), c) for c in range(n)]
        raw = b"".join(f.result() for f in futs)
        x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype)
        x = x.view(n, self.L, 2, self.H, self.chunk, self.hd).permute(1, 2, 3, 0, 4, 5).reshape(
            self.L, 2, self.H, n * self.chunk, self.hd)[:, :, :, :n_tokens]
        x = x.to(device)
        return [(x[l, 0][None].contiguous(), x[l, 1][None].contiguous()) for l in range(self.L)]
