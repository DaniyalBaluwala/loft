# Loft + Colibri

[Colibri](https://github.com/JustVugg/colibri) is an inference engine by JustVugg that streams
Mixture-of-Experts weights from the SSD, so models bigger than RAM can run. Loft does the same kind
of thing for the *other* thing that eats RAM: the chat's memory (the KV cache).

- **Colibri**: moves *model weights* to the SSD.
- **Loft**: moves *chat memory* to the SSD.

Together, a machine needs RAM only for the active experts plus a small chat window.

## What the patch adds to Colibri

`loft-colibri.patch` applies to Colibri at commit `e479104`. It touches `c/prefix_store.h` and
`c/qwen36.c`:

| Setting | What it does |
|---|---|
| `COLI_PREFIX_STORE_DIR=/path` | Colibri's prefix store writes each 256-token block of K/V rows to this folder on the SSD, bypassing the page cache. RAM keeps only the tokens. Blocks are read back when a prompt reuses them. |
| `COLI_PREFIX_STORE_DISK_MB=8192` | Disk budget for those blocks; least-recently-used blocks are dropped first. |
| `COLI_RELEASE_KV=1` | KV arrays are mmap'ed, and after every turn the slot gives its KV pages back to the OS. A finished chat no longer holds RAM. |

Colibri prints `unknown variable` warnings for these three settings at startup because they are
not in its built-in list. The warnings are harmless: the log lines `[PREFIX] tiered: block rows live on the SSD` and
`[RELEASE] slot KV ... given back` confirm the patch is active.

```bash
git clone https://github.com/JustVugg/colibri && cd colibri && git checkout e479104
git apply /path/to/loft/colibri/loft-colibri.patch
make -C c qwen36 METAL=1
```

## Run Loft on top of Colibri

```bash
COLI_PREFIX_STORE_DIR=$HOME/.loft/colibri COLI_RELEASE_KV=1 COLI_PREFIX_STORE_DISK_MB=8192 \
  c/coli serve --model <converted model> --port 8000 --model-id my-model

loft serve --openai my-model --backend-url http://127.0.0.1:8000 --tokenizer <HF tokenizer id>
```

## Measured (Qwen3-1.7B, no quantization, M2 16 GB)

Measured with the prototype controller, which uses the same logic as `loft serve --openai`, on the 5 long chats (7k–30k tokens, 40 questions) the Colibri run finished:

| | Right answers | Extra RAM at 30k tokens | Seconds per question |
|---|---|---|---|
| Stock Ollama | 68% | +3.2 GB | 144 s |
| Loft + Colibri | 80% | +0.8 GB | ~60–90 s |

Colibri is slow here because it uses the GPU only for 8-bit models. Unquantized, it runs on the CPU.
The answers and the RAM savings are the point of this run, not the speed.

Colibri is Apache-2.0. All credit for the engine goes to its authors; this folder only contains our patch.
