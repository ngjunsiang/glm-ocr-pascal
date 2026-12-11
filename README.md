# glm-ocr-pascal

Run quantized [GLM-OCR](https://github.com/zai-org/GLM-OCR) on legacy NVIDIA Pascal GPUs (sm_61: GTX 10-series, MX150/2xx — 2 GB VRAM class) through Ollama, instead of CPU-only. The dominant cost in local OCR is the vision encoder; on a 2 GB Pascal card it runs on the GPU while the small 0.5 B decoder stays on the CPU, cutting end-to-end page time by about 4×.

Validated on a GeForce MX150 (GP108, 2 GB) under Arch Linux; everything here should apply to any sm_61 card.

## Measured results

One A4 text page at 150 DPI, cold encode, on the validation machine:

| Path | Encode | Generation | Total |
|---|---|---|---|
| **llama.cpp CUDA 12.9 (sm_61, FA off, encoder GPU / decoder CPU)** | **14.5–26.2 s** | 10–12 tok/s | page-dependent (encode dominates) |
| Ollama, CPU-only | ~240 s (~12 tok/s) | 8–16 tok/s | 300–470 s |
| **Ollama, MX150 (encoder on GPU, decoder on CPU)** | **53.6 s (53 tok/s, GPU 100%)** | 13.1 tok/s | **76 s** |
| llama.cpp Vulkan (encoder on GPU, q4 decoder on CPU) | ~134 s (~21 tok/s) | ~4–6 tok/s | ~656 s |

The llama.cpp CUDA row was measured 2026-10-28 (build recipe below): 5 sequential pages
including two that trip GLM-OCR's repetition loops — zero errors, VRAM flat at 1458 MiB
across every request, fully released on shutdown. Totals are not directly comparable
across rows because pages differ in output length; encode is the apples-to-apples column.
Generation runs ~10–12 tok/s here vs Ollama's 13.1 (FA-off scalar attention costs a
little), but encode dominates cold-page time, so the custom build is the fastest known
path on this hardware class. Raw records: `results/bench.jsonl`.

Key facts behind the numbers:

- **No custom build is needed for the GPU path.** Ollama ships two CUDA runners: the `cuda_v13` one dropped sm_61 and self-skips, but the bundled `cuda_v12` runner still carries sm_61 kernels and is picked automatically once a Pascal driver is present.
- Ollama's automatic split puts the **vision encoder on the GPU and the 0.5 B decoder + KV cache on the CPU** — exactly what fits in 2 GB. (Full-model residency OOMs: the encode graph alone needs a ~677 MB activation buffer at 150 DPI.)
- Generate-side speed is CPU-bound and nearly unchanged; the win is the encoder, which dominates cold-page time.
- **But Ollama's CUDA mode is crash-fragile on this stack**: `OLLAMA_FLASH_ATTENTION=1` drives sm_61 flash-attention kernels that fault (see journal `launch_fattn` backtraces), and a faulted request can strand VRAM so subsequent cold loads die with `cuMemCreate` OOM until the service restarts. The llama.cpp build below runs with flash-attention **off** and survived a multi-page stress batch without a single fault — that reliability, plus the 2× encode, is why it outranks Ollama despite the slower decoder.

## Requirements

- Any Linux distro running a Pascal (sm_61) NVIDIA GPU, with ~1.9 GB free VRAM
- [Ollama](https://ollama.com) — the official tarball bundles the sm_61-capable `cuda_v12` runner and is the **verified fastest path**. Arch users: AUR `ollama-bin` is the same tarball; the repo's `ollama-cuda` package does **not** support Pascal (CUDA 13 build), and `ollama-vulkan` works at roughly half speed
- **The legacy 580 driver branch** — the last driver line supporting Pascal (mainline `nvidia` ≥ 590 dropped it, and CUDA ≥ 13 dropped sm_61 entirely). Install the 580-legacy package your distro ships; Arch users: `nvidia-580xx-utils` + `nvidia-580xx-dkms` from the AUR plus `linux-headers`

## Setup

### 1. Driver (one-time, needs sudo)

```bash
# Arch (AUR) — validated on this setup:
paru -S nvidia-580xx-utils nvidia-580xx-dkms linux-headers
# Other distros: install their 580-legacy driver package, or NVIDIA's 580-series .run installer.

# keep nouveau off, load compute modules at boot, then verify:
printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo tee /etc/modprobe.d/nouveau-off.conf
printf 'nvidia\nnvidia_uvm\n' | sudo tee /etc/modules-load.d/nvidia-compute.conf
sudo modprobe nvidia nvidia_uvm && nvidia-smi
```

Graphics can stay on the iGPU: never load `nvidia_drm`/`nvidia_modeset`, no X/Wayland config changes.
The remaining steps (Ollama, systemd, Python) are distro-agnostic.

### 2. Model

```bash
ollama pull glm-ocr:q8_0
```

The benchmarked build is pinned by digest — `scripts/setup_model.sh` pulls and verifies it:

| tag | sha256 of LLM blob | size |
|---|---|---|
| `glm-ocr:q8_0` | `6e5935a916fc8d6878a67c60c2b99648f54e10b4a4af4cbbfb2c308953000e5f` | 907 MB |

### 3. Ollama environment (load-bearing)

```bash
# systemd drop-in for the system ollama service:
sudo systemctl edit ollama
```

```ini
[Service]
Environment=OLLAMA_CONTEXT_LENGTH=16384
Environment=OLLAMA_NUM_PARALLEL=1
Environment=OLLAMA_FLASH_ATTENTION=1
Environment=OLLAMA_KV_CACHE_TYPE=q8_0
Environment=OLLAMA_KEEP_ALIVE=5m
```

`OLLAMA_CONTEXT_LENGTH=16384` is **required**: the default 4096 is smaller than a page image (~2851 tokens), and every request dies with an HTTP 500. `NUM_PARALLEL=1` keeps a single model resident; `KEEP_ALIVE=5m` (upstream default; was 10m until 2026-12-11) unloads it 5 minutes after the last request, so idle cost drops back to ~nothing (while warm: ~2.3 GB RAM + ~1.8 GB VRAM). Minute-cadence dispatcher drains keep it warm throughout regardless — to free it immediately, send a request with `keep_alive: 0`.

## Usage

```bash
# OCR a page (text recognition) — first call encodes, repeats hit the KV cache:
ollama run glm-ocr:q8_0 "Text Recognition:" page.png     # (or any prompt of your choice)

# To free VRAM for other GPU work without stopping the server:
curl -s http://127.0.0.1:11434/api/generate -d '{"model": "glm-ocr:q8_0", "keep_alive": 0}'
```

### Benchmark harness

`scripts/bench_page.py` measures time-to-first-token, prompt/encode time, generation speed and total time against a running Ollama or `llama-server`, appending JSON lines to `results/bench.jsonl`:

```bash
python3 scripts/bench_page.py --backend ollama --label mx150-q8_0 \
  --page /path/to/page.png
```

Use a page that hasn't been sent before: unchanged images are KV-cache hits and will show `prompt_s ≈ 0`.

### Helper scripts (for llama.cpp, optional)

- `scripts/extract_gguf_blobs.py` — copy the LLM and mmproj GGUFs out of `~/.ollama/models` into `models/`
- `scripts/quantize_llm.sh` — re-quantize the F16 blob (e.g. `q4_K_M`, 524 MB) — needed only for full-GPU-residency experiments

## llama.cpp alternative (CUDA 12.9, sm_61 — fastest custom path)

> **⚠️ Transcription-quality caveat (2026-10-28).** Bench encode/decode timing below is
> real, but when this llama-server transcribed a 52-page failed-page sweep at 150 DPI,
> 45 of 52 outputs were `<|im_start|>assistant` template-token repetition loops
> (the rest read fine — dense-text pages and some specimen captions). The same pages
> transcribe correctly through Ollama's runner, so the defect is in the llama.cpp
> serving path for this GGUF (chat-template / vision-input handling), not in the model.
> **Until that is diagnosed (--jinja template handling, image-size dependence), use the
> Ollama path for transcription and treat this build as timing-only.** Nothing was
> damaged: a verification layer rejected every looped transcription before any PDF was
> touched. Raw records: `~/ngjunsiang/OCR_working/ocr_state/repair/`.

## llama.cpp alternative (CUDA 12.9, sm_61 — fastest custom path)

Measured 2026-10-28: encode 14.5–26.2 s/page, 10–12 tok/s generation, zero faults over a
5-page batch with VRAM flat at 1458 MiB. Build prerequisites are the reason this path is
rarely documented — on a current Arch box (gcc 16, glibc 2.42) three hurdles need clearing:

1. **Archived CUDA 12.9 toolkit** (CUDA ≥ 13 dropped sm_61). The `.run` installer is
   broken headless on this stack: its stub re-execs itself through `xterm` and dies on a
   missing bitmap font. Run it under a pseudo-TTY with a libxml2 soname shim (Arch's
   libxml2 2.14+ no longer provides `libxml2.so.2`) and `--override` for the gcc check:

   ```bash
   mkdir -p compat && ln -sf /usr/lib/libxml2.so.16 compat/libxml2.so.2
   script -qec 'env TMPDIR=$PWD LD_LIBRARY_PATH=$PWD/compat \
     ./cuda_12.9.1_linux.run --silent --override --toolkit \
     --toolkitpath=$HOME/cuda-12.9 --no-opengl-libs --no-man-page' /dev/null
   ```

2. **gcc ≤ 14 as host compiler** — gcc 16's libstdc++ headers break under nvcc's EDG
   frontend even with `-allow-unsupported-compiler`. Extract the archived `gcc14` +
   `gcc14-libs` packages (Arch Linux Archive keeps them) into a private prefix and make
   plain `gcc`/`g++` resolve to 14.3.1:

   ```bash
   mkdir -p ~/gcc14-root && cd ~/gcc14-root
   tar --zstd -xf gcc14-*.pkg.tar.zst && tar --zstd -xf gcc14-libs-*.pkg.tar.zst
   ln -sf gcc-14 usr/bin/gcc && ln -sf g++-14 usr/bin/g++
   export PATH=$HOME/gcc14-root/usr/bin:$PATH GCC_EXEC_PREFIX=$HOME/gcc14-root/usr/lib/gcc/
   ```

3. **glibc 2.42 compatibility patch** — 2.42 declares cospi/sinpi/tanpi/rsqrt/acosh/…
   families with `noexcept (true)` while CUDA 12.9's `crt/math_functions.h` redeclares
   them without, so host compilation fails. Patch: preprocess `<math.h>` with gcc, collect
   every function declared `noexcept (true)`, and add the same specifier to the matching
   `extern __DEVICE_FUNCTIONS_DECL__ ...` / `__func__(...)` declarations in
   `$HOME/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h` (~143 declarations).
   (The bench-measured build carries this patch; keep a pristine copy of the header first.)

Then configure, build, and serve with the encoder-only split:

```bash
cmake -S third_party/llama.cpp -B build-cuda -DGGML_CUDA=ON -DGGML_VULKAN=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=$HOME/cuda-12.9/bin/nvcc \
  -DCMAKE_C_COMPILER=$HOME/gcc14-root/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=$HOME/gcc14-root/usr/bin/g++-14 \
  -DCMAKE_BUILD_RPATH=$HOME/cuda-12.9/lib64 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server -j4

LD_LIBRARY_PATH=$HOME/cuda-12.9/lib64 ./build-cuda/bin/llama-server \
  -m models/glm-ocr-q8_0.gguf -mm models/glm-ocr-mmproj-f16.gguf \
  -c 16384 -ngl 0 --port 8081 \
  --chat-template '{% for message in messages %}{{ message.content }}{% endfor %}'
```

The `--chat-template` flag is **required**: the ollama-sourced GGUF carries no
`tokenizer.chat_template`, so llama.cpp's default ChatML framing derails this
completion-style model into template-token loops (verified 2026-10-28; the pass-through
template above fixed all 45 affected pages in a 52-page sweep — see the caveat above
and [llama.cpp#31298](https://github.com/ggml-org/llama.cpp/issues/31298)).

`-ngl 0` keeps the decoder + KV in RAM while the mmproj projector rides the MX150
(~1.3–1.5 GiB of 2 GB — same budget math as the Ollama split). Flash-attention stays
**off** (llama.cpp's default here): it is the sm_61 fault source, and quantized KV
would re-require it. Point `scripts/bench_page.py --backend llama` at port 8081 to
reproduce the numbers.

## llama.cpp alternative (Vulkan)

A Vulkan build of llama.cpp works on Pascal without CUDA at all, but its encoder is ~2.6× slower than Ollama's CUDA path on this GPU class, so treat it as a fallback:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
# llama.cpp's ggml-vulkan needs SPIRV-Headers; headers-only install is enough:
git clone --depth 1 https://github.com/KhronosGroup/SPIRV-Headers third_party/SPIRV-Headers
cmake -S third_party/SPIRV-Headers -B build/spirv-headers -DCMAKE_INSTALL_PREFIX=$PWD/spirv-usr
cmake --install build/spirv-headers

cmake -S third_party/llama.cpp -B build-vk -DGGML_VULKAN=ON -DGGML_CUDA=OFF \
  -DCMAKE_PREFIX_PATH=$PWD/spirv-usr -DCMAKE_CXX_FLAGS="-I$PWD/spirv-usr/include"
cmake --build build-vk --target llama-server -j8

# encoder on GPU, decoder on CPU (-ngl 99 OOMs: 2 GB cannot hold weights + encode graph):
GGML_VK_VISIBLE_DEVICES=1 ./build-vk/bin/llama-server -m models/glm-ocr-q4_K_M.gguf \
  -mm models/glm-ocr-mmproj-q8_0.gguf -c 8192 -ngl 0 --port 8081
```

## Known gotchas

- Unchanged page images are KV-cache hits — cold-encode benchmarks need fresh pages (or restart the server).
- With the model warm, ~130 MB VRAM stays free; unload the model before other dGPU work.
- GLM-OCR through GGUF/Ollama is **text recognition only** — layout detection needs the upstream SDK with vLLM/SGLang on larger hardware.

## Repository layout

- `scripts/glmocr` — one-shot OCR CLI (image → text over a local Ollama server)
- `scripts/bench_page.py` — timing harness (appends to `results/`, created at runtime)
- `scripts/extract_gguf_blobs.py`, `scripts/quantize_llm.sh`, `scripts/setup_model.sh` — model and llama.cpp helpers

The full feasibility study (Pascal driver/CUDA support matrix, VRAM budget math, runtime comparison) lives in the project wiki.

## Related work

Generic GLM-OCR deployment is well covered elsewhere; this repo's niche is the legacy-Pascal/2 GB-VRAM story:

- Official: [zai-org/GLM-OCR](https://github.com/zai-org/GLM-OCR) (incl. [examples/ollama-deploy](https://github.com/zai-org/GLM-OCR/blob/main/examples/ollama-deploy/README.md)), [Ollama library entry](https://ollama.com/library/glm-ocr), [vLLM recipe](https://docs.vllm.ai/projects/recipes/en/stable/GLM/GLM-OCR.html)
- Community: [Self-hosting GLM-OCR with vLLM (DebuggerCafe)](https://debuggercafe.com/self-hosting-glm-ocr-using-vllm-document-layout-and-ocr), [r/LocalLLaMA GGUF discussion](https://www.reddit.com/r/LocalLLaMA/comments/1rq1itg/do_i_need_to_use_ollama_to_get_the_full_feature/)

## License

[MIT](LICENSE)
