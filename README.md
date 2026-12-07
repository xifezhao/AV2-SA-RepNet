# AV2-SA-RepNet

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard: AV2 v1.0.0](https://img.shields.io/badge/Standard-AOMedia%20AV2%20v1.0.0-brightgreen.svg)](https://av2.aomedia.org/v1.0.0/)
[![Bit-Exact: x86 / ARM64 / CUDA](https://img.shields.io/badge/Bit--Exact%20MD5-x86--64%20%7C%20ARM64%20%7C%20CUDA-orange.svg)](#3-cross-platform-bit-exactness--sb256-tiling)
[![Status: Under Review](https://img.shields.io/badge/Manuscript-Under%20Review%20(IEEE%20TCSVT)-yellow.svg)](#publication-status--preprint)

Official open-source implementation, pretrained bit-exact `.av2rep` quantized weights, and standalone zero-float C++17 / CUDA integer inference engines for:

> **Syntax-Aware Re-Parameterized Neural Post-Filtering for AV2: Algorithm Design and Bit-Exact Implementation Considerations**  
> **Xiaofei Zhao**, *Member, IEEE* (IEEE Circuits and Systems Society Member; Corresponding Author; ORCID: [0000-0003-0772-8240](https://orcid.org/0000-0003-0772-8240); `xifizhao@gmail.com`), and **Yunqi Su** (`suyunqi@lzpuvt.edu.cn`)  
> School of Artificial Intelligence and Information Engineering, Lanzhou Petrochemical University of Vocational Technology, Lanzhou 730060, China  
> School of Automation and Electrical Engineering, Lanzhou Jiaotong University, Lanzhou 730070, China

### Publication Status & Preprint

> **Notice:** The accompanying manuscript is currently **under peer review** for the *Special Section on the AV2 Video Coding Standard* in *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)* and has **not yet been formally published**.  
> - **Preprint / DOI:** Pending arXiv posting / IEEE Xplore indexing (the permanent arXiv ID and IEEE DOI will be linked here immediately upon availability).  
> - **Code & Artifact Release:** [`v1.0.0`](https://github.com/xifezhao/AV2-SA-RepNet/releases/tag/v1.0.0) (archived with SHA-256 integrity manifests in [`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt)).

---

## Key Highlights

- **100% AV2 v1.0.0 Bitstream-Compliant (Pre-FGS Hook):** Positioned strictly out-of-loop between normative Loop Restoration (§7.20) and optional Film Grain Synthesis (§7.21.7) without modifying the Decoded Picture Buffer (DPB), preserving artistic film grain semantics and eliminating online encoder backpropagation.
- **Native 4:2:0 Space-to-Depth & 16-Channel $4\times 4$ AV2 Syntax Manifold:** Operates directly in $2^{-B}$-normalized $\frac{H}{2}\times\frac{W}{2}$ polyphase space conditioned on a quarter-resolution ($1/16$ pixel rate, $3.3\%$–$13.1\%$ of total MACs) syntax encoder capturing local quantizer, logarithmic EOB, physical-footprint Semi-Decoupled Partitioning (SDP) divergence, upstream Deblocking/CDEF/CCSO/LR filter states, and six categorical embeddings ($119$ params).
- **Provable $\text{INT32}$ Accumulator Non-Overflow (Theorem 1):** Normalization-free 5-branch re-parameterization folded prior to Stage-3 hybrid $\text{W8A8}/\text{A16}$ QAT, paired with a transcendental-free `SimpleGate`, a saturation-safe three-branch bit-shift operator $\mathcal{R}_{\text{shift}}$, and per-channel $\ell_1$ Tail weight projection guaranteeing every $\text{INT32}$ accumulator remains strictly below $2^{30.32} < 2^{31}-1$ regardless of hardware reduction order (empirically verified peak: **$2^{24.17}$**, whereas uniform $\text{INT16}$ overflows at **$2^{31.40}$**).
- **100% Cross-Platform Bit-Exact Decode-Equivalence:** Identical 10-bit YUV cryptographic checksum (`MD5: 16b5e54ce8b39d609862ad603d6ecb20`) verified across **x86-64 AVX2**, **Apple Silicon ARM64 NEON**, and **NVIDIA CUDA** integer reference kernels, with zero tile-boundary seam error ($\Delta\text{PSNR} = 0.000\text{ dB}$) under $\text{SB256}$ streaming ($r_{\text{Halo}} = 2N + 6$, inline on-chip SRAM **$77.2\text{--}271.0\text{ kB}$**).

---

## Pretrained Bit-Exact Weights & Complexity Tiers

All four deployed hybrid $\text{W8A8}/\text{A16}$ quantized models (`.av2rep`, total 237 KB) and their Theorem 1 accumulator margin certificates are included directly in [`weights/`](weights/):

| Spatial Tier | $(C, N)$ | Nominal MACs/px | Deployed Params | Weight File (`.av2rep`) | Inline $\text{SB256}$ SRAM | Decoupled SRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tier-Micro-S`** | $(24, 4)$ | $3,012.0$ | $17.2\text{K}$ | [`weights/Tier-Micro-S/Tier-Micro-S.av2rep`](weights/Tier-Micro-S/Tier-Micro-S.av2rep) (21 KB) | $77.2\text{ kB}$ | $84.1\text{ kB}$ |
| **`Tier-UL-S`** | $(32, 4)$ | $4,688.0$ | $24.4\text{K}$ | [`weights/Tier-UL-S/Tier-UL-S.av2rep`](weights/Tier-UL-S/Tier-UL-S.av2rep) (29 KB) | $100.0\text{ kB}$ | $106.8\text{ kB}$ |
| **`Tier-BAL-S`** | $(48, 7)$ | $14,844.0$ | $67.6\text{K}$ | [`weights/Tier-BAL-S/Tier-BAL-S.av2rep`](weights/Tier-BAL-S/Tier-BAL-S.av2rep) (78 KB) | $236.8\text{ kB}$ | $243.9\text{ kB}$ |
| **`Tier-HQ-S`** | $(64, 6)$ | $21,840.0$ | $97.0\text{K}$ | [`weights/Tier-HQ-S/Tier-HQ-S.av2rep`](weights/Tier-HQ-S/Tier-HQ-S.av2rep) (109 KB) | $271.0\text{ kB}$ | $278.0\text{ kB}$ |

### Artifact Download Integrity (`SHA-256`)

To verify the cryptographic integrity of all downloaded `.av2rep` weights, Theorem 1 margin certificates, and empirical result JSONs (distinct from the **MD5** checksum used below to verify cross-platform decoded 10-bit YUV bit-exactness), run:

```bash
# Linux
sha256sum -c weights/SHA256SUMS.txt
# macOS
shasum -a 256 -c weights/SHA256SUMS.txt
```

| Weight Artifact | SHA-256 Digest |
| :--- | :--- |
| `weights/Tier-Micro-S/Tier-Micro-S.av2rep` | `a43472973b734e82156aa2cd1272bc5c10c9291d77da11026c89d92668551d4d` |
| `weights/Tier-UL-S/Tier-UL-S.av2rep` | `af03e77d9432dd0e4f0b0fc69baeb0dc19e26400322bd9c413877cb10f2733d9` |
| `weights/Tier-BAL-S/Tier-BAL-S.av2rep` | `be0239fd72dea160a1bc013a21ef086e3512cbe4ec3317afffb972fea1a356d1` |
| `weights/Tier-HQ-S/Tier-HQ-S.av2rep` | `6a1dee99cd8e2d6b1c7c1c87d0ead897550b63fa67db4dbe3786e342b19645aa` |

---

## Main AOM-CTC v9.0 Results (AVM v1.0.0 Anchor, 318 Bitstreams)

### 1. Pixel Fidelity vs. Same-Anchor Open-Source Baselines (Metadata Included)

| Method (Same AVM v1.0.0 Anchor) | Params | MACs/px | Precision & Determinism | AI PSNR-Y / APSNR | RA PSNR-Y / APSNR | LD PSNR-Y / APSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NAFNet-Light` (ECCV'22 + scalar QP) | 69.6K | 14,504 | FP32 (Non-Det.) | `+0.01% / -0.11%` | `+0.20% / +0.12%` | `+0.24% / +0.14%` |
| `VVC-LOP-Style` (JVET LOP4-style + scalar QP) | 65.3K | 16,254 | FP32 (Non-Det.) | `-0.03% / -0.07%` | `+0.17% / +0.13%` | `+0.22% / +0.18%` |
| **`AV2-SA-RepNet (Tier-Micro-S)`** | **17.2K** | **3,012** | **Hybrid W8A8/A16 (Bit-Exact)** | **`-0.56% / -0.62%`** | **`-0.13% / -0.17%`** | **`-0.11% / -0.17%`** |
| **`AV2-SA-RepNet (Tier-UL-S)`** | **24.4K** | **4,688** | **Hybrid W8A8/A16 (Bit-Exact)** | **`-0.64% / -0.69%`** | **`-0.19% / -0.24%`** | **`-0.19% / -0.24%`** |
| **`AV2-SA-RepNet (Tier-BAL-S)`** | **67.6K** | **14,844** | **Hybrid W8A8/A16 (Bit-Exact)** | **`-0.57% / -0.63%`** | **`-0.09% / -0.13%`** | **`-0.07% / -0.11%`** |
| **`AV2-SA-RepNet (Tier-HQ-S)`** | **97.0K** | **21,840** | **Hybrid W8A8/A16 (Bit-Exact)** | **`-0.58% / -0.64%`** | **`-0.09% / -0.14%`** | **`-0.06% / -0.12%`** |

### 2. Perceptual Evaluation (`libvmaf v3.2.0`) & Perceptual-Aware RDO Gate (`Tier-BAL-S`)

| RA Evaluation Mode (Same Fixed-Point Weights) | 4K (A1) VMAF / NEG | 1080p (A2) VMAF / NEG | SD/HD (A3–A5) VMAF / NEG | **RA Overall VMAF / NEG** |
| :--- | :---: | :---: | :---: | :---: |
| MSE-Only RDO Gate ($\eta_t^{\text{MSE}}$) | `-1.66% / -1.37%` | `-1.66% / -1.36%` | `+2.47% / +1.62%` | `+0.82% / +0.58%` |
| **Perceptual-Aware RDO Gate ($\eta_t^{\text{perc}}$)** | **`-1.81% / -1.47%`** | **`-1.90% / -1.49%`** | **`+0.06% / +0.03%`** | **`-0.52% / -0.43%`** |

### 3. Cross-Platform Bit-Exactness & SB256 Tiling

| Target Platform / Tiling Mode (`Tier-BAL-S`, $r_{\text{Halo}} = 20\text{ px}$) | Peak $|\mathbf{Acc}|$ | Max 10-bit Diff vs. Full-Frame | Output YUV MD5 Checksum |
| :--- | :---: | :---: | :---: |
| x86-64 AVX2 C++17 (`av2_repnet_cli`, Full-Frame & SB256) | $2^{24.17}$ | `0` (`0.000 dB`) | `16b5e54ce8b39d609862ad603d6ecb20` |
| Apple Silicon ARM64 NEON C++17 (`av2_repnet_cli`, Full-Frame & SB256) | $2^{24.17}$ | `0` (`0.000 dB`) | `16b5e54ce8b39d609862ad603d6ecb20` |
| NVIDIA L4 CUDA Integer Reference (`av2_repnet_cuda_ref`, Full-Frame & SB256) | $2^{24.17}$ | `0` (`0.000 dB`) | `16b5e54ce8b39d609862ad603d6ecb20` |

Full empirical JSON records are available in [`results/`](results/).

---

## Quick Start

### 1. Python Environment & Invariant Tests

```bash
git clone https://github.com/xifezhao/AV2-SA-RepNet.git
cd AV2-SA-RepNet
pip install -e .
pytest tests/test_all_invariants.py -v
```

`tests/test_all_invariants.py` mathematically verifies:
- Exact 5-branch `AV2-RepBlock` algebraic folding equivalence (`max_abs_err < 1e-6`),
- Physical-footprint 4:2:0 SDP divergence indicator $\mathbb{I}_{\text{SDP}}$,
- Saturation-safe three-branch bit-shift operator $\mathcal{R}_{\text{shift}}$ across $\Delta s > 0, = 0, < 0$,
- Theorem 1 $\ell_1$ weight projection bound ($\|\widehat{\mathbf{W}}_c\|_1 \le 2^{15}$) and global $\text{INT32}$ non-overflow ceiling ($< 2^{30.32}$),
- Closed-form MACs/px, Halo radius $r_{\text{Halo}} = 2N + 6$, and Dual-Mode $\text{SB256}$ SRAM formulas.

### 2. Standalone Zero-Float C++17 & CUDA Integer Engine

```bash
# Build CPU bit-exact integer CLI (x86-64 AVX2 or ARM64 NEON)
cmake -S cpp_engine -B cpp_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_engine/build -j

# Optional: also build bit-exact CUDA integer reference kernel (requires CUDA Toolkit)
cmake -S cpp_engine -B cpp_engine/build -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA_REF=ON
cmake --build cpp_engine/build -j

# Run bit-exact inference (Full-Frame vs. SB256 tiled with r_Halo=20)
./cpp_engine/build/av2_repnet_cli \
  --weights weights/Tier-BAL-S/Tier-BAL-S.av2rep \
  --in_yuv input_10bit_420.yuv --width 1920 --height 1080 \
  --s_cont syntax_cont.bin --s_cat syntax_cat.bin \
  --tile_size 256 --halo 20 --out_yuv output_sb256.yuv
```

### 3. Reproducing Training, Pinned Dependencies & Dataset Licenses

#### Pinned Reference Software Versions

To prevent anchor drift across upstream updates, build scripts pin exact release tags (and support explicit commit-hash pinning via `AVM_COMMIT` / `VMAF_GIT_REF`):

| Dependency | Pinned Version / Tag | Mandatory Build / Config Flags | Script |
| :--- | :--- | :--- | :--- |
| **AOMedia AVM** | `research-v1.0.0` (overrideable via `AVM_COMMIT`) | `-DCMAKE_BUILD_TYPE=Release -DCONFIG_ZERO_OFFSET_BITUPSHIFT=1` | [`scripts/build_avm_v1.sh`](scripts/build_avm_v1.sh) |
| **Netflix `libvmaf`** | `v3.2.0` (`aom_ctc` v7.0 preset) | `vmaf_v0.6.1.json`, `vmaf_v0.6.1neg.json`, `float_ssim`, `ciede`, `cambi` | [`scripts/colab/gpu_prep.py`](scripts/colab/gpu_prep.py) |
| **C++ / CUDA Engine** | CMake ≥ 3.16, C++17 | `-DBUILD_CUDA_REF=ON` (optional CUDA Toolkit) | [`cpp_engine/CMakeLists.txt`](cpp_engine/CMakeLists.txt) |

#### Dataset Licenses & Usage Compliance

| Dataset / Source | License | Role in This Repository |
| :--- | :--- | :--- |
| **Xiph.org Derf's Test Media Collection** (`media.xiph.org`) | Publicly redistributable open test media (BSD-like / CC per-clip terms; verify individual sequence terms on Xiph.org) | Used for natural-video training & evaluation (Classes A1–A5) of all distributed `.av2rep` weights (`scripts/prepare_public_datasets.py`) |
| **Synthetic Screen Content & Animation** (`Class B1/B2`) | **MIT License** (programmatically generated by this repo) | Used for screen-content / synthetic training & evaluation (`scripts/prepare_public_datasets.py`) |
| **BVI-DVC** (University of Bristol, optional) | **CC BY-NC-SA 4.0 (Non-Commercial, ShareAlike)** | **Not** used to train the distributed MIT-licensed `.av2rep` weights. Optional pipeline support (`scripts/prepare_bvidvc_corpus.py`) is provided for academic non-commercial research only; users opting into BVI-DVC must strictly comply with CC BY-NC-SA 4.0. |

#### Reproduction Commands

- **Build pinned AVM v1.0.0 anchor**: `bash scripts/build_avm_v1.sh` (or `AVM_COMMIT=<sha> bash scripts/build_avm_v1.sh`)
- **Prepare open-license Xiph + synthetic corpus**: `python3 scripts/prepare_public_datasets.py`
- **Optional non-commercial BVI-DVC pipeline (CC BY-NC-SA 4.0)**: `python3 scripts/prepare_bvidvc_corpus.py`
- **Three-stage training (Stage 1–2 FP32 + Fold + Stage 3 Hybrid QAT)**: `python3 scripts/colab/train_tiers_full.py`
- **Full AOM-CTC v9.0 + `libvmaf v3.2.0` evaluation**: `python3 scripts/colab/full_eval.py`
- **Same-anchor external baselines (`NAFNet-Light`, `VVC-LOP-Style`) & Perceptual RDO Gate**: see [`scripts/colab/run_baselines_and_perc_gate.py`](scripts/colab/run_baselines_and_perc_gate.py), [`scripts/colab/run_perc_gate_only.py`](scripts/colab/run_perc_gate_only.py), and [`notebooks/av2_baselines_and_perc_gate.ipynb`](notebooks/av2_baselines_and_perc_gate.ipynb).

---

## Repository Structure

```text
AV2-SA-RepNet/
├── av2_repnet/          # Core PyTorch architecture, 16-ch syntax manifold, QAT, and CTC metrics
├── cpp_engine/          # Zero-float C++17 integer CLI (AVX2/NEON) & CUDA integer reference kernel
├── configs/             # YAML configurations for 4 tiers, 12 ablations, AOM-CTC v9.0, and 3-stage QAT
├── weights/             # Pretrained bit-exact .av2rep weights & Theorem 1 margin certificates (4 tiers)
├── results/             # Verified empirical JSON outputs (CTC BD-rate, baselines, perceptual gate)
├── scripts/             # AVM build, dataset prep, training, evaluation, and Colab scripts
├── notebooks/           # Interactive Colab notebook for baselines & perceptual gate reproduction
├── tests/               # Automated unit tests for folding, R_shift, Theorem 1, and SRAM models
├── CITATION.cff         # Standardized GitHub citation metadata
└── LICENSE              # MIT License
```

---

## Citation

The accompanying manuscript is currently **under peer review** at *IEEE Transactions on Circuits and Systems for Video Technology* (not yet published). Please cite this software release as follows until the formal IEEE DOI / arXiv preprint ID is assigned (we will update this BibTeX entry immediately upon publication):

```bibtex
@misc{zhao2026av2sarepnet,
  author       = {Xiaofei Zhao and Yunqi Su},
  title        = {Syntax-Aware Re-Parameterized Neural Post-Filtering for {AV2}: Algorithm Design and Bit-Exact Implementation Considerations},
  year         = {2026},
  howpublished = {Manuscript under peer review for the Special Section on the AV2 Video Coding Standard, IEEE Transactions on Circuits and Systems for Video Technology; software and quantized weights v1.0.0 available at \url{https://github.com/xifezhao/AV2-SA-RepNet}},
  note         = {Unpublished manuscript under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
