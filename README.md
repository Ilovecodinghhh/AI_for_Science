# AI for Science: Diffusion Models for Climate/Meteorological Downscaling

## Research Focus

This repository collects and organizes research papers on **generative AI (particularly diffusion models) applied to meteorological and climate downscaling** — the task of producing high-resolution weather/climate fields from coarse-resolution inputs (e.g., ERA5 reanalysis, GCM outputs).

**Time range:** 2017–2026  
**Core topic:** Diffusion-based statistical downscaling of meteorological variables

---

## Repository Structure

```
AI_for_Science/
├── README.md                      ← This file
├── *.pdf                          ← 11 original source papers (PDFs)
├── markdown_output/               ← Full MinerU markdown conversions (original papers)
├── trimmed_md/                    ← References-removed versions (easier to read)
├── snowball_papers/               ← 13 related papers found via snowball method
│   ├── *.pdf                      ← Downloaded PDFs
│   ├── markdown/                  ← Full MinerU markdown conversions
│   └── trimmed/                   ← References-removed versions
├── paper_analysis_summary.json    ← Structured analysis of themes & keywords
├── extracted_refs.json            ← Extracted references from source papers
└── process_pdfs.py                ← MinerU processing script
```

---

## Source Papers (11 original publications)

| # | Paper | Year | Journal/Venue | Key Contribution |
|---|-------|------|---------------|-----------------|
| 1 | Exploring Topography Downscaling Methods for Hyper-Resolution Land Surface Modeling | 2024 | JGR Atmospheres | Systematic comparison of topography downscaling methods for high-resolution land surface models |
| 2 | A Diffusion Framework for Temperature Fields Reconstruction With Embedded Vertical Dynamics | 2025 | JGR Atmospheres | Diffusion model for 3D temperature field reconstruction with vertical atmospheric dynamics |
| 3 | MODS: Multi-Source Observations Conditional Diffusion Model for Meteorological State Downscaling | 2025 | Under review | Fuses geostationary + polar-orbit satellite + topography data as conditions for diffusion-based ERA5 downscaling |
| 4 | Satellite Observations Guided Diffusion Model (SGD) for Accurate Meteorological States at Arbitrary Resolution | 2025 | arXiv | First to use satellite brightness temperature as condition in diffusion-based meteorological downscaling |
| 5 | Efficient Kilometer-Scale Precipitation Downscaling | 2026 | JGR ML & Computation | Computationally efficient approach to km-scale precipitation downscaling |
| 6 | High-resolution meteorology with climate change impacts from global climate model data using generative ML | 2025 | Comm. Earth & Env. | CorrDiff: Residual corrective diffusion for km-scale atmospheric downscaling with climate change signals |
| 7 | Diffusion model-based probabilistic downscaling for 180-year East Asian climate reconstruction | 2024 | npj Clim. Atmos. Sci. | Probabilistic historical climate reconstruction using diffusion models |
| 8 | MetaSD: A unified framework for scalable downscaling of meteorological variables in diverse situations | 2024 | Nature-related | Meta-learning approach for generalizable downscaling across variables and regions |
| 9 | Fast, scale-adaptive and uncertainty-aware downscaling of Earth system model fields with generative ML | 2024 | Nature Geoscience-related | Score-based diffusion for ESM downscaling with built-in uncertainty quantification |
| 10 | High-Resolution Climate Projections Using Diffusion-Based Downscaling of a Lightweight Climate Emulator | 2024 | Workshop/Conference | Combines lightweight climate emulator with diffusion downscaling for projections |
| 11 | Using deep learning to generate key variables in global mitigation scenarios | 2024 | Nature Clim. Change-related | DL to emulate Integrated Assessment Model outputs for climate policy scenarios |

---

## Snowball Papers (13 related papers from references)

| # | Paper | Year | Role in Field |
|---|-------|------|---------------|
| 1 | Residual Corrective Diffusion Modeling for Km-scale Atmospheric Downscaling (CorrDiff) | 2024 | Key competitor — NVIDIA's approach to km-scale downscaling |
| 2 | Can AI be enabled to dynamical downscaling? Latent diffusion to mimic COSMO | 2024 | Bridge between dynamical & statistical downscaling |
| 3 | Emerging AI-based weather prediction models as downscaling tools | 2024 | Survey/analysis of using AI weather models for downscaling |
| 4 | Observation-guided meteorological field downscaling at station scale | 2024 | Station-scale benchmark and method |
| 5 | Satellite observations guided diffusion model (SGD) | 2025 | Precursor to MODS — satellite-conditioned diffusion |
| 6 | IceDiff: Sea ice forecasting with generative diffusion | 2024 | Extension of diffusion to sea ice domain |
| 7 | PostCast: Generalized postprocessing for precipitation nowcasting | 2024 | Diffusion for precipitation post-processing |
| 8 | Pangu-Weather: 3D High-Resolution Weather Forecasting | 2023 | Major AI weather model (context) |
| 9 | GraphCast: Skillful medium-range global weather forecasting | 2023 | DeepMind's AI weather model (context) |
| 10 | FourCastNet: Global Data-driven High-resolution Weather Forecasting | 2022 | NVIDIA's Fourier-based weather model (context) |
| 11 | Score-Based Generative Modeling through SDEs | 2021 | Foundational method — theoretical basis for score-based diffusion |
| 12 | High-Resolution Image Synthesis with Latent Diffusion Models | 2022 | Foundational — Stable Diffusion/LDM architecture |
| 13 | GenCast: Diffusion-based ensemble forecasting | 2023 | DeepMind's probabilistic weather forecasting with diffusion |

---

## Key Research Themes & Keywords

### Core Methods
- Denoising Diffusion Probabilistic Models (DDPM)
- Score-based generative models / Stochastic Differential Equations (SDE)
- Conditional diffusion models
- Latent diffusion models (LDM)
- Residual/corrective diffusion

### Applications
- Statistical downscaling (coarse → fine resolution)
- Climate model output post-processing
- Meteorological field reconstruction
- Precipitation super-resolution
- Temperature field generation
- Historical climate reconstruction

### Key Techniques
- Cross-attention conditioning (satellite/multi-source)
- Guided sampling (classifier-free & classifier-guided)
- Uncertainty quantification via ensemble sampling
- Meta-learning for generalization
- Scale-adaptive architectures
- Multi-modal fusion (satellite + reanalysis + topography)

### Data Sources
- ERA5 reanalysis (ECMWF)
- Satellite observations (GridSat, AMSU-A, HIRS, MHS)
- GCM/ESM outputs (CMIP6)
- Station observations
- Topography (GEBCO, DEM)

---

## Methodology: How This Was Built

### Step 1: PDF to Markdown Conversion
- Used **MinerU** (v3.1.6) cloud API to convert all PDFs to structured markdown
- Preserves equations, tables, and figures
- Reference sections trimmed for readability

### Step 2: Keyword & Theme Extraction
- Manually reviewed abstracts and introductions of all 11 source papers
- Identified cross-cutting themes and frequently-cited foundational works

### Step 3: Snowball Method
- Extracted references (2017–2026) from all 11 source papers
- Identified most-cited papers appearing across multiple source papers
- Cross-referenced with arXiv for open-access versions
- Downloaded and processed 13 key related papers

### Step 4: Verification
- All papers verified to exist with correct titles, authors, and years
- No hallucinated papers — every entry has a corresponding PDF in this repository
- Year range strictly 2017–2026

---

## How to Use This Repository

### For Literature Review
1. Start with `trimmed_md/` — read the source papers without reference clutter
2. Use this README's tables to understand the landscape
3. Dive into `snowball_papers/trimmed/` for deeper context on specific methods

### For Understanding the Field
The research progresses roughly as:
1. **Foundational** (2020-2022): DDPM, Score-SDE, Latent Diffusion — general generative methods
2. **AI Weather Models** (2022-2023): Pangu, GraphCast, FourCastNet — showed DL can compete with NWP
3. **Downscaling with Diffusion** (2023-2025): CorrDiff, SGD, MODS, MetaSD — applying diffusion specifically to downscaling
4. **Current Frontier** (2025-2026): Multi-source conditioning, arbitrary resolution, uncertainty-aware, station-scale guidance

### Key Open Questions
- How to maintain physical consistency in generated fields?
- How to handle extreme events (tails of distribution)?
- How to validate generative downscaling against dynamical downscaling?
- How to efficiently scale to global km-resolution?
- How to incorporate temporal coherence?

---

## Processing Notes

- **MinerU API**: Used OpenXLab MinerU cloud API for PDF→MD conversion
- **Reference trimming**: Regex-based detection of "References" sections, removed to reduce context length by 10-60%
- **arXiv downloads**: All snowball papers sourced from arXiv (open access)
- **No fabricated content**: All paper metadata verified against actual PDFs

---

## Quick Start for Future Sessions

```bash
# Structure overview
find . -name "*.md" -path "*/trimmed*" | sort  # All readable papers
cat paper_analysis_summary.json | python3 -m json.tool  # Themes & keywords
```

For continuing this research:
1. Check `extracted_refs.json` for more papers to chase
2. The snowball can be extended — many 2023-2024 papers in references haven't been downloaded
3. Consider adding papers on: GAN-based downscaling, transformer-based approaches, specific variable studies (wind, humidity)
