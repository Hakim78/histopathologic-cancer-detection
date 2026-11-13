# Pathos Pro

## AI assistance for breast sentinel lymph node metastases, from the scanned slide to the signed report

*Independent engineering project · 2026 · a master's thesis grown into a complete product* <img src="docs/readme/logo.svg" width="200px" align="right" alt="Pathos Pro logo: a lens over a lymph node, its tiles lit by attention" />

[Live demo](https://huggingface.co/spaces/hakim78/Cancer_pathos_demo) | [Patch model](https://huggingface.co/hakim78/Cancer_pathos) | [Results](#results) | [Installation](#installation) | [Patch CNN study](docs/recherche/cnn-patch.md) | [Cite](#reference) | **English** · [Français](README_FR.md)

**Abstract:** Pathos Pro is a working system built end to end by one engineer. It covers whole-slide vision models,
a clinical viewer that records the pathologist's impression before showing any AI output, a copilot that answers
only with cited sources, and the MLOps chain that trains, tracks and supervises all of it. The patch classifier
reaches an AUC of 0.9979 [0.9975 ; 0.9982] on a locked PatchCamelyon test set of 33,004 patches. The whole-slide
model runs on the Apache 2.0 foundation model H-optimus-0. As a five-fold ensemble it reaches an AUC of 0.9949 on
the 129 CAMELYON16 test slides, and 0.9566 [0.9019 ; 0.9964] on 130 slides from another centre without
retraining. Pathos Pro is a research and second-read tool. It is not a certified medical device, and the
pathologist signs every decision.

<img src="docs/readme/apercu_en.svg" width="100%" alt="End-to-end flow: the slide arrives, vision analyses it, the pathologist records an impression first, the copilot answers with sources, the decision is signed; MLOps and supervision run underneath" />

## What is Pathos Pro?

- **A complete product, not a notebook**: slide intake, whole-slide analysis, review, signed decision, report and
  audit trail, all running locally from one command.
- **Whole-slide vision**: H-optimus-0 tile features pooled by gated-attention multiple instance learning (ABMIL),
  averaged over a five-fold ensemble, with the decisive tiles located on the slide.
- **Human first, by design**: the AI result stays hidden until the pathologist records an impression, and the
  journal proves the reading order. This guards against anchoring bias.
- **Sourced or silent copilot**: every sentence must cite the slide log or a reference text, or a deterministic
  validator erases it. Questions about the slide never leave the site.
- **MLOps you can audit**: every metric in MLflow points to its source file, every copilot question is traced in
  Langfuse with personal data masked, and long GPU jobs resume after a cut.
- **Licence-clean**: UNI (non-commercial) was replaced by H-optimus-0 (Apache 2.0). The cost was measured and
  documented instead of hidden.

_**Why it matters**_: France counts 1,573 pathologists in regular practice (CNOM, 1 January 2026) for
28.9 million slides a year (ministerial report, November 2024). On sentinel lymph nodes, AI assistance raised
micrometastasis sensitivity from 83.3% to 91.2% and cut the review time of micrometastases from 116 s to 61 s
([Steiner et al., *Am J Surg Pathol* 2018](https://doi.org/10.1097/PAS.0000000000001151)).

## Updates

- **11/12/2026**: The `main` branch now carries the whole product: vision, viewer, copilot, MLOps and supervision.
- **10/20/2026**: Gervis supervision: state collector, live dashboard with a 3D avatar and five daily suggestions,
  headless Claude Code agent, scheduled tasks. MLflow and Langfuse history archived to Hugging Face.
- **10/16/2026**: Robust CAMELYON17 extraction on Kaggle: one process per GPU, CSV manifests, automatic relaunch
  through the Kaggle API. 500 slides out of 500 extracted.
- **10/14/2026**: External validation on SLN-Breast with the product code and no retraining:
  AUC 0.9566 [0.9019 ; 0.9964].
- **10/12/2026**: H-optimus-0 replaces UNI in the product. The whole-slide verdict reproduces the Kaggle reference.
- **10/10/2026**: Copilot traced in Langfuse with in-app masking. General questions go to the Mistral API (EU),
  slide questions stay on site.
- **10/08/2026**: Hybrid document retrieval: FTS5, dense search, reranking, refusal threshold, 50-question benchmark.
- **10/07/2026**: Full stack in Docker on an internal network. Copilot service with a startup self-test.
- **10/04/2026**: H-optimus-0 whole-slide experiment: AUC 0.9893 ± 0.0051 over five folds at 112 µm.
- **09/15/2026**: Every scanner format read, DICOM WSI included, and a watched folder for incoming slides.
- **09/09/2026**: Master's thesis defended.

## How it works

### 1. Whole-slide vision

<img src="docs/readme/vision_en.svg" width="100%" alt="Tissue detection, tiling, H-optimus-0 features, gated attention pooling and the five-fold verdict on a stylised lymph node" />

<img src="docs/readme/attention_test_064.gif" width="330px" align="right" alt="CAMELYON16 slide test_064: H&E on one side of the slider, model attention on the other" />

- **Tiling**: Otsu tissue mask, 224 px tiles at 112 µm, a sharpness score (Laplacian variance) for every tile,
  threaded reads and fp16 inference on GPU.
- **Features**: H-optimus-0, a ViT-g/14 foundation model, gives one 1536-dimensional vector per tile.
- **Pooling**: ABMIL with gated attention weighs every tile and returns the slide score with its attention map.
- **Ensemble**: the five cross-validation folds are averaged. A configuration fingerprint refuses features
  extracted with other settings.
- **Reproducibility**: the product code reproduces the Kaggle training extraction exactly (cosine similarity 1.0),
  pinned by a golden test.
- **Patch level**: ConvNeXt-Tiny (28.3 M parameters), test-time augmentation ×5, Monte Carlo dropout, Grad-CAM and
  FAISS similar cases. See the [patch CNN study](docs/recherche/cnn-patch.md).

<sub>Right: CAMELYON16 slide test_064, H&E against model attention. This is the research model on UNI, and the
attention map is not validated against the lesion annotations.</sub>

<br clear="right"/>

### 2. Clinical viewer

<img src="docs/readme/visionneuse.gif" width="100%" alt="Real recording of the viewer: open a session, zoom, record an impression, activate assistance, read the explanation, ask the copilot, decide" />

<sub>Real recording on a demo slide: session, zoom, prior impression, assistance, explanation, copilot question, decision.</sub>

- **Worklist by case**, multi-slide cases and stains (H&E, HER2, ER, Ki67), slide readers for SVS, NDPI, MRXS,
  TIFF and DICOM WSI, and a watched folder fed by the scanner.
- **Reading tools**: measurement, point of interest, note, field capture and coverage grid. Annotations are signed
  and timestamped.
- **Assistance after impression**: lesion size in millimetres against the 0.2 mm and 2 mm thresholds, regions
  grouped by confidence, tiles to review, uncertainty, Grad-CAM and similar cases.
- **Decision**: confirm, reject or request more work, signed by the practitioner, with a timestamped audit journal.
- **Two-page A4 report, saved as PDF**: reading chronology, the system's proposal in a secondary box, the signed
  decision, sentinel node fields left for the pathologist, and full traceability. The AI never states a pN
  category, and an unsigned report carries a "NON VALIDÉ" watermark.
  [Example](rendez_vous/exemples/compte_rendu_exemple_P2_HE.pdf).
- **Declared limits on screen**, and a warning when a file carries potentially identifying metadata.

### 3. Sourced copilot

<img src="docs/readme/copilote_en.svg" width="100%" alt="A question is typed, retrieval fuses BM25 and dense search then reranks, the validator keeps sourced sentences and erases the unsourced one" />

- **Retrieval**: SQLite FTS5 (BM25) and bge-m3 dense search fused by reciprocal rank fusion, then reranked by
  bge-reranker-v2-m3. A calibrated threshold refuses questions outside the corpus.
- **Validator**: deterministic code, not a second model. Sentences without a citation are erased, and care or
  diagnostic wording must be sourced.
- **Routing**: questions about the open slide go to the on-site engine. General questions can go to the Mistral
  API, hosted in the EU, when a key is set.
- **Tools**: the copilot can centre the viewer on a tile, open the review and count journal events over a period.
- **Self-test at start-up**: the service refuses to answer if its guardrail scores fall below their minimums.

### 4. MLOps and supervision

<img src="docs/readme/mlops_en.svg" width="100%" alt="Kaggle GPUs, CSV manifests, Hugging Face Hub, MLflow, Langfuse and Gervis in a loop with automatic relaunch" />

- **GPU pipelines on Kaggle**: one process per T4, CSV manifests to resume after a cut, Hugging Face repositories
  as the source of truth, automatic relaunch through the Kaggle API.
- **Tracking**: MLflow for the vision runs, the copilot benchmarks and a model registry with licence governance.
  Langfuse traces each question, with pseudonymised users and the pathologist's feedback as a score.
- **History kept**: a weekly job exports Langfuse beyond its 30-day retention and archives MLflow to a private
  Hugging Face repository.
- **Gervis**: a collector measures every link of the chain every ten minutes. A dashboard with a 3D avatar
  presents five suggestions a day, each with its evidence. A headless Claude Code agent explains failures, and
  its "do it" buttons only run whitelisted actions.

### 5. Deployment

```mermaid
flowchart LR
    S[Scanner<br/>watched folder] --> V
    subgraph H[Hospital server: internal Docker network, no egress]
        P[Caddy proxy<br/>bound to 127.0.0.1] --> V[Viewer<br/>FastAPI :8000]
        P --> C[Copilot<br/>FastAPI :8100]
        V --> G[GPU queue<br/>H-optimus-0 + ABMIL]
        V --> J[(Audit journal<br/>SQLite)]
        C --> L[Local LLM<br/>llama.cpp]
    end
```

In the hospital profile nothing can leave the machine, even through a coding error. The Mistral route exists only
in the local launcher configuration, for general questions.

## Results

All values come from result files in the repository and from MLflow runs. No value is rounded up.

| Level | Data | Model | Metric | Value |
|:---|:---|:---|:---|---:|
| Patch | PatchCamelyon, locked test, 33,004 patches | ConvNeXt-Tiny, TTA ×5 | AUC [95% CI] | **0.9979** [0.9975 ; 0.9982] |
| Patch | PatchCamelyon, 5-fold cross-validation | ConvNeXt-Tiny | AUC | 0.9975 ± 0.0001 |
| Slide | CAMELYON16 test, 129 slides | ABMIL + UNI, research only | AUC, 5 folds | 0.9954 ± 0.0039 |
| Slide | CAMELYON16 test, 129 slides | ABMIL + H-optimus-0, 112 µm | AUC, 5 folds | 0.9893 ± 0.0051 |
| Slide | CAMELYON16 test, 129 slides | Five-fold ensemble, in the product | AUC | **0.9949** |
| Slide, external | SLN-Breast, 130 slides, 36 positive | Same ensemble, no retraining | AUC [95% CI] | **0.9566** [0.9019 ; 0.9964] |
| Slide, external | SLN-Breast, threshold 0.5 | Same ensemble | Detected · false alerts | 33/36 · 7/94 |

| Copilot | Measure | Value |
|:---|:---|---:|
| Guardrail bench v9 | Faulty sentences blocked | 21/26 |
| Guardrail bench v9 | Legitimate sentences kept | 27/27 |
| Guardrail bench v9 | Patient-care questions refused | 11/11 |
| Guardrail bench v9 | Legitimate questions handled | 10/10 |
| Hybrid retrieval with reranking | Recall@5 | 0.95 |
| Hybrid retrieval with reranking | Out-of-corpus questions refused | 10/10 |

**Uncertainty**: with Monte Carlo dropout (30 passes on 20,000 patches), reviewing the 10% most uncertain patches
catches 20.2% of the errors, an enrichment of ×2.02.

**What these numbers do not say**:
- H-optimus-0 sits 0.7 points below UNI on the same protocol, with the same sign on all five folds.
- Isolated tumour cells (under 0.2 mm) are poorly detected, and the viewer says so on screen.
- No French slide has been analysed yet. A hospital study is in preparation.
- The multicentre CAMELYON17 model is extracted but not trained, so it has no result yet.
- These are self-reported results from a single developer, without an external audit.

## Models

| Model | Level | Encoder | Licence | Access |
|:---|:---|:---|:---|:---|
| ConvNeXt-Tiny classifier, 28.3 M parameters | Patch | ImageNet initialisation | MIT | 🌐 [hakim78/Cancer_pathos](https://huggingface.co/hakim78/Cancer_pathos) |
| ABMIL, five folds, 112 µm | Slide | [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) | Apache 2.0 encoder | 🔒 private weights, on request |
| ABMIL research baseline | Slide | UNI | CC BY-NC-ND 4.0 | 🔒 research only, not in the product |

## Installation

### 1. Requirements

Python 3.12. An NVIDIA GPU is needed for whole-slide feature extraction. A CPU works with `PATHOS_CALCUL_CPU=1`,
but slowly.

### 2. Install

```bash
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git
cd histopathologic-cancer-detection
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-serveur.txt   # viewer, inference, slide readers
pip install -r requirements.txt           # training, evaluation, figures
```

### 3. Access to the models

Accept the H-optimus-0 terms on Hugging Face, then create a `.env` file at the root. It is ignored by git.

```bash
HF_TOKEN=hf_...                  # read access to H-optimus-0
MISTRAL_API_KEY=...              # optional, general questions only
COPILOTE_TRACES=langfuse         # optional, with LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST
```

### 4. Launch everything

```bash
python lancer_pathos.py                       # demo slides
python lancer_pathos.py --lames /path/slides  # your own folder
```

| Service | Address |
|:---|:---|
| Viewer | http://127.0.0.1:8000 |
| Copilot | http://127.0.0.1:8100 |
| MLflow | http://127.0.0.1:5000 |
| Gervis supervision | http://127.0.0.1:8200 |

### 5. Whole-slide verdict from the command line

```bash
python -m pathos.lame_entiere extraire slide.svs   # H-optimus-0 features saved next to the slide
python -m pathos.lame_entiere verdict slide.svs    # five-fold verdict and decisive tiles, as JSON
```

### 6. Hospital deployment

```bash
docker compose up -d                  # viewer and copilot with the extractive engine
docker compose --profile cpu up -d    # plus a local language model on CPU (llama.cpp)
```

### 7. Tests and supervision

```bash
python tests/lancer_tous.py               # unit and golden tests, then screen tests if the viewer runs
python supervision/tache.py --installer   # Windows scheduled tasks for collection, alerts, watch and archive
```

## Repository map

| Path | Content |
|:---|:---|
| `pathos/` | The product: FastAPI server, web viewer, slide readers, tiling, inference, whole-slide verdict, audit journal, GPU queue |
| `experiments/copilote_llm/` | Copilot service, validator, retrieval, guardrail bench, MLflow tracking, Langfuse archive |
| `experiments/pipeline_v2/kaggle/` | Kaggle GPU scripts: extraction, training, external validation, error sheets |
| `src/pathos/` | Clean-room v2 pipeline: per-slide Zarr store, state machine, command-line interface |
| `supervision/` | Gervis: collector, dashboard, agent, scheduled tasks |
| `evaluation_pro/` | Patch-level evaluation, result files, import of vision runs into MLflow |
| `deploiement/`, `docker-compose.yml` | Hospital stack and HTTPS demo |
| `tests/` | Unit, golden-value and Playwright screen tests |
| `docs/` | Design notes, dependency licences, the [patch CNN study](docs/recherche/cnn-patch.md), this page's animations |

## Tech stack

| Layer | Tools |
|:---|:---|
| Deep learning | PyTorch, timm, Transformers, scikit-learn, FAISS, OpenSlide, tifffile |
| Models | ConvNeXt-Tiny, H-optimus-0 (ViT-g/14), ABMIL with gated attention, Grad-CAM, Monte Carlo dropout |
| LLM and retrieval | SQLite FTS5, bge-m3, bge-reranker-v2-m3, llama.cpp, Mistral API, deterministic validator |
| Back end and interface | FastAPI, Pydantic, uvicorn, JavaScript, Canvas, Three.js |
| MLOps | MLflow, Langfuse, Hugging Face Hub, Kaggle API on 2×T4, Claude Code in headless mode |
| Deployment | Docker Compose, Caddy, internal networks, Windows Task Scheduler |
| Quality | Golden tests, Playwright, pip-audit, licence audit |

## Intended use

Pathos Pro is a research and second-read tool. It does not take part in the decision circuit, it is not a
certified medical device and it carries no CE marking. The pathologist examines the slide, decides and signs.

## License and Terms of Use

The code is released under the [MIT License](LICENSE). Models and data keep their own licences: H-optimus-0 is
Apache 2.0, UNI is CC BY-NC-ND 4.0 and is used for research only, SLN-Breast is CC BY 3.0. Dependency licences
are listed in [docs/LICENSES.md](docs/LICENSES.md). No patient data is stored in this repository.

## Acknowledgements

This work builds on the CAMELYON16 and CAMELYON17 challenges, PatchCamelyon
([Veeling et al., 2018](https://github.com/basveeling/pcam)), the SLN-Breast collection of The Cancer Imaging
Archive, [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) by Bioptimus, attention-based MIL
([Ilse et al., 2018](https://arxiv.org/abs/1802.04712)), and the [Mahmood Lab](https://github.com/mahmoodlab)'s
UNI and CLAM work, whose README conventions this page follows.

## Reference

```bibtex
@software{djaalal2026pathos,
  author = {Djaalal, Hakim},
  title  = {Pathos Pro: AI assistance for breast sentinel lymph node metastasis detection},
  year   = {2026},
  url    = {https://github.com/Hakim78/histopathologic-cancer-detection}
}
```

<p align="center"><img src="docs/readme/logo.svg" width="72px" alt="Pathos Pro" /></p>
