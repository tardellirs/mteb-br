<div align="center">

# MTEB-BR

**Massive Text Embedding Benchmark for Brazilian Portuguese**

[![Leaderboard](https://img.shields.io/badge/🤗-Leaderboard-yellow)](https://huggingface.co/spaces/MTEB-BR/leaderboard)
[![Results](https://img.shields.io/badge/🤗-Dataset-blue)](https://huggingface.co/datasets/MTEB-BR/mteb-pt-results)
[![Org](https://img.shields.io/badge/🤗-MTEB--BR-green)](https://huggingface.co/MTEB-BR)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21087217.svg)](https://doi.org/10.5281/zenodo.21087217)
[![License: Apache 2.0](https://img.shields.io/badge/License_(code)-Apache_2.0-blue)](LICENSE)
[![License: CC-BY-4.0](https://img.shields.io/badge/License_(results)-CC--BY--4.0-orange)](https://creativecommons.org/licenses/by/4.0/)

</div>

A public benchmark for evaluating text embedding models on **native Brazilian Portuguese**, built as a thin extension on top of the [`mteb`](https://github.com/embeddings-benchmark/mteb) library.

**Live leaderboard**: <https://huggingface.co/spaces/MTEB-BR/leaderboard>

## Versions

| Version | Tasks | Models | Where |
|---|---|---|---|
| **MTEB-BR (por, v1)**: current | 21 | **201**: 175 on all 21 tasks (152 open-weight + 23 commercial APIs), plus 26 search-only models (22 late-interaction, 3 static sparse, BM25) | [Live leaderboard](https://huggingface.co/spaces/MTEB-BR/leaderboard) · being upstreamed to `mteb` ([#5936](https://github.com/embeddings-benchmark/mteb/pull/5936)) |
| Paper version | 22 | 93: 73 open-weight + 20 commercial APIs | [arXiv 2607.04581](https://arxiv.org/abs/2607.04581) · [paper leaderboard](https://mteb-br-leaderboard.static.hf.space/paper-v0/index.html) · this package (tag [`paper-v0`](https://github.com/tardellirs/mteb-br/tree/paper-v0)) |

v1 drops PortuLexRRIP, pins newer dataset revisions, embeds all documents in the clustering tasks (the paper version used mteb's default subsample), and keeps only single-specialty labels in MedPTClustering. The build scripts for the sampled v1 datasets are in the `mteb` PR (`scripts/data/`). The code in this repository is the **paper version**. Once v1 is merged into `mteb`, it will be available directly as `mteb.get_benchmark("MTEB-BR (por, v1)")`.

### Known issues in the paper version

The paper-version scores of three models come from broken runs under transformers v5 and understate those models. Use their v1 scores instead.

| Model | What went wrong in the paper run | Mean change in v1 (16 non-clustering tasks) |
|---|---|---|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Revision `bf3bf13` has no `tokenizer_class`, so the tokenizer loads as `BertTokenizer` and most Portuguese words become `<unk>`. The model repo fixed this in `e8f8c21`. | +0.30 |
| `intfloat/e5-mistral-7b-instruct` | transformers v5 ignores `add_eos_token` in `tokenizer_config.json`, so `</s>` was not appended and last-token pooling used the wrong token. | +0.20 |
| `nvidia/llama-embed-nemotron-8b` | Ran at revision `aa3b43a` through the generic Sentence Transformers wrapper instead of the model's own loader. | +0.31 |

In MedPTClustering, the paper version (and the first v1 revision) has two overlapping clusters, "Psicólogo" and "Psicólogo, Psicanalista", because MedPT lists every specialty of the answering professional. v1 keeps only single-specialty labels (revision `5c0c9474`, "Nutricionista" replaces the duplicate), and all leaderboard models were re-run on it.

`rufimelo/Legal-BERTimbau-sts-large` also scores higher in v1 (+0.10) with the same revision and loader; we have not found the cause yet. As a result, the paper's statement that the 22-task mean ranges from 0.248 (paraphrase-multilingual-MiniLM-L12-v2) to 0.682 is wrong, and so are the ranks of these models. An erratum will follow in the next arXiv revision. Reported in [#2](https://github.com/tardellirs/mteb-br/issues/2).

## What it is

- **21 tasks** (v1; 22 in the paper version) from **native** PT-BR sources — created or mined in Portuguese, **no machine translation**
- **7 MTEB task-types**: Classification, Multi-label Classification, Pair Classification, STS, Clustering, Retrieval, Reranking
- **201 models** on the live leaderboard — open-weight **and** commercial-API models
- Per-task scores, per-query parquets, and reproduction scripts all public

The suite spans domains including hate speech, toxicity, fact-checking, legal, medical, financial, scientific, encyclopedic, and programming text. See [`HEADLINE_TASKS`](mteb_pt/__init__.py).

## Quickstart

Install the package directly from GitHub:

```bash
pip install git+https://github.com/tardellirs/mteb-br.git
```

Evaluate any model on a single MTEB-BR task:

```python
import mteb_pt.register   # registers the tasks with the global mteb registry
import mteb

model = mteb.get_model("intfloat/multilingual-e5-large-instruct")
task  = mteb.get_task("HateBR")
mteb.evaluate(model, tasks=[task])
```

Or run the **full 22-task suite** in one command (resumable; spot / block-volume friendly):

> **Note:** this package runs the **paper version** (22 tasks; 15 of them pinned to older dataset revisions than v1). Its scores are **not comparable** with the live v1 leaderboard. To get a model on the leaderboard, see [Submit a new model](#submit-a-new-model).

```bash
python scripts/run_mteb_por_v2.py intfloat/multilingual-e5-large-instruct
```

Re-running the same command **resumes**: finished `(model, task)` pairs are skipped (`overwrite_strategy="only-missing"`). Point `HF_HOME` and `MTEB_CACHE` at a persistent volume to survive spot preemption without re-downloading. See the script header for the full setup.

Compute the **paired-bootstrap p-value** between two model evaluations:

```bash
python examples/compute_bootstrap_ci.py \
    --results-a ./results/intfloat__multilingual-e5-large-instruct \
    --results-b ./results/Qwen__Qwen3-Embedding-8B
```

## Package layout

```
mteb_pt/
├── __init__.py                       # HEADLINE_TASKS (22) + TASKS_BY_CATEGORY map
├── register.py                       # side-effect: registers the tasks with mteb
├── stats.py                          # bootstrap CIs + paired significance helpers
└── tasks/
    ├── classification/por/           # HateBR, ToxSynPT, FactckBr, PortuLexRRIP
    ├── multilabel_classification/por/ # BrighterEmotion
    ├── pair_classification/por/      # AssinRTE, InferBR
    ├── sts/por/                      # AssinSTS  (+ Assin2STS upstream)
    ├── clustering/por/               # WikipediaPTCategories, MedPT, JurisTCU-P2P,
    │                                 #   SciELO, StackoverflowPt
    ├── retrieval/por/                # Quati, JurisTCU, BRTaxQAR, FaQuADIR,
    │                                 #   MedPTRetrieval, FaqBacen
    └── reranking/por/                # QuatiReranking, JurisTCUReranking

scripts/
└── run_mteb_por_v2.py                # full 22-task suite, resumable (spot/block-volume aware)

examples/
├── quickstart.py                     # 1 model × 1 task smoke test
└── compute_bootstrap_ci.py           # paired-bootstrap p-value between two models

tests/
└── test_register.py                  # smoke tests: all 22 tasks resolve via mteb.get_task
```

## Task suite (22 tasks)

Each task wrapper pins its source dataset to a specific revision SHA. All sources are native PT-BR (no machine translation). v1 uses the same tasks **except PortuLexRRIP**.

| Task | Type | Source |
|---|---|---|
| [HateBR](https://huggingface.co/datasets/franciellevargas/HateBR) | Classification | Vargas et al. 2022 — hate speech |
| [ToxSynPT](https://huggingface.co/datasets/AKCIT/ToxSyn-PT) | Classification | AKCIT — toxicity (synthesized in PT) |
| [FactckBrClassification](https://huggingface.co/datasets/MTEB-BR/factckbr) | Classification | FACTCK.BR fact-check claims |
| [PortuLexRRIP](https://huggingface.co/datasets/eduagarcia/PortuLex_benchmark) | Classification | PortuLex — legal rhetorical-role identification (8-way) |
| [BrighterEmotionMultilabelClassification](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) | Multi-label Classification | BRIGHTER (multi-emotion) |
| [AssinRTE](https://huggingface.co/datasets/nilc-nlp/assin) | Pair Classification (NLI) | Real et al. 2020 |
| [InferBR](https://huggingface.co/datasets/hapaxlegomenon/InferBR) | Pair Classification (NLI) | Rodrigues et al. 2024 |
| [AssinSTS](https://huggingface.co/datasets/nilc-nlp/assin) | STS | Real et al. 2020 |
| [Assin2STS](https://huggingface.co/datasets/nilc-nlp/assin2) | STS | ASSIN 2 (NILC) — *upstream mteb* |
| [WikipediaPTCategoriesClusteringP2P](https://huggingface.co/datasets/MTEB-BR/wikipedia-categories) | Clustering | Wikipedia-derived (this benchmark) |
| [MedPTClustering](https://huggingface.co/datasets/AKCIT/MedPT) | Clustering | AKCIT — medical |
| [JurisTCUClusteringP2P](https://huggingface.co/datasets/MTEB-BR/juristcu-clustering) | Clustering | TCU rulings (this benchmark) |
| [SciELOClusteringP2P](https://huggingface.co/datasets/MTEB-BR/scielo-clustering) | Clustering | SciELO abstracts (this benchmark) |
| [StackoverflowPtClustering](https://huggingface.co/datasets/MTEB-BR/stackoverflow-clustering) | Clustering | Stack Overflow em Português (CC-BY-SA) |
| [Quati](https://huggingface.co/datasets/MTEB-BR/quati-50k) | Retrieval | Bueno et al. 2024 — [unicamp-dl/quati](https://huggingface.co/datasets/unicamp-dl/quati) (50k subsample) |
| [JurisTCU](https://huggingface.co/datasets/LeandroRibeiro/JurisTCU) | Retrieval | Ribeiro et al. — TCU rulings |
| [BRTaxQAR](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R) | Retrieval | UNICAMP-DL — tax law QA |
| [FaQuADIR](https://huggingface.co/datasets/MTEB-BR/faquad-ir) | Retrieval | Sayama et al. 2019 — higher-education FAQ |
| [MedPTRetrieval](https://huggingface.co/datasets/AKCIT/MedPT) | Retrieval | AKCIT — medical |
| [FaqBacenRetrieval](https://huggingface.co/datasets/MTEB-BR/faq-bacen) | Retrieval | Banco Central do Brasil FAQ |
| [QuatiReranking](https://huggingface.co/datasets/MTEB-BR/quati-reranking) | Reranking | Bueno et al. 2024 — BM25 hard negatives |
| [JurisTCUReranking](https://huggingface.co/datasets/MTEB-BR/juristcu-reranking) | Reranking | TCU rulings — BM25 hard negatives |

If you cite a specific task, please cite its **original source** alongside this benchmark.

## Submit a new model

**We run every model ourselves** on MTEB-BR (por, v1), so all leaderboard numbers come from one pipeline with the same pinned dataset revisions. You don't need to send result files.

Open a [GitHub issue](https://github.com/tardellirs/mteb-br/issues/new?template=submit-model.yml) or a [discussion on the results dataset](https://huggingface.co/datasets/MTEB-BR/mteb-pt-results/discussions/new) with:

1. the model id (and revision, if not `main`);
2. how to load it: prompts/instructions, pooling, max length, `trust_remote_code`, extra packages;
3. the license;
4. the training data, in particular whether any MTEB-BR source dataset was used.

Results computed with this package or `scripts/run_mteb_por_v2.py` use the paper version and **cannot be merged into the live leaderboard**. Once v1 is merged into `mteb`, `mteb.get_benchmark("MTEB-BR (por, v1)")` will reproduce the leaderboard setup directly. Closed-API models are accepted; we run them against the vendor's official endpoint.

## Propose a new task

A task is a candidate for inclusion if it:
- Sources its data from **native** PT-BR (not machine-translated)
- Has a clear license that permits research use
- Discriminates across embedding models (i.e. not degenerate)

Open an [issue using the task proposal template](https://github.com/tardellirs/mteb-br/issues/new?template=propose-task.yml) describing the dataset, license, size, and discrimination evidence.

## Maintainer

**Tardelli Stekel** — IFSP, São Paulo, Brazil
Email: <stekel@ifsp.edu.br>

Contributions, corrections, and discussion all welcome via Issues or HF Discussions.

## Citation

If you use MTEB-BR, please cite the paper:

```bibtex
@misc{stekel2026mtebbr,
  title         = {{MTEB-BR}: A Text Embedding Benchmark for {B}razilian {P}ortuguese},
  author        = {Stekel, Tardelli Ronan Coelho},
  year          = {2026},
  eprint        = {2607.04581},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2607.04581}
}
```

If you use a specific task, please also cite its original dataset (each task's `bibtex_citation` in `mteb_pt/tasks/`).

The archived software release is available on Zenodo: [10.5281/zenodo.21087217](https://doi.org/10.5281/zenodo.21087217).

## License

- Benchmark code: Apache-2.0
- Results dataset: CC-BY-4.0
- Individual task datasets: see each dataset's original license (linked in the task table above)
- Models evaluated: see each model card

## Acknowledgments

Built on top of the [`mteb`](https://github.com/embeddings-benchmark/mteb) library (Muennighoff et al., 2023). The multilingual sub-benchmark methodology follows MMTEB (Enevoldsen et al., 2025). Task datasets contributed by their original authors — see the [Task suite](#task-suite-22-tasks) table for sources and citations.
