# Spatial Language Benchmark

A multilingual benchmark for evaluating how well LLMs perform structured linguistic annotation of spatial expressions in **Spanish (es)**, **Basque (eu)**, and **Chinese (zh)**.

Given a sentence with a spatial expression, models must extract seven components in JSON format: `figure`, `ground`, `spatial_predicate`, `spatial_markers`, `dynamicity`, `stasis.configuration`, and `stasis.projective`.

## Pipeline

All scripts are in `new_setting/`. Step 1 offers different inference options; steps 2-8 run sequentially:

| Step | Script | Description |
|------|--------|-------------|
| 1 | `1_inference.py` | Text-only inference via **vLLM** (local GPU models) |
| 1 | `1_inference_multimodal.py` | Multimodal inference (text + image) via **OpenRouter API** |
| 1 | `1_inference_unified.py` | Single unified prompt via **OpenRouter API** |
| 1 | `1_inference_openrouter.py` | Field-by-field inference via **OpenRouter API** |
| 2 | `2_evaluate.py` | Evaluate predictions against gold standards |
| 3 | `3_visualize_performance.py` | Generate performance tables (PNG + LaTeX) |
| 4 | `4_visualize_errors.py` | Generate per-model error heatmaps |
| 5 | `5_analyze_stasis_errors.py` | Detailed stasis error analysis |
| 6 | `6_semantic_vs_grammar.py` | Surface vs. semantic accuracy comparison |
| 7 | `7_stasis_breakdown.py` | Per-primitive stasis F1 breakdown |
| 8 | `8_comparing_multimodal_vs_text.py` | Multimodal vs. text-only comparison |

## Data

Located in `new_setting/data/`:

- `sentences_{lang}.txt` -- 63 sentences per language, 189 total
- `gold_standard_{lang}.json` -- Gold annotations for each sentence
- `images/` -- PNG images for multimodal inference (63 images)

Prompts are in `new_setting/instructions/` (one JSON per annotation field + a unified prompt).

## Usage

### Step 1: Inference (choose one)

**Option A — Local models (vLLM):**
```bash
# Requires HF_TOKEN environment variable
python new_setting/1_inference.py
# Or via SLURM:
sbatch new_setting/run_vllm.sh
```

**Option B — API models (OpenRouter):**
```bash
# Requires OPENROUTER_API_KEY environment variable
python new_setting/1_inference_openrouter.py   # text-only, field-by-field
python new_setting/1_inference_unified.py      # text-only, single prompt
python new_setting/1_inference_multimodal.py   # text + image
```

### Step 2: Evaluate

```bash
python new_setting/2_evaluate.py                # default (field-by-field, OpenRouter)
python new_setting/2_evaluate.py --baseline      # large baseline models
python new_setting/2_evaluate.py --multimodal    # multimodal models
python new_setting/2_evaluate.py --unified       # unified prompt models
```

### Steps 3-8: Analysis & Visualization

```bash
python new_setting/3_visualize_performance.py
python new_setting/4_visualize_errors.py
python new_setting/5_analyze_stasis_errors.py
python new_setting/6_semantic_vs_grammar.py
python new_setting/7_stasis_breakdown.py
python new_setting/8_comparing_multimodal_vs_text.py
```

Each step supports `--baseline`, `--unified`, and `--multimodal` flags to select the evaluation mode.

## Dependencies

- `vllm`, `torch`, `transformers`, `huggingface_hub` -- Local model inference
- `openai` -- OpenRouter API client
- `pandas`, `numpy` -- Data processing
- `matplotlib`, `dataframe_image` -- Visualization

## Environment Variables

| Variable | Used by |
|----------|---------|
| `HF_TOKEN` | `1_inference.py` (HuggingFace model access) |
| `OPENROUTER_API_KEY` | `1_inference_openrouter.py`, `1_inference_unified.py`, `1_inference_multimodal.py` |

## Output Directories

| Directory | Contents |
|-----------|----------|
| `1_outputs/` | Raw model prediction JSONs |
| `2_evaluation/` | Evaluation results and summaries |
| `3_performance_tables/` | Performance tables (PNG + LaTeX) |
| `4_error_matrices/` | Error heatmap PNGs |
| `5_stasis_error_tables/` | Stasis error tables (HTML + PNG) |
| `6_grammar_vs_semantic/` | Surface vs. semantic charts and tables |
| `7_stasis_breakdown/` | Per-primitive breakdown tables |
| `8_comparison/` | Multimodal vs. text-only comparisons |
