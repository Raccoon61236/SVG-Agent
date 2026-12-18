# Brand-Aware LLM-to-SVG Marketing Agent & Evaluation Pipeline (This project is still in progress!)

An end-to-end AI marketing prototype that converts natural-language campaign briefs into **on-brand, editable `<svg>` vector banners** using **Brand Guideline RAG** and a **programmatic critic/self-repair evaluation loop**.

Works out of the box in **free offline demo mode**, or connect any OpenAI-compatible API key via `.env` for live LLM generation.

---

## How to Use It (3 Ways)

### 1. Interactive Web Studio (Best for Non-Coders & Live Demos!)
Launch the local web app and open it in Chrome/Edge:
```powershell
python src/web_app.py
# Open http://127.0.0.1:8088 in your browser
```
- Browse indexed brand kits with visual hex-color swatches and fonts.
- Type **your own campaign brief, headline, subhead, and CTA** (or click a 1-click preset).
- Compare **v2 Brand-RAG + Critic Repair** side-by-side against **v1 Baseline (No RAG)** with live compliance metrics.
- Click **Download `.svg`** to save the editable vector banner (opens directly in Chrome, Figma, or Illustrator).

### 2. Command-Line Generator (For Scripts & Automation)
Generate a custom on-brand `.svg` banner in one command:
```powershell
python src/cli.py --prompt "Summer promo for Kyoto Bloom Matcha" --headline "Iced Uji Matcha" --subhead "Whisked fresh daily in Central." --cta "Order Now" --out outputs/my_banner.svg
```

### 3. Automated Benchmark & Unit Tests (For AI Engineering & Evaluation)
```powershell
# Run unit + Web Studio integration tests
python tests/test_pipeline.py

# Run the 6-campaign benchmark + build side-by-side outputs/gallery.html
python src/run_eval.py
```

*(Optional Live LLM Mode)* Copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and re-run any of the 3 entrypoints above.

---

## Architecture

```text
User Input (Web Studio / CLI / Eval Dataset)
        │
        ▼
[1. Hybrid Brand RAG (src/brand_rag.py)]
   TF-IDF cosine similarity + keyword/entity boost over structured brand kits
   (approved hex palettes, typography, tone of voice, design constraints)
        │
        ▼
[2. Structured LLM-to-SVG Generator (src/svg_generator.py)]
   Generates clean 800x420 `<svg>` markup grounded in retrieved brand rules
   (supports live OpenAI-compatible APIs via `.env` + deterministic offline mode)
        │
        ▼
[3. Programmatic SVG Critic & Self-Repair Loop (src/svg_evaluator.py)]
   Parses XML DOM -> audits hex palette %, font compliance %, viewBox bounds, copy
   If score < 95%, feeds exact structured violations back to repair automatically!
```

---

## Benchmark Summary (`data/eval_campaigns.json`, 20 Campaigns × 10 Brands)

| Pipeline | Brand RAG Acc | XML Valid | Palette Compliance | Font Compliance | Layout In-Bounds | Avg Brand Score |
|---|---:|---:|---:|---:|---:|---:|
| `v1_baseline_no_rag` | 0.0% | 100.0% | 2.9% | 0.0% | 100.0% | 36.1 / 100 |
| `v2_brand_rag_repaired` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0 / 100** |

---

## Project Structure

- `web/index.html` — Interactive Brand-Aware SVG Studio frontend (no build step required).
- `src/web_app.py` — Local HTTP server exposing `/`, `/api/brands`, and `/api/generate`.
- `src/cli.py` — Command-line generator for custom `.svg` banners.
- `src/brand_rag.py` — Hybrid TF-IDF cosine + keyword brand guideline retriever (`Pydantic` + `NumPy` + `scikit-learn`).
- `src/svg_evaluator.py` — XML/DOM SVG validator checking hex palette compliance, typography, `viewBox` layout bounds, and copy completeness.
- `src/svg_generator.py` — Structured LLM→SVG generator with live API + offline demo modes and critic-driven self-repair.
- `src/run_eval.py` — Automated A/B benchmark runner + side-by-side HTML SVG gallery builder.
- `data/brand_guidelines.json` — 10 structured customer brand kits across diverse industries (palettes, fonts, tone, layout rules).
- `data/eval_campaigns.json` — 20 benchmark campaign prompts (2 per brand, also powering the Web Studio's dynamic preset picker).
- `tests/test_pipeline.py` — Automated `unittest` suite covering RAG accuracy, XML/brand violation detection, self-repair, and Web Studio API endpoints.
