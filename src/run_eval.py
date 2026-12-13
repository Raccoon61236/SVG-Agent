"""
End-to-End Evaluation Benchmark & Visual SVG Gallery Generator
Run: python src/run_eval.py

Compares:
  - v1_baseline_no_rag       (generic LLM output without Brand RAG)
  - v2_brand_rag_repaired    (Brand RAG + structured SVG prompt + critic repair loop)

Outputs:
  - Console scoreboard (Retrieval Accuracy, XML Validity, Palette Compliance, Font Compliance, Overall Score)
  - Saved SVG files in outputs/
  - Interactive side-by-side preview in outputs/gallery.html
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brand_rag import BrandGuideline, BrandRAGIndex  # noqa: E402
from svg_generator import BrandSVGAgent, GenerationResult, load_dotenv  # noqa: E402


def summarize_results(results: List[GenerationResult], expected_ids: List[str]) -> Dict[str, float]:
    n = len(results)
    xml_pct = 100.0 * sum(1 for r in results if r.eval_result.xml_valid) / n
    palette_pct = 100.0 * sum(r.eval_result.palette_compliance for r in results) / n
    font_pct = 100.0 * sum(r.eval_result.font_compliance for r in results) / n
    layout_pct = 100.0 * sum(1 for r in results if r.eval_result.layout_in_bounds) / n
    avg_score = sum(r.eval_result.overall_score for r in results) / n
    ret_acc = (
        100.0
        * sum(1 for r, exp in zip(results, expected_ids) if r.retrieved_brand_id == exp)
        / n
    )
    repairs = sum(r.repair_iterations for r in results)
    return {
        "retrieval_acc": ret_acc,
        "xml_valid_pct": xml_pct,
        "palette_pct": palette_pct,
        "font_pct": font_pct,
        "layout_pct": layout_pct,
        "avg_score": avg_score,
        "repairs": repairs,
    }


def write_gallery_html(
    out_dir: Path,
    campaigns: List[dict],
    v1_results: List[GenerationResult],
    v2_results: List[GenerationResult],
) -> Path:
    cards: List[str] = []
    for camp, r1, r2 in zip(campaigns, v1_results, v2_results):
        cards.append(
            f"""
            <section class="campaign">
              <h2>{html.escape(camp['id'])}: {html.escape(camp['headline'])}</h2>
              <p class="prompt">{html.escape(camp['prompt'])}</p>
              <div class="grid">
                <div class="card">
                  <div class="meta bad">v1 Baseline (No RAG) — Score: {r1.eval_result.overall_score:.1f}/100 | Palette: {r1.eval_result.palette_compliance*100:.0f}% | Fonts: {r1.eval_result.font_compliance*100:.0f}%</div>
                  <div class="svg-wrap">{r1.svg_markup}</div>
                </div>
                <div class="card">
                  <div class="meta good">v2 Brand-RAG + Critic Repair ({r2.repair_iterations} repair) — Score: {r2.eval_result.overall_score:.1f}/100 | Palette: {r2.eval_result.palette_compliance*100:.0f}% | Fonts: {r2.eval_result.font_compliance*100:.0f}%</div>
                  <div class="svg-wrap">{r2.svg_markup}</div>
                </div>
              </div>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Brand-Aware LLM-to-SVG Benchmark Gallery</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 28px; max-width: 1280px; margin-inline: auto; }}
    h1 {{ color: #38bdf8; margin-top: 0; }}
    .campaign {{ background: #131c31; border: 1px solid #2a3a5c; border-radius: 14px; padding: 18px; margin-bottom: 22px; }}
    .prompt {{ color: #94a3b8; font-size: 0.92rem; margin-top: 4px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
    .card {{ background: #0b1120; border: 1px solid #2a3a5c; border-radius: 10px; padding: 12px; }}
    .meta {{ font-size: 0.84rem; font-weight: 700; margin-bottom: 10px; padding: 6px 10px; border-radius: 6px; }}
    .meta.bad {{ background: #450a0a; color: #fecaca; }}
    .meta.good {{ background: #064e3b; color: #a7f3d0; }}
    .svg-wrap svg {{ width: 100%; height: auto; border-radius: 8px; display: block; }}
  </style>
</head>
<body>
  <h1>Brand-Aware LLM-to-SVG Agent — Before vs. After Gallery</h1>
  <p style="color:#94a3b8;">Generated automatically by <code>src/run_eval.py</code> comparing ungrounded baseline SVGs against Brand-RAG + programmatic critic-repaired SVGs.</p>
  {"".join(cards)}
</body>
</html>"""
    gallery_path = out_dir / "gallery.html"
    gallery_path.write_text(doc, encoding="utf-8")
    return gallery_path


def main() -> None:
    load_dotenv(ROOT / ".env")
    rag = BrandRAGIndex.from_json(ROOT / "data" / "brand_guidelines.json")
    agent = BrandSVGAgent(rag)
    campaigns = json.loads((ROOT / "data" / "eval_campaigns.json").read_text(encoding="utf-8"))
    guideline_by_id: Dict[str, BrandGuideline] = {g.brand_id: g for g in rag.guidelines}

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_results: List[GenerationResult] = []
    v2_results: List[GenerationResult] = []
    expected_ids: List[str] = []

    for camp in campaigns:
        cid = camp["id"]
        exp_id = camp["expected_brand_id"]
        expected_ids.append(exp_id)
        gt_guideline = guideline_by_id[exp_id]

        r1 = agent.generate_baseline_no_rag(
            cid, camp["prompt"], camp["headline"], camp["subhead"], camp["cta"], gt_guideline
        )
        r2 = agent.generate_with_brand_rag(
            cid, camp["prompt"], camp["headline"], camp["subhead"], camp["cta"]
        )
        v1_results.append(r1)
        v2_results.append(r2)

        (out_dir / f"{cid}_v1_baseline.svg").write_text(r1.svg_markup, encoding="utf-8")
        (out_dir / f"{cid}_v2_onbrand.svg").write_text(r2.svg_markup, encoding="utf-8")

    s1 = summarize_results(v1_results, expected_ids)
    s2 = summarize_results(v2_results, expected_ids)
    gallery = write_gallery_html(out_dir, campaigns, v1_results, v2_results)

    print(f"Mode: {'LIVE LLM API (' + agent.model + ')' if agent.is_live else 'OFFLINE DETERMINISTIC DEMO'}")
    print("=" * 94)
    print(
        f"{'Pipeline':<24} | {'RAG Acc':>7} | {'XML%':>6} | {'Palette%':>8} | "
        f"{'Font%':>6} | {'Layout%':>7} | {'Score':>7} | {'Repairs':>7}"
    )
    print("-" * 94)
    for name, s in [("v1_baseline_no_rag", s1), ("v2_brand_rag_repaired", s2)]:
        print(
            f"{name:<24} | {s['retrieval_acc']:>6.1f}% | {s['xml_valid_pct']:>5.1f}% | "
            f"{s['palette_pct']:>7.1f}% | {s['font_pct']:>5.1f}% | {s['layout_pct']:>6.1f}% | "
            f"{s['avg_score']:>6.1f} | {int(s['repairs']):>7d}"
        )
    print("=" * 94)
    print(f"Saved {len(campaigns) * 2} SVG assets + visual gallery -> {gallery}")


if __name__ == "__main__":
    main()
