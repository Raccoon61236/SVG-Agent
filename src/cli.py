"""
Command-Line Interface for Brand-Aware LLM-to-SVG Marketing Agent
Example:
  python src/cli.py --prompt "Summer promo for Kyoto Bloom Matcha" \
    --headline "Iced Uji Matcha" --subhead "Whisked fresh daily." \
    --cta "Order Now" --out outputs/custom_banner.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brand_rag import BrandRAGIndex  # noqa: E402
from svg_generator import BrandSVGAgent, load_dotenv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an on-brand SVG marketing banner from a natural-language brief."
    )
    parser.add_argument("--prompt", required=True, help="Natural-language campaign brief (used by Brand RAG).")
    parser.add_argument("--headline", required=True, help="Main headline text on the banner.")
    parser.add_argument("--subhead", default="", help="Optional subheadline copy.")
    parser.add_argument("--cta", required=True, help="Call-to-action button text.")
    parser.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "custom_banner.svg"),
        help="Output path for the generated .svg file.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    rag = BrandRAGIndex.from_json(ROOT / "data" / "brand_guidelines.json")
    agent = BrandSVGAgent(rag)

    result = agent.generate_with_brand_rag(
        campaign_id="cli_custom",
        prompt=args.prompt,
        headline=args.headline,
        subhead=args.subhead,
        cta=args.cta,
        simulate_repair_demo=False,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result.svg_markup, encoding="utf-8")

    ev = result.eval_result
    print(f"Mode:            {'LIVE LLM (' + agent.model + ')' if agent.is_live else 'OFFLINE DEMO'}")
    print(f"Matched Brand:   {result.retrieved_brand_id} (RAG score={result.retrieval_score})")
    print(f"Brand Score:     {ev.overall_score}/100 (Palette={ev.palette_compliance*100:.0f}%, Fonts={ev.font_compliance*100:.0f}%)")
    print(f"Critic Repairs:  {result.repair_iterations}")
    print(f"Saved SVG to:    {out_path}")


if __name__ == "__main__":
    main()
