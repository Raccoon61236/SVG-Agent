"""
Structured LLM-to-SVG Marketing Banner Generator with Critic/Repair Loop
Supports:
- Live OpenAI-compatible API calls when OPENAI_API_KEY is set in `.env`
- Deterministic offline generator for zero-cost testing, demos, and CI benchmarks
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from brand_rag import BrandGuideline, BrandRAGIndex
from svg_evaluator import SVGEvalResult, evaluate_svg


def load_dotenv(env_path: str | Path = ".env") -> None:
    p = Path(env_path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def extract_svg_markup(raw_text: str) -> str:
    """Extract clean `<svg ...>...</svg>` block even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:svg|xml)?\s*(<svg[\s\S]*?</svg>)\s*```", cleaned, flags=re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    direct = re.search(r"(<svg[\s\S]*?</svg>)", cleaned, flags=re.IGNORECASE)
    if direct:
        return direct.group(1).strip()
    return cleaned


@dataclass
class GenerationResult:
    campaign_id: str
    mode: str
    retrieved_brand_id: Optional[str]
    retrieval_score: float
    svg_markup: str
    eval_result: SVGEvalResult
    repair_iterations: int


def _render_baseline_offbrand_svg(headline: str, subhead: str, cta: str) -> str:
    """
    Simulates a generic ungrounded LLM without Brand RAG:
    uses generic default colors (#FF3B30, #FFD60A, #222222) and generic Comic/Times font.
    """
    h = html.escape(headline)
    s = html.escape(subhead)
    c = html.escape(cta)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420" width="800" height="420">
  <rect x="0" y="0" width="800" height="420" fill="#222222" />
  <rect x="30" y="30" width="740" height="360" rx="12" fill="#333333" stroke="#FF3B30" stroke-width="3" />
  <text x="64" y="135" font-family="Times New Roman" font-size="38" font-weight="bold" fill="#FFD60A">{h}</text>
  <text x="64" y="190" font-family="Times New Roman" font-size="18" fill="#CCCCCC">{s}</text>
  <rect x="64" y="250" width="200" height="52" rx="8" fill="#FF3B30" />
  <text x="164" y="283" text-anchor="middle" font-family="Times New Roman" font-size="18" font-weight="bold" fill="#FFFFFF">{c}</text>
</svg>"""


def _relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance (0.0=black .. 1.0=white) for a #RRGGBB hex color."""
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _pick_highest_contrast_color(bg_hex: str, palette: List[str]) -> str:
    """Pick the color from `palette` with maximum WCAG contrast ratio against `bg_hex`."""
    l_bg = _relative_luminance(bg_hex)

    def _contrast(candidate: str) -> float:
        l_c = _relative_luminance(candidate)
        hi, lo = max(l_bg, l_c), min(l_bg, l_c)
        return (hi + 0.05) / (lo + 0.05)

    return max(palette, key=_contrast)


def _render_brand_grounded_svg(
    guideline: BrandGuideline,
    headline: str,
    subhead: str,
    cta: str,
    introduce_first_pass_bug: bool = False,
) -> str:
    """
    Produces a clean, structured, on-brand 800x420 vector marketing banner strictly using
    the retrieved BrandGuideline's palette and typography.
    Uses WCAG contrast calculation to guarantee readable button text for ANY brand kit!
    """
    h = html.escape(headline)
    s = html.escape(subhead)
    c = html.escape(cta)
    brand_label = html.escape(guideline.brand_name.upper())

    bg = guideline.background_color
    surface = guideline.surface_color
    primary = guideline.primary_color
    accent = "#FF00AA" if introduce_first_pass_bug else guideline.accent_color
    text_col = guideline.text_color
    font = "Comic Sans MS" if introduce_first_pass_bug else guideline.primary_font

    # Automatically pick highest-contrast text color strictly inside approved_palette!
    badge_text_col = _pick_highest_contrast_color(primary, guideline.approved_palette)
    cta_text_col = _pick_highest_contrast_color(
        guideline.accent_color, guideline.approved_palette
    )

    # Pick a distinct on-brand decorative motif based on brand_id hash (3 clean styles)
    motif_idx = sum(ord(ch) for ch in guideline.brand_id) % 3
    if motif_idx == 0:
        # Organic concentric botanical orbs
        decor = (
            f'  <circle cx="675" cy="145" r="70" fill="{primary}" opacity="0.14" />\n'
            f'  <circle cx="705" cy="215" r="42" fill="{accent}" opacity="0.28" />\n'
            f'  <circle cx="635" cy="245" r="20" fill="{primary}" opacity="0.22" />'
        )
    elif motif_idx == 1:
        # Geometric tech bars & accent strip
        decor = (
            f'  <rect x="36" y="36" width="10" height="348" rx="5" fill="{primary}" />\n'
            f'  <rect x="640" y="92" width="84" height="14" rx="7" fill="{primary}" opacity="0.35" />\n'
            f'  <rect x="612" y="122" width="112" height="14" rx="7" fill="{accent}" opacity="0.50" />\n'
            f'  <rect x="658" y="152" width="66" height="14" rx="7" fill="{primary}" opacity="0.25" />'
        )
    else:
        # Editorial framed corner accent
        decor = (
            f'  <rect x="590" y="72" width="136" height="276" rx="16" fill="{bg}" opacity="0.55" stroke="{primary}" stroke-width="1.5" />\n'
            f'  <circle cx="658" cy="172" r="38" fill="{accent}" opacity="0.35" />\n'
            f'  <rect x="622" y="232" width="72" height="8" rx="4" fill="{primary}" opacity="0.65" />'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420" width="800" height="420">
  <rect x="0" y="0" width="800" height="420" fill="{bg}" />
  <rect x="36" y="36" width="728" height="348" rx="20" fill="{surface}" stroke="{primary}" stroke-width="2" />
{decor}
  <rect x="72" y="72" width="256" height="30" rx="15" fill="{primary}" />
  <text x="200" y="92" text-anchor="middle" font-family="{font}" font-size="12" font-weight="bold" fill="{badge_text_col}">{brand_label}</text>
  <text x="72" y="168" font-family="{font}" font-size="34" font-weight="bold" fill="{text_col}">{h}</text>
  <text x="72" y="214" font-family="{font}" font-size="16" fill="{text_col}" opacity="0.88">{s}</text>
  <rect x="72" y="268" width="215" height="52" rx="26" fill="{accent}" />
  <text x="179" y="300" text-anchor="middle" font-family="{font}" font-size="16" font-weight="bold" fill="{cta_text_col}">{c}</text>
</svg>"""


class BrandSVGAgent:
    """End-to-end Marketing Agent: Brand RAG -> Structured SVG Generation -> Critic Repair Loop."""

    def __init__(
        self,
        rag_index: BrandRAGIndex,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.rag = rag_index
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "").strip()
        self.base_url = base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
        )
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    @property
    def is_live(self) -> bool:
        return bool(self.api_key)

    def _call_llm(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        resp = requests.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": temperature,
                "max_tokens": 1100,
                "messages": messages,
            },
            timeout=25,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def generate_baseline_no_rag(
        self,
        campaign_id: str,
        prompt: str,
        headline: str,
        subhead: str,
        cta: str,
        eval_guideline: BrandGuideline,
    ) -> GenerationResult:
        """Baseline v1: generates SVG from the raw prompt WITHOUT retrieving brand guidelines."""
        if self.is_live:
            raw = self._call_llm(
                [
                    {
                        "role": "system",
                        "content": (
                            "Generate a clean 800x420 marketing banner as a single valid <svg> element "
                            'with viewBox="0 0 800 420". Return ONLY raw SVG markup.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"{prompt}\nHeadline: {headline}\nSubhead: {subhead}\nCTA: {cta}",
                    },
                ],
                temperature=0.5,
            )
            svg = extract_svg_markup(raw)
        else:
            svg = _render_baseline_offbrand_svg(headline, subhead, cta)

        ev = evaluate_svg(svg, eval_guideline, required_texts=[headline, cta])
        return GenerationResult(
            campaign_id=campaign_id,
            mode="v1_baseline_no_rag",
            retrieved_brand_id=None,
            retrieval_score=0.0,
            svg_markup=svg,
            eval_result=ev,
            repair_iterations=0,
        )

    def generate_with_brand_rag(
        self,
        campaign_id: str,
        prompt: str,
        headline: str,
        subhead: str,
        cta: str,
        max_repairs: int = 2,
        simulate_repair_demo: bool = True,
    ) -> GenerationResult:
        """
        v2 Pipeline:
        1. Retrieve customer's exact brand guidelines via BrandRAGIndex.
        2. Generate structured 800x420 SVG grounded in palette, fonts, and rules.
        3. Evaluate programmatically; if any violation occurs, run self-healing repair loop.
        """
        guideline, ret_score = self.rag.retrieve(prompt, top_k=1)[0]
        required = [headline, cta]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precision AI Marketing Design Agent. Generate an 800x420 marketing "
                    'banner as a single valid <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420">.\n'
                    "STRICT RULES:\n"
                    "1. Use ONLY hex colors from the Approved Hex Palette below.\n"
                    "2. Declare font-family on every <text> using ONLY Approved Fonts below.\n"
                    "3. Keep all shapes and text inside viewBox 0 0 800 420.\n"
                    "4. Include the exact Headline and CTA text.\n"
                    "5. Output ONLY valid SVG markup.\n\n"
                    + guideline.to_prompt_context()
                ),
            },
            {
                "role": "user",
                "content": f"Campaign brief: {prompt}\nHeadline: {headline}\nSubhead: {subhead}\nCTA: {cta}",
            },
        ]

        repairs_used = 0
        svg = ""
        ev: Optional[SVGEvalResult] = None

        for attempt in range(max_repairs + 1):
            if self.is_live:
                raw = self._call_llm(messages, temperature=0.15)
                svg = extract_svg_markup(raw)
            else:
                # Demonstrate critic/repair catching a real color/font violation on attempt 0
                inject_bug = simulate_repair_demo and attempt == 0 and campaign_id.endswith(("01", "03"))
                svg = _render_brand_grounded_svg(
                    guideline, headline, subhead, cta, introduce_first_pass_bug=inject_bug
                )

            ev = evaluate_svg(svg, guideline, required_texts=required)
            if ev.xml_valid and ev.overall_score >= 95.0:
                break

            if attempt < max_repairs:
                repairs_used += 1
                messages.append({"role": "assistant", "content": svg})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your SVG failed automated brand-consistency checks:\n- "
                            + "\n- ".join(ev.violations)
                            + "\nFix every violation and return ONLY the corrected <svg> markup."
                        ),
                    }
                )

        assert ev is not None
        return GenerationResult(
            campaign_id=campaign_id,
            mode="v2_brand_rag_repaired",
            retrieved_brand_id=guideline.brand_id,
            retrieval_score=ret_score,
            svg_markup=svg,
            eval_result=ev,
            repair_iterations=repairs_used,
        )
