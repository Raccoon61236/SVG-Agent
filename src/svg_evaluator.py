"""
Programmatic SVG & Brand-Consistency Evaluation Framework
Parses generated `<svg>` XML and scores 4 objective dimensions:
1. XML & viewBox Validity
2. Brand Hex-Color Palette Compliance (% of fill/stroke hex colors in approved palette)
3. Brand Typography Compliance (% of text font-family declarations in approved fonts)
4. Layout Bounds & Copy Completeness (shapes inside viewBox + headline & CTA present)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from brand_rag import BrandGuideline

HEX_COLOR_RE=re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")


class SVGEvalResult(BaseModel):
    xml_valid: bool
    has_viewbox: bool
    palette_compliance: float=Field(...,ge=0.0,le=1.0)
    font_compliance: float=Field(...,ge=0.0,le=1.0)
    layout_in_bounds: bool
    copy_present: bool
    overall_score: float=Field(...,ge=0.0,le=100.0)
    off_brand_colors: List[str]=Field(default_factory=list)
    off_brand_fonts: List[str]=Field(default_factory=list)
    violations: List[str]=Field(default_factory=list)


def _normalize_hex(hex_str:str) -> str:
    h=hex_str.strip().upper()
    if len(h)==4:  # expand #RGB -> #RRGGBB
        h="#"+"".join(ch*2 for ch in h[1:])
    return h


def _parse_viewbox(raw_vb: Optional[str]) -> Optional[Tuple[float,float,float,float]]:
    if not raw_vb:
        return None
    parts=raw_vb.replace(","," ").split()
    if len(parts)!=4:
        return None
    try:
        vals=tuple(float(xx) for xx in parts)
        if vals[2]<=0 or vals[3]<=0:
            return None
        return vals  # type: ignore[return-value]
    except ValueError:
        return None

def _strip_ns(tag: str) -> str:
    return tag.split("}",1)[-1] if "}" in tag else tag

def evaluate_svg(svg_text:str,guideline: BrandGuideline,required_texts: Optional[List[str]]=None) -> SVGEvalResult:
    violations: List[str]=[]
    try:
        root=ET.fromstring(svg_text.strip())
    except ET.ParseError as ex:
        return SVGEvalResult(
            xml_valid=False,
            has_viewbox=False,
            palette_compliance=0.0,
            font_compliance=0.0,
            layout_in_bounds=False,
            copy_present=False,
            overall_score=0.0,
            violations=[f"Invalid XML/SVG syntax: {ex}"],
        )
    if _strip_ns(root.tag).lower()!="svg":
        violations.append(f"Root tag must be <svg>, got <{root.tag}>.")

    vb=_parse_viewbox(root.attrib.get("viewBox"))
    has_viewbox=vb is not None
    if not has_viewbox:
        violations.append("Missing or invalid viewBox attribute on <svg>.")

    approved_hex={_normalize_hex(c) for c in guideline.approved_palette}
    approved_fonts={f.strip().lower() for f in guideline.approved_fonts}

    used_colors: List[str]=[]
    off_brand_colors: List[str]=[]
    used_fonts: List[str]=[]
    off_brand_fonts: List[str]=[]
    all_text_content: List[str]=[]
    layout_in_bounds=has_viewbox

    for elem in root.iter():
        tag=_strip_ns(elem.tag).lower()
        # 1. Color audit across fill, stroke, and inline style
        for attr in ("fill", "stroke", "stop-color", "style"):
            val=elem.attrib.get(attr,"")
            for match in HEX_COLOR_RE.findall(val):
                norm=_normalize_hex(match)
                used_colors.append(norm)
                if norm not in approved_hex and norm not in off_brand_colors:
                    off_brand_colors.append(norm)
        # 2. Typography audit on <text> / <tspan>
        if tag in {"text", "tspan"}:
            ff=elem.attrib.get("font-family")
            if ff:
                # Primary declared font before comma fallback
                primary_ff=ff.split(",")[0].strip().strip("'\"")
                used_fonts.append(primary_ff)
                if primary_ff.lower() not in approved_fonts and primary_ff not in off_brand_fonts:
                    off_brand_fonts.append(primary_ff)
            if elem.text:
                all_text_content.append(elem.text.strip())

        # 3. Layout bounds check against viewBox
        if vb is not None and tag in {"rect", "text", "circle"}:
            vb_x,vb_y,vb_w,vb_h=vb
            try:
                if tag=="rect":
                    x=float(elem.attrib.get("x",0))
                    y=float(elem.attrib.get("y",0))
                    w=float(elem.attrib.get("width",0))
                    h=float(elem.attrib.get("height",0))
                    if x<vb_x-1 or y<vb_y-1 or (x+w)>(vb_x+vb_w+1) or (y+h)>(vb_y+vb_h+1):
                        layout_in_bounds=False
                        violations.append(f"<rect> ({x},{y},{w}x{h}) overflows viewBox {vb}.")
                elif tag=="text":
                    x=float(elem.attrib.get("x",0))
                    y=float(elem.attrib.get("y",0))
                    if x<vb_x or x>vb_x+vb_w or y<vb_y or y>vb_y+vb_h:
                        layout_in_bounds=False
                        violations.append(f"<text> anchor ({x},{y}) falls outside viewBox {vb}.")
                elif tag=="circle":
                    cx=float(elem.attrib.get("cx",0))
                    cy=float(elem.attrib.get("cy",0))
                    r=float(elem.attrib.get("r",0))
                    if (cx-r)<vb_x-1 or (cy-r)<vb_y-1 or (cx+r)>(vb_x+vb_w+1) or (cy+r)>(vb_y+vb_h+1):
                        layout_in_bounds=False
                        violations.append(f"<circle> ({cx},{cy},r={r}) overflows viewBox {vb}.")
            except ValueError:
                pass

    # Palette compliance score
    if not used_colors:
        palette_compliance=0.0
        violations.append("SVG contains no hex colors.")
    else:
        compliant_color_hits=sum(1 for c in used_colors if c in approved_hex)
        palette_compliance=compliant_color_hits/len(used_colors)
        if off_brand_colors:
            violations.append(
                f"Off-brand hex colors detected: {off_brand_colors}. "
                f"Allowed palette: {guideline.approved_palette}.")
    # Font compliance score
    if not used_fonts:
        font_compliance=0.0
        violations.append(f"No font-family declared on <text> elements. Allowed: {guideline.approved_fonts}.")
    else:
        compliant_font_hits=sum(1 for f in used_fonts if f.lower() in approved_fonts)
        font_compliance=compliant_font_hits/len(used_fonts)
        if off_brand_fonts:
            violations.append(
                f"Off-brand fonts detected: {off_brand_fonts}. Allowed: {guideline.approved_fonts}."
            )
    # Campaign copy completeness check
    joined_copy=" ".join(all_text_content).lower()
    copy_present=True
    for req in required_texts or []:
        if req.strip().lower() not in joined_copy:
            copy_present=False
            violations.append(f"Missing required campaign text: {req!r}")

    # Weighted Brand Consistency Score (0 - 100)
    score=(
        15.0*(1.0 if has_viewbox else 0.0)
        +40.0*palette_compliance
        +25.0*font_compliance
        +10.0*(1.0 if layout_in_bounds else 0.0)
        +10.0*(1.0 if copy_present else 0.0)
    )
    return SVGEvalResult(
        xml_valid=True,
        has_viewbox=has_viewbox,
        palette_compliance=round(palette_compliance,4),
        font_compliance=round(font_compliance,4),
        layout_in_bounds=layout_in_bounds,
        copy_present=copy_present,
        overall_score=round(score,1),
        off_brand_colors=off_brand_colors,
        off_brand_fonts=off_brand_fonts,
        violations=violations,
    )
