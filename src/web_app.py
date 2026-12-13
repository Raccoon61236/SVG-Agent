"""
Interactive Local Web Studio for Brand-Aware LLM-to-SVG Marketing Agent
Run:  python src/web_app.py
Open: http://127.0.0.1:8088

Lets anyone (even non-coders!) type a campaign brief, headline, subhead & CTA,
see the RAG brand match + live SVG banner + brand compliance score, compare
Baseline vs Brand-RAG side-by-side, and download the generated `.svg` file.
"""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brand_rag import BrandRAGIndex  # noqa: E402
from svg_generator import BrandSVGAgent, load_dotenv  # noqa: E402

WEB_DIR = ROOT / "web"


class GenerateBannerRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=600)
    headline: str = Field(..., min_length=2, max_length=90)
    subhead: str = Field(default="", max_length=160)
    cta: str = Field(..., min_length=2, max_length=40)
    compare_baseline: bool = True
    simulate_repair: bool = True


def make_web_handler(rag: BrandRAGIndex, agent: BrandSVGAgent, presets: list[dict[str, Any]]):
    class BrandStudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_path: Path) -> None:
            if not html_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI file missing"})
                return
            data = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> Optional[Dict[str, Any]]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                return body
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return None

        def do_OPTIONS(self) -> None:
            self._send_json(HTTPStatus.OK, {"ok": True})

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self._send_html(WEB_DIR / "index.html")
                return

            if self.path == "/api/brands":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "mode": "live_llm" if agent.is_live else "offline_demo",
                        "model": agent.model if agent.is_live else "offline-deterministic",
                        "brands": [g.model_dump() for g in rag.guidelines],
                        "presets": presets,
                    },
                )
                return

            if self.path == "/api/presets":
                self._send_json(HTTPStatus.OK, {"presets": presets})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/api/generate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})
                return

            body = self._read_json()
            if body is None:
                return
            try:
                req = GenerateBannerRequest.model_validate(body)
            except ValidationError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return

            # Run Brand-RAG + Structured SVG + Critic Repair
            v2 = agent.generate_with_brand_rag(
                campaign_id="web_01" if req.simulate_repair else "web_custom",
                prompt=req.prompt,
                headline=req.headline,
                subhead=req.subhead,
                cta=req.cta,
                simulate_repair_demo=req.simulate_repair,
            )
            matched_guideline = next(
                g for g in rag.guidelines if g.brand_id == v2.retrieved_brand_id
            )

            response: Dict[str, Any] = {
                "mode": "live_llm" if agent.is_live else "offline_demo",
                "matched_brand": matched_guideline.model_dump(),
                "retrieval_score": v2.retrieval_score,
                "on_brand": {
                    "svg": v2.svg_markup,
                    "eval": v2.eval_result.model_dump(),
                    "repair_iterations": v2.repair_iterations,
                },
            }

            if req.compare_baseline:
                v1 = agent.generate_baseline_no_rag(
                    campaign_id="web_baseline",
                    prompt=req.prompt,
                    headline=req.headline,
                    subhead=req.subhead,
                    cta=req.cta,
                    eval_guideline=matched_guideline,
                )
                response["baseline"] = {
                    "svg": v1.svg_markup,
                    "eval": v1.eval_result.model_dump(),
                }

            self._send_json(HTTPStatus.OK, response)

    return BrandStudioHandler


def create_studio_server(
    host: str = "127.0.0.1", port: int = 8088, force_offline: bool = False
) -> ThreadingHTTPServer:
    load_dotenv(ROOT / ".env")
    rag = BrandRAGIndex.from_json(ROOT / "data" / "brand_guidelines.json")
    presets = json.loads((ROOT / "data" / "eval_campaigns.json").read_text(encoding="utf-8"))
    agent = BrandSVGAgent(rag, api_key="" if force_offline else None)
    return ThreadingHTTPServer((host, port), make_web_handler(rag, agent, presets))


if __name__ == "__main__":
    srv = create_studio_server(host="127.0.0.1", port=8088)
    print("============================================================")
    print(" Brand-Aware LLM-to-SVG Studio Running!")
    print(" Open in Chrome/Edge: http://127.0.0.1:8088")
    print(" Press Ctrl+C to stop.")
    print("============================================================")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio server stopped.")
        srv.server_close()
