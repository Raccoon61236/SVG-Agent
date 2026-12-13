"""
Unit & Integration Tests for Brand-Aware LLM-to-SVG Agent + Web Studio
Run: python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brand_rag import BrandRAGIndex  # noqa: E402
from svg_evaluator import evaluate_svg  # noqa: E402
from svg_generator import BrandSVGAgent  # noqa: E402
from web_app import create_studio_server  # noqa: E402


class TestBrandSVGAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = BrandRAGIndex.from_json(ROOT / "data" / "brand_guidelines.json")
        cls.agent = BrandSVGAgent(cls.rag, api_key="")  # Deterministic offline mode

    def test_rag_retrieves_exact_brand(self) -> None:
        brand, score = self.rag.retrieve("Launch a dark developer telemetry banner for NovaPulse AI")[0]
        self.assertEqual(brand.brand_id, "novapulse_ai")
        self.assertGreater(score, 0.3)

    def test_evaluator_catches_invalid_xml(self) -> None:
        g = self.rag.guidelines[0]
        res = evaluate_svg("<svg><rect></svg>", g)
        self.assertFalse(res.xml_valid)
        self.assertEqual(res.overall_score, 0.0)

    def test_evaluator_catches_offbrand_color_font_and_bounds(self) -> None:
        g = self.rag.guidelines[0]  # Kyoto Bloom Matcha
        bad_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420">
            <rect x="0" y="0" width="950" height="420" fill="#FF0000" />
            <text x="50" y="100" font-family="Comic Sans MS" fill="#00FF00">Off Brand</text>
        </svg>"""
        res = evaluate_svg(bad_svg, g, required_texts=["Off Brand", "Missing CTA"])
        self.assertTrue(res.xml_valid)
        self.assertEqual(res.palette_compliance, 0.0)
        self.assertEqual(res.font_compliance, 0.0)
        self.assertFalse(res.layout_in_bounds)
        self.assertFalse(res.copy_present)
        self.assertIn("#FF0000", res.off_brand_colors)
        self.assertIn("Comic Sans MS", res.off_brand_fonts)

    def test_critic_repair_loop_fixes_first_pass_drift(self) -> None:
        res = self.agent.generate_with_brand_rag(
            campaign_id="camp_01",
            prompt="Winter banner for Kyoto Bloom Matcha",
            headline="Uji Ceremonial Latte",
            subhead="Stone-ground first harvest.",
            cta="Taste Today",
            max_repairs=2,
            simulate_repair_demo=True,
        )
        self.assertEqual(res.retrieved_brand_id, "kyoto_bloom_matcha")
        self.assertEqual(res.repair_iterations, 1)
        self.assertEqual(res.eval_result.overall_score, 100.0)
        self.assertEqual(res.eval_result.palette_compliance, 1.0)
        self.assertEqual(res.eval_result.font_compliance, 1.0)


class TestWebStudioApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_studio_server(host="127.0.0.1", port=0, force_offline=True)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.http = requests.Session()
        cls.http.trust_env = False  # Bypass Windows/VPN system proxies for localhost
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.http.close()
        cls.server.shutdown()
        cls.server.server_close()

    def test_web_ui_and_brands_endpoint(self) -> None:
        html_resp = self.http.get(f"{self.base_url}/", timeout=5)
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("Brand-Aware LLM-to-SVG Studio", html_resp.text)

        brands_resp = self.http.get(f"{self.base_url}/api/brands", timeout=5)
        self.assertEqual(brands_resp.status_code, 200)
        self.assertEqual(len(brands_resp.json()["brands"]), 10)
        self.assertEqual(len(brands_resp.json()["presets"]), 20)

    def test_web_generate_endpoint(self) -> None:
        resp = self.http.post(
            f"{self.base_url}/api/generate",
            json={
                "prompt": "Dark telemetry launch for NovaPulse AI",
                "headline": "Trace Every Token",
                "subhead": "Sub-10ms observability.",
                "cta": "Try Free",
                "compare_baseline": True,
            },
            timeout=5,
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["matched_brand"]["brand_id"], "novapulse_ai")
        self.assertEqual(data["on_brand"]["eval"]["overall_score"], 100.0)
        self.assertIn("<svg", data["on_brand"]["svg"])
        self.assertLess(data["baseline"]["eval"]["overall_score"], 60.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
