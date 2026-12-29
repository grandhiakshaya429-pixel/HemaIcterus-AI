"""End-to-end tests for Anemia & Jaundice AI (parser, OCR, models, and FastAPI endpoints)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import unittest

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from app import app
from lab_parser import parse_lab_report_file, parse_lab_report_text


class TestLabParser(unittest.TestCase):
    def test_parse_cbc_and_lft_units(self) -> None:
        text = (
            "Age: 42 Years Sex: Female\n"
            "Haemoglobin: 84 g/L\n"
            "MCV: 72.5 fL\n"
            "MCH: 23.1 pg\n"
            "MCHC: 30.2 g/dL\n"
            "Total Bilirubin: 68.4 umol/L\n"
            "Direct Bilirubin: 34.2 umol/L\n"
            "SGPT (ALT): 110 U/L\n"
            "SGOT (AST): 95 U/L\n"
            "Alkaline Phosphatase: 240 U/L\n"
            "Albumin: 3.4 g/dL\n"
        )
        parsed = parse_lab_report_text(text)
        self.assertEqual(parsed.gender, "Female")
        self.assertEqual(parsed.age, 42.0)
        self.assertAlmostEqual(parsed.hemoglobin, 8.4, places=2)
        self.assertAlmostEqual(parsed.total_bilirubin, 4.0, places=1)
        self.assertAlmostEqual(parsed.direct_bilirubin, 2.0, places=1)
        self.assertAlmostEqual(parsed.mcv, 72.5, places=1)
        self.assertAlmostEqual(parsed.sgpt_alt, 110.0, places=1)

    def test_ocr_on_rendered_lab_image(self) -> None:
        img = Image.new("RGB", (700, 320), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        lines = [
            "CLINICAL LABORATORY REPORT",
            "Age: 29 Years   Gender: Male",
            "Hemoglobin: 9.2 g/dL",
            "MCV: 74.0 fL   MCH: 24.5 pg   MCHC: 31.0 g/dL",
            "Total Bilirubin: 4.5 mg/dL",
            "Direct Bilirubin: 2.8 mg/dL",
            "SGPT: 135 U/L   SGOT: 112 U/L",
        ]
        y = 20
        for line in lines:
            draw.text((24, y), line, fill=(0, 0, 0), font=font)
            y += 34
        buf = BytesIO()
        img.save(buf, format="PNG")
        parsed = parse_lab_report_file("lab_scan.png", buf.getvalue())
        self.assertEqual(parsed.extraction_method, "image_ocr")
        self.assertIsNotNone(parsed.hemoglobin)
        self.assertAlmostEqual(parsed.hemoglobin, 9.2, delta=0.5)
        self.assertIsNotNone(parsed.total_bilirubin)
        self.assertAlmostEqual(parsed.total_bilirubin, 4.5, delta=0.5)


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_metadata(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        m = self.client.get("/api/metadata")
        self.assertEqual(m.status_code, 200)
        payload = m.json()
        self.assertIn("datasets", payload)
        self.assertIn("metrics", payload)
        self.assertIn("eye_anemia", payload["metrics"])
        self.assertIn("eye_jaundice", payload["metrics"])
        self.assertIn("lab_anemia", payload["metrics"])
        self.assertIn("lab_jaundice", payload["metrics"])

    def test_lab_manual_anemia_and_jaundice(self) -> None:
        resp = self.client.post(
            "/api/predict/lab-manual",
            json={
                "gender": "Female",
                "age": 32,
                "hemoglobin": 8.1,
                "mcv": 69.0,
                "mch": 22.0,
                "mchc": 29.8,
                "total_bilirubin": 4.9,
                "direct_bilirubin": 3.1,
                "alkaline_phosphatase": 290,
                "sgpt_alt": 145,
                "sgot_ast": 120,
                "albumin": 3.3,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["anemia"]["detected"])
        self.assertTrue(data["jaundice"]["detected"])
        self.assertEqual(data["anemia"]["risk_level"], "High")
        self.assertEqual(data["jaundice"]["risk_level"], "High")

    def test_lab_manual_healthy(self) -> None:
        resp = self.client.post(
            "/api/predict/lab-manual",
            json={
                "gender": "Male",
                "age": 28,
                "hemoglobin": 15.2,
                "mcv": 88.0,
                "mch": 30.1,
                "mchc": 34.0,
                "total_bilirubin": 0.6,
                "direct_bilirubin": 0.15,
                "alkaline_phosphatase": 74,
                "sgpt_alt": 22,
                "sgot_ast": 21,
                "albumin": 4.5,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["anemia"]["detected"])
        self.assertFalse(data["jaundice"]["detected"])

    def test_eye_image_real_test_sample(self) -> None:
        sample_file = ROOT_DIR / "samples" / "sample_jaundice_eye.jpg"
        if not sample_file.exists():
            jaundice_test_dir = ROOT_DIR / "data" / "raw" / "hf_jaundice_eyes" / "test" / "Jaundice"
            sample_imgs = list(jaundice_test_dir.glob("*"))
            self.assertTrue(len(sample_imgs) > 0, "Expected downloaded test eye images")
            sample_file = sample_imgs[0]
        img_bytes = sample_file.read_bytes()
        resp = self.client.post(
            "/api/predict/eye",
            files={"file": (sample_file.name, img_bytes, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("anemia", data)
        self.assertIn("jaundice", data)
        self.assertIn("visual_diagnostics", data)
        self.assertTrue(data["roi_overlay_data_url"].startswith("data:image/png;base64,"))


class TestDesktopAndCLI(unittest.TestCase):
    def test_cli_eye_prediction(self) -> None:
        import subprocess
        sample_file = ROOT_DIR / "samples" / "sample_jaundice_eye.jpg"
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "cli.py"), "--eye", str(sample_file)],
            capture_output=True,
            text=True,
            check=True,
        )
        import json
        out = json.loads(proc.stdout)
        self.assertEqual(out["input_type"], "eye_image")
        self.assertIn("anemia", out)
        self.assertIn("jaundice", out)

    def test_desktop_app_initializes(self) -> None:
        import subprocess
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT_DIR)!r}); "
            "import desktop_app; g = desktop_app.HemaIcterusDesktopApp(); "
            "g.update_idletasks(); g.destroy()"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
