"""Security regression checks for the read-only Flask application."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from genforage_v2.app import ROOT, create_app


class SecurityTests(unittest.TestCase):
    def assert_security_headers(self, response):
        headers = response.headers
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["Referrer-Policy"], "strict-origin-when-cross-origin")
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        csp = set(headers["Content-Security-Policy"].split("; "))
        self.assertTrue({
            "default-src 'none'", "script-src 'none'", "style-src 'self'",
            "font-src 'self'", "img-src 'self' data:", "connect-src 'none'",
            "object-src 'none'", "frame-src 'none'", "base-uri 'none'",
            "frame-ancestors 'none'", "form-action 'self'",
        }.issubset(csp))
        self.assertNotIn("'unsafe-inline'", headers["Content-Security-Policy"])
        self.assertNotIn("'unsafe-eval'", headers["Content-Security-Policy"])
        policy = headers["Permissions-Policy"]
        for permission in ("camera", "microphone", "geolocation", "payment", "usb"):
            self.assertIn(f"{permission}=()", policy)

    def test_all_public_pages_assets_and_errors(self):
        app = create_app()
        self.assertFalse(app.debug)
        with app.test_client() as client:
            for method, path, status in (
                ("GET", "/", 200),
                ("GET", "/predict", 200),
                ("GET", "/fairness", 200),
                ("GET", "/api/health", 200),
                ("GET", "/static/site.css", 200),
                ("GET", "/static/fonts/figtree.woff2", 200),
                ("GET", "/static/fonts/sora.woff2", 200),
                ("GET", "/predict?scenario=bogus", 400),
                ("GET", "/reports/data_quality/synthetic_model.json", 404),
                ("GET", "/data/Delinquency_prediction_dataset.xlsx", 404),
                ("POST", "/predict", 405),
            ):
                with self.subTest(path=path, method=method):
                    with client.open(path, method=method) as response:
                        self.assertEqual(response.status_code, status)
                        self.assert_security_headers(response)
            # Verify a conditional static response receives the same protection.
            with client.get("/static/site.css") as response:
                etag = response.headers["ETag"]
            with client.get("/static/site.css", headers={"If-None-Match": etag}) as response:
                self.assertEqual(response.status_code, 304)
                self.assert_security_headers(response)

    def test_synthetic_health_failure_and_unexpected_server_error(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            shutil.copy(ROOT / "reports/data_quality/data_upgrade_metrics.json", data_dir)
            (data_dir / "synthetic_model.json").write_text(json.dumps({"origin": "invalid"}))
            app = create_app(data_dir=data_dir)
            with app.test_client() as client:
                with client.get("/api/health") as response:
                    self.assertEqual(response.status_code, 503)
                    self.assert_security_headers(response)
                (data_dir / "synthetic_model.json").unlink()
                # Flask must not disclose local file paths to a visitor.
                with client.get("/api/health") as response:
                    self.assertEqual(response.status_code, 500)
                    self.assertNotIn(str(data_dir).encode(), response.data)
                    self.assert_security_headers(response)
