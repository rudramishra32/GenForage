"""Local defensive checks; never send attack payloads to the deployed site."""
import os
import unittest
from unittest.mock import patch

from genforage_v2.app import create_app
from genforage_v2.request_guard import RequestBudget, client_ip


class RequestGuardTests(unittest.TestCase):
    def test_bounded_budget_and_expiry(self):
        now = [0.0]
        budget = RequestBudget(limit=2, window=60, capacity=2, clock=lambda: now[0])
        self.assertIsNone(budget.retry_after("first"))
        self.assertIsNone(budget.retry_after("first"))
        self.assertEqual(budget.retry_after("first"), 60)
        self.assertIsNone(budget.retry_after("second"))
        self.assertEqual(budget.retry_after("third"), 60)
        self.assertEqual(len(budget._clients), 2)
        now[0] = 60.0
        self.assertIsNone(budget.retry_after("third"))
        self.assertEqual(len(budget._clients), 1)
        self.assertIsNone(budget.retry_after("first"))

    def test_debug_environment_is_ignored(self):
        with patch.dict(os.environ, {"FLASK_DEBUG": "1"}):
            app = create_app()
        self.assertFalse(app.debug)
        self.assertFalse(app.config["PROPAGATE_EXCEPTIONS"])

    def test_forwarded_identity_only_in_vercel_mode(self):
        app = create_app()
        with app.test_request_context(headers={"X-Forwarded-For": "192.0.2.5"},
                                      environ_overrides={"REMOTE_ADDR": "192.0.2.10"}):
            self.assertEqual(client_ip(False), "192.0.2.10")
            self.assertEqual(client_ip(True), "192.0.2.5")
        with app.test_request_context(headers={"X-Forwarded-For": "invalid, invalid"},
                                      environ_overrides={"REMOTE_ADDR": "192.0.2.10"}):
            self.assertEqual(client_ip(True), "192.0.2.10")
        with app.test_request_context(headers={"X-Forwarded-For": "::ffff:192.0.2.5"},
                                      environ_overrides={"REMOTE_ADDR": "192.0.2.10"}):
            self.assertEqual(client_ip(True), "192.0.2.5")

    def test_request_and_resource_limits(self):
        with create_app().test_client() as client:
            for path, status in [
                ("/predict?scenario=" + "a" * 2049, 414),
                ("/predict?scenario=%3Cscript%3Ealert(1)%3C/script%3E", 400),
                ("/predict?scenario=lower&scenario=missing", 400),
                ("/static/..%2F..%2Fdata%2FDelinquency_prediction_dataset.xlsx", 404),
                ("/.env", 404), ("/.git/config", 404), ("/admin", 404),
                ("/genforage_v2/model.py", 404),
                ("/reports/data_quality/synthetic_model.json", 404),
            ]:
                with self.subTest(path=path[:80]):
                    response = client.get(path)
                    self.assertEqual(response.status_code, status)
                    self.assertNotIn(b"<script>alert(1)</script>", response.data)
                    self.assertEqual(response.headers["X-Frame-Options"], "DENY")
            self.assertEqual(client.get("/api/health", data=b"x" * 1025).status_code, 413)
            self.assertEqual(client.get("/predict", data=b"x").status_code, 400)
            self.assertEqual(client.post("/api/health").status_code, 405)
            for method in ["GET", "OPTIONS"]:
                with client.open("/api/health", method=method,
                                 headers={"Origin": "https://example.invalid"}) as response:
                    self.assertNotIn("Access-Control-Allow-Origin", response.headers)
                    self.assertNotIn("Access-Control-Allow-Credentials", response.headers)
                    self.assertNotIn("Set-Cookie", response.headers)

    def test_rate_limit_http_response_and_recovery_for_other_client(self):
        # Use a small deterministic budget instead of sending 120 requests.
        with patch("genforage_v2.app.RequestBudget", return_value=RequestBudget(limit=2)):
            with patch.dict(os.environ, {"VERCEL": "0"}):
                app = create_app()
        with app.test_client() as client:
            for forged_ip in ["192.0.2.1", "192.0.2.2"]:
                response = client.get("/api/health", headers={"X-Forwarded-For": forged_ip},
                                      environ_overrides={"REMOTE_ADDR": "192.0.2.10"})
                self.assertEqual(response.status_code, 200)
            response = client.get("/predict", headers={"X-Forwarded-For": "192.0.2.3"},
                                  environ_overrides={"REMOTE_ADDR": "192.0.2.10"})
            self.assertEqual(response.status_code, 429)
            self.assertGreaterEqual(int(response.headers["Retry-After"]), 1)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")
            self.assertEqual(client.get("/predict", environ_overrides={
                "REMOTE_ADDR": "192.0.2.11"}).status_code, 200)
