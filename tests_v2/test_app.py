import unittest
from genforage_v2.app import create_app

class DashboardTests(unittest.TestCase):
    def test_report_is_local_and_read_only(self):
        app=create_app();client=app.test_client();response=client.get('/')
        self.assertEqual(response.status_code,200)
        self.assertIn(b'NOT VALIDATED FOR CUSTOMER DECISIONS',response.data)
        self.assertIn(b'Fictional example',response.data)
        self.assertEqual(client.post('/',data={'Income':5}).status_code,405)
