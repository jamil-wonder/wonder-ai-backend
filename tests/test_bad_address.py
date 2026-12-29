import socket
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import main


class BadAddress(unittest.TestCase):
    def test_a_misspelt_address_keeps_its_own_message(self):
        # found live 29 Dec: the endpoint's catch-all turned the 422 into a 500, so the page showed the general message
        async def no_slot(**_):
            return None

        async def nobody():
            return None

        main.app.dependency_overrides[main.get_current_user_optional] = nobody
        try:
            with mock.patch.object(main, "_reserve_public_preview_attempt", no_slot), \
                 mock.patch("socket.getaddrinfo", side_effect=socket.gaierror(socket.EAI_NONAME, "not known")):
                r = TestClient(main.app).post("/api/scrape", json={"url": "https://not-a-real-site.co", "record_scan": False})
        finally:
            main.app.dependency_overrides.pop(main.get_current_user_optional, None)
        self.assertEqual(r.status_code, 422)
        self.assertIn("We couldn't find not-a-real-site.co", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
