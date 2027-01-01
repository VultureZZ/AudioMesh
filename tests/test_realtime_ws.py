import sys
import unittest
from pathlib import Path

from starlette.websockets import WebSocketDisconnect

# Ensure `src/` is on PYTHONPATH so `import vibevoice` works in tests.
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


class TestRealtimeWebSocketRemoved(unittest.TestCase):
    def setUp(self) -> None:
        from vibevoice.config import config

        self._previous_api_key = config.API_KEY
        config.API_KEY = "test-key"

        from vibevoice.main import app
        from fastapi.testclient import TestClient

        self.client = TestClient(app)

    def tearDown(self) -> None:
        from vibevoice.config import config

        config.API_KEY = self._previous_api_key

    def test_realtime_ws_is_removed(self) -> None:
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(
                "/api/v1/speech/realtime",
                headers={"X-API-Key": "test-key"},
            ) as ws:
                ws.receive_text()


if __name__ == "__main__":
    unittest.main()
