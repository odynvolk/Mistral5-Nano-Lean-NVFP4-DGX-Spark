import importlib.util
import json
import os
import unittest
from unittest import mock


class ChecksRequestTests(unittest.TestCase):
    def request_model(self, served_model=None):
        environment = {} if served_model is None else {"SERVED_MODEL_NAME": served_model}
        path = os.path.join(os.path.dirname(__file__), "..", "eval", "checks.py")
        with mock.patch.dict(os.environ, environment, clear=True):
            spec = importlib.util.spec_from_file_location("checks_under_test", path)
            checks = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(checks)
            with mock.patch.object(checks.urllib.request, "urlopen") as urlopen:
                checks.request(checks.message("test"))
        request = urlopen.call_args.args[0]
        return json.loads(request.data)["model"]

    def test_default_model(self):
        self.assertEqual(self.request_model(), "nemochonk")

    def test_overridden_model(self):
        self.assertEqual(self.request_model("custom-model"), "custom-model")

    def test_empty_model_uses_default(self):
        self.assertEqual(self.request_model(""), "nemochonk")


if __name__ == "__main__":
    unittest.main()
