import unittest
from unittest.mock import MagicMock, patch

import sglang.srt.plugins as plugins_mod
from sglang.srt.plugins import load_plugins


def _make_ep(name, load_fn):
    ep = MagicMock()
    ep.name = name
    ep.dist.name = f"{name}-dist"
    ep.load.return_value = load_fn
    return ep


class TestRequiredPlugins(unittest.TestCase):
    def setUp(self):
        plugins_mod._plugins_loaded = False
        self.addCleanup(setattr, plugins_mod, "_plugins_loaded", False)

    @patch("sglang.srt.plugins.HookRegistry")
    @patch("sglang.srt.plugins.envs")
    @patch("sglang.srt.plugins.entry_points")
    def test_required_plugin_missing_or_failing_raises(
        self, mock_eps, mock_envs, mock_registry
    ):
        """A plugin named in SGLANG_REQUIRED_PLUGINS must load and run."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_envs.SGLANG_PLUGINS.get.return_value = ""
        mock_envs.SGLANG_REQUIRED_PLUGINS.get.return_value = "need"

        def bad_plugin():
            raise RuntimeError("boom")

        mock_eps.return_value = [_make_ep("other", MagicMock())]
        with self.assertRaisesRegex(RuntimeError, "need"):
            load_plugins()
        self.assertFalse(plugins_mod._plugins_loaded)
        mock_eps.return_value = [_make_ep("need", bad_plugin)]
        with self.assertRaisesRegex(RuntimeError, "boom"):
            load_plugins()
        self.assertFalse(plugins_mod._plugins_loaded)
        mock_registry.apply_hooks.assert_not_called()

        ran = MagicMock()
        mock_eps.return_value = [_make_ep("need", ran)]
        load_plugins()
        ran.assert_called_once()
        mock_registry.apply_hooks.assert_called_once()


if __name__ == "__main__":
    unittest.main()
