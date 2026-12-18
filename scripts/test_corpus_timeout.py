import io
import json
import unittest
from unittest.mock import Mock, patch

from scripts import train_incremental as trainer
from src.utils.run_io import read_json_retry


class CorpusTimeoutTests(unittest.TestCase):
    def test_textprod_skips_fidelity_input(self):
        with patch.object(trainer, "read_json_retry") as read:
            self.assertEqual(trainer.fidelity_articles([("TextProd_lv1", trainer.TextProductionEnv, 1)]), ([], []))
            read.assert_not_called()

    def test_fidelity_preserves_article_split(self):
        articles = [[str(i)] * 25 for i in range(5)]
        with patch("os.path.exists", return_value=True), patch.object(
                trainer, "read_json_retry", return_value={"sequences": [["short"]] + articles}):
            result = trainer.fidelity_articles([("TextFidelity", trainer.TextFidelityEnv, 1)])
            self.assertEqual(result, (articles[:3], articles[3:]))

    def test_mid_read_timeout_reopens(self):
        broken = io.StringIO()
        broken.read = Mock(side_effect=TimeoutError(60, "timed out"))
        with patch("time.sleep"), patch("builtins.open", side_effect=[
                broken, TimeoutError(), io.StringIO('{"ok":true}')]) as op:
            self.assertEqual(read_json_retry("sample"), {"ok": True})
            self.assertEqual(op.call_count, 3)
            self.assertTrue(broken.closed)

    def test_optional_feed_skipped_after_timeout(self):
        wm = Mock()
        with patch("time.sleep"), patch("os.path.exists", return_value=True), patch(
                "builtins.open", side_effect=TimeoutError()) as op:
            self.assertEqual(trainer.replenish_wm(wm), 0)
            self.assertEqual(op.call_count, 3)
            wm.observe_sequence.assert_not_called()

    def test_bad_json_is_not_retried(self):
        with patch("builtins.open", return_value=io.StringIO("{")) as op:
            with self.assertRaises(json.JSONDecodeError):
                read_json_retry("sample")
            self.assertEqual(op.call_count, 1)
