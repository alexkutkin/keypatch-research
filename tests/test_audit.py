import copy
import unittest
from audit import check_results, edit_metrics


class MetricTests(unittest.TestCase):
    def test_edit_types(self):
        for a,b,kind in [("дмо", "дом", "swap"), ("кнга", "книга", "missing"),
                         ("сттол", "стол", "extra"), ("кот", "кит", "substitution"),
                         ("дом", "дом", "same")]:
            with self.subTest(a=a,b=b):
                self.assertEqual(edit_metrics.rules.kind(a,b), kind)

    def test_precision_recall_abstention_and_clean_damage(self):
        m = edit_metrics.score("дмо сттол и кнга", "дом стол и книга",
                               {0: "дом", 2: "на"}, lambda w: w == "и")
        self.assertEqual((m["all_total"], m["physical_total"]), (3, 3))
        self.assertEqual((m["correct"], m["changes"], m["clean_damage"]), (1, 2, 1))
        self.assertEqual(m["physical_fixed"], 1)

    def test_unaligned_replacement_counts_wrong(self):
        m = edit_metrics.score("слитныйтекст рядом", "слитный текст рядом",
                               {0: "текст"}, lambda _: False)
        self.assertEqual(m["unaligned_changed"], 1)
        self.assertEqual(m["wrong"], 1)
        self.assertEqual(m["correct"], 0)

    def test_clean_selection(self):
        self.assertEqual(edit_metrics.score("Дом", "Дом", {}, lambda _: True)
                         ["clean_rows_changed"], 0)
        self.assertEqual(edit_metrics.score("Дом", "Дом", {0: "дым"}, lambda _: True)
                         ["clean_rows_changed"], 1)

    def test_existing_dictionary_word_not_oov(self):
        m = edit_metrics.score("кот", "кит", {0:"кит"}, lambda _: True)
        self.assertEqual((m["all_total"],m["oov_total"],m["correct"]), (1,0,1))

    def test_corrupted_aggregate_rejected(self):
        original = check_results.load("v4-round/cross_evaluated_v4_physical.json")
        modified = copy.deepcopy(original)
        modified["precision"] = 0.999
        with self.assertRaises(ValueError):
            check_results.validate_counts(modified)
        modified = copy.deepcopy(original)
        modified["by_domain"]["RUSpellRU_test"]["wrong"] += 1
        with self.assertRaises(ValueError):
            check_results.validate_counts(modified)

    def test_archive(self):
        check_results.verify_hashes()
        self.assertIn("V5 fallback | 285/306", check_results.verify())

class StagingTests(unittest.TestCase):
    def test_v5_staging(self):
        import tempfile
        from pathlib import Path
        from audit.stage_v5 import stage, ARCHIVE
        with tempfile.TemporaryDirectory() as tmp:
            lab = stage(Path(tmp) / "lab")
            for rel in ("freeze.py", "noisy_channel.py", "v2/freeze.py",
                        "v5/freeze.py", "v5/freeze_v5.py", "cross_fit_ref.json",
                        "manifest-v4-ref.json", "v5/source_context_rank.py"):
                self.assertTrue((lab / rel).is_file(), rel)
            self.assertEqual((lab / "cross_fit_ref.json").read_bytes(),
                             (ARCHIVE / "v4-round/cross_fit.json").read_bytes())
            self.assertFalse((lab / "oov_ranker.pkl").exists())
            with self.assertRaises(ValueError):
                stage(lab)


if __name__ == "__main__":
    unittest.main()
