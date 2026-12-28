import unittest

from transcribe import normalize_language, resolve_engine


class LanguageResolutionTests(unittest.TestCase):
    def test_all_twelve_language_names(self):
        expected = {
            "Assamese": "assamese", "Bengali": "bengali",
            "Gujarati": "gujarati", "Hindi": "hindi",
            "Kannada": "kannada", "Malayalam": "malayalam",
            "Marathi": "marathi", "Odia": "odia", "Punjabi": "punjabi",
            "Tamil": "tamil", "Telugu": "telugu", "Urdu": "urdu",
        }
        for source, target in expected.items():
            with self.subTest(source=source):
                self.assertEqual(normalize_language(source), target)

    def test_language_codes(self):
        for code, language in {
            "as": "assamese", "bn": "bengali", "gu": "gujarati",
            "hi": "hindi", "kn": "kannada", "ml": "malayalam",
            "mr": "marathi", "or": "odia", "pa": "punjabi",
            "ta": "tamil", "te": "telugu", "ur": "urdu",
        }.items():
            with self.subTest(code=code):
                self.assertEqual(normalize_language(code), language)

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_language("English")


class RoutingTests(unittest.TestCase):
    def test_fast_mode_uses_int8_for_supported_languages(self):
        for language in ("Bengali", "Hindi", "Kannada", "Malayalam",
                         "Marathi", "Punjabi", "Tamil", "Telugu"):
            route = resolve_engine(language, "fast")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "sravaani_int8")
                self.assertEqual(route["decoder"], "greedy")

    def test_fast_mode_falls_back_to_pravega_for_other_four(self):
        for language in ("Assamese", "Gujarati", "Odia", "Urdu"):
            route = resolve_engine(language, "fast")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega")
                self.assertEqual(route["decoder"], "greedy")

    def test_streaming_mode_uses_pravega_streaming_for_all_languages(self):
        for language in ("Assamese", "Bengali", "Gujarati", "Hindi",
                         "Kannada", "Malayalam", "Marathi", "Odia",
                         "Punjabi", "Tamil", "Telugu", "Urdu"):
            route = resolve_engine(language, "streaming")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega_streaming")
                self.assertEqual(route["decoder"], "greedy")

    def test_balanced_mode_uses_pravega_greedy_for_all_languages(self):
        for language in ("Bengali", "Assamese", "Urdu"):
            route = resolve_engine(language, "balanced")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega")
                self.assertEqual(route["decoder"], "greedy")

    def test_accuracy_mode_uses_pravega_beam(self):
        route = resolve_engine("hi", "accuracy")
        self.assertEqual(route["backend"], "pravega")
        self.assertEqual(route["decoder"], "beam")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_engine("Hindi", "turbo")


if __name__ == "__main__":
    unittest.main()
