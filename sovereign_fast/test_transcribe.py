import unittest

from transcribe import normalize_language, resolve_engine, transcribe_one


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

    def test_fast_mode_uses_indicconformer_for_assamese_gujarati_urdu(self):
        for language in ("Assamese", "Gujarati", "Urdu"):
            route = resolve_engine(language, "fast")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "indicconformer_int8")
                self.assertEqual(route["decoder"], "greedy")

    def test_fast_mode_keeps_odia_on_pravega_until_candidate_is_validated(self):
        route = resolve_engine("Odia", "fast")
        self.assertEqual(route["backend"], "pravega")
        self.assertEqual(route["decoder"], "greedy")

    def test_fast_mode_uses_odia_specialist_int8(self):
        route = resolve_engine("Odia", "fast")
        self.assertEqual(route["backend"], "odia_int8")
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




class _FakeStreamingSession:
    def __init__(self):
        self.text = ""
        self.accepted = []

    def accept(self, chunk):
        self.accepted.append(len(chunk))
        self.text = f"partial-{len(self.accepted)}"

    def finish(self):
        return "final transcript"


class _FakeStreamingModel:
    def __init__(self):
        self.session = _FakeStreamingSession()
        self.language = None

    def stream(self, language):
        self.language = language
        return self.session


class StreamingExecutionTests(unittest.TestCase):
    def test_emits_incremental_partials_and_measures_first_partial(self):
        model = _FakeStreamingModel()
        route = resolve_engine("Hindi", "streaming")
        updates = []
        audio = [0.0] * 11000  # 2 full 320 ms chunks and one final partial chunk
        text, elapsed, first_partial_ms = transcribe_one(
            model, route, audio, duration=11000 / 16000,
            on_partial=updates.append,
        )
        self.assertEqual(model.language, "hi")
        self.assertEqual(model.session.accepted, [5120, 5120, 760])
        self.assertEqual(text, "final transcript")
        self.assertEqual(updates, ["partial-1", "partial-2", "partial-3", "final transcript"])
        self.assertIsNotNone(first_partial_ms)
        self.assertGreaterEqual(first_partial_ms, 0.0)
        self.assertGreaterEqual(elapsed * 1000.0, first_partial_ms)

if __name__ == "__main__":
    unittest.main()
