from types import SimpleNamespace
import unittest
from sep.semantic_attention import causal_language_attention


class Eager:
    def forward(self):
        return 'causal'


class Sdpa(Eager):
    def forward(self):
        return 'bidirectional'


class Language:
    def __init__(self, config):
        self.config = config


class Model:
    def __init__(self):
        self.config = SimpleNamespace(_attn_implementation='sdpa')
        self.language = Language(self.config)
        self.attention = Sdpa()
        self.vision = Eager()

    def modules(self):
        return iter([self, self.language, Language(self.config), self.attention, self.vision])


class SemanticAttentionTests(unittest.TestCase):
    def test_scoped_patch_restores_methods_and_shared_config(self):
        model = Model()
        original = model.attention.forward
        with causal_language_attention(model, classes=(Language, Sdpa, Eager)) as info:
            self.assertEqual(model.config._attn_implementation, 'eager')
            self.assertEqual(model.attention.forward(), 'causal')
            self.assertEqual(info['patched_language_layers'], 1)
            self.assertNotIn('forward', model.vision.__dict__)
        self.assertEqual(model.config._attn_implementation, 'sdpa')
        self.assertEqual(model.attention.forward, original)

    def test_exception_and_nested_context_restore_original_behavior(self):
        model = Model()
        with self.assertRaisesRegex(RuntimeError, 'diagnostic'):
            with causal_language_attention(model, classes=(Language, Sdpa, Eager)):
                with causal_language_attention(model, classes=(Language, Sdpa, Eager)):
                    self.assertEqual(model.attention.forward(), 'causal')
                raise RuntimeError('diagnostic')
        self.assertEqual(model.attention.forward(), 'bidirectional')
        self.assertEqual(model.config._attn_implementation, 'sdpa')

    def test_unsupported_model_fails_instead_of_silent_noop(self):
        model = Model()
        with self.assertRaisesRegex(ValueError, 'configuration'):
            with causal_language_attention(model, classes=(str, Sdpa, Eager)):
                pass
        self.assertEqual(model.attention.forward(), 'bidirectional')
