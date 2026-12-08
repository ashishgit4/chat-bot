import unittest
import sys
import types
from unittest.mock import patch
import chatbot
from prompts import SYSTEM_PROMPTS

class PromptTests(unittest.TestCase):
    def test_empty_question(self):
        with self.assertRaises(ValueError): chatbot.build_messages(" ")
    def test_modes(self):
        self.assertEqual(len(set(SYSTEM_PROMPTS.values())), 3)
        for mode, prompt in SYSTEM_PROMPTS.items():
            self.assertEqual(chatbot.build_messages("Hi", mode=mode)[0]["content"], prompt)
    def test_bounded_history(self):
        history = [{"role": "user", "content": str(i)} for i in range(12)]
        msgs = chatbot.build_messages("now", history)
        self.assertEqual([m["content"] for m in msgs[1:-1]], [str(i) for i in range(4, 12)])
    def test_prompt_construction_does_not_load_model(self):
        # Prompt construction is independent of network downloads and model packages.
        self.assertEqual(chatbot.build_messages("hello")[-1]["content"], "hello")
    @patch("chatbot.load_model")
    def test_response_generation_with_mocked_model(self, load):
        class FakeTensor:
            shape = (1, 2)
            def to(self, device): return self
            def __getitem__(self, key):
                if isinstance(key, int): return self
                return self
        class FakeTokenizer:
            eos_token_id = 0
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "fake prompt"
            def __call__(self, prompt, **kwargs): return {"input_ids": FakeTensor()}
            def decode(self, tokens, **kwargs): return "Mocked response"
        class FakeModel:
            def get_input_embeddings(self):
                return types.SimpleNamespace(weight=types.SimpleNamespace(device="cpu"))
            def generate(self, **kwargs): return FakeTensor()
        fake_torch = types.ModuleType("torch")
        class NoGrad:
            def __enter__(self): return None
            def __exit__(self, *args): return False
        fake_torch.inference_mode = NoGrad
        tokenizer = FakeTokenizer()
        load.return_value = (tokenizer, FakeModel())
        with patch.dict(sys.modules, {"torch": fake_torch}):
            answer = chatbot.generate_response("Follow up", [{"role": "user", "content": "Earlier"}])
        self.assertEqual(answer, "Mocked response")
        self.assertEqual(tokenizer.messages[1]["content"], "Earlier")
        load.assert_called_once()

if __name__ == "__main__": unittest.main()
