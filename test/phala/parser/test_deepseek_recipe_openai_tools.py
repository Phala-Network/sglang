import json
import unittest

from sglang.srt.parser import deepseek_recipe_renderer as renderer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
CITY = {"type": "object", "properties": {"city": {"type": "string"}}}


def _tool(name, parameters, strict):
    function = {"name": name, "parameters": parameters, "strict": strict}
    return {"type": "function", "function": function}


def _object(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


class TestDeepSeekRecipeOpenAITools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        try:
            path = hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
        except Exception as error:  # noqa: BLE001
            raise unittest.SkipTest(f"the tokenizer is not available: {error}")
        cls.tokenizer = Tokenizer.from_file(path)
        cls.deepseek_recipe = renderer.DeepSeekRecipe("dsv41", cls.tokenizer)

    def _encode(self, tools, **body):
        return self.deepseek_recipe.encode(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": True,
                "tools": tools,
                "tool_choice": "auto",
                **body,
            }
        )

    def test_accepts_mixed_and_untyped_tools(self):
        self._encode(
            [
                _tool("optional", CITY, True),
                _tool("loose", CITY, False),
                _tool("empty", {}, False),
                _tool("untyped", {"properties": CITY["properties"]}, False),
            ]
        )

    def test_accepts_strict_schemas_recipe_rejects(self):
        string = {"type": "string"}
        schemas = {
            "required_omits_property": {
                **_object(a=string, b=string),
                "required": ["a"],
            },
            "additional_properties_true": {
                **_object(a=string),
                "additionalProperties": True,
            },
            "untyped_enum": _object(a={"enum": ["x", "y"]}),
            "untyped_const": _object(a={"const": "x"}),
            "one_of": _object(a={"oneOf": [string, {"type": "integer"}]}),
            "all_of": _object(a={"allOf": [string]}),
            "not": _object(a={"not": string}),
            "array_without_items": _object(a={"type": "array"}),
        }
        for name, schema in schemas.items():
            with self.subTest(name=name):
                self._encode([_tool(name, schema, True)])

    def test_strict_tools_beside_response_format(self):
        city = _object(city={"type": "string"})
        self._encode(
            [_tool("strict", city, True)],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": city},
            },
        )

    def test_valid_strict_tools_keep_strict(self):
        ids = self._encode([_tool("a", CITY, True)])
        rendered = self.tokenizer.decode(ids, skip_special_tokens=False)
        # recipe's strict normalization marks every property required.
        self.assertIn(json.dumps(["city"]), rendered.replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
