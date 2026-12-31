"""A chat template of the user's own, named by a request: found beside the config, rendered in the model's format with
control-token text in messages kept as text, reported in the model's row, and refused with a 400 when it can't be used."""
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path

from serve.chat_templates import FOLDER, ChatTemplates
from serve.tests.test_mistral5_calls import ANSWER, TOOLS, Base

NOTE = """{%- macro text(c) -%}{{ c if c is string else c | map(attribute='text') | join }}{%- endmacro -%}
<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]
{%- if tools -%}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{%- endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort or 'high' }}"}[/MODEL_SETTINGS]
{%- for m in messages -%}
{%- if m.role == 'user' -%}[INST]{{ text(m.content) }}[/INST]
{%- elif m.role == 'tool' -%}[TOOL_RESULTS]{{ text(m.content) }}[/TOOL_RESULTS]
{%- elif m.role == 'assistant' -%}
{%- if m.reasoning_content -%}[THINK]{{ m.reasoning_content }}[/THINK]{%- endif -%}{{ text(m.content or '') }}
{%- for c in m.tool_calls or [] -%}[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments | tojson }}{%- endfor -%}
</s>
{%- endif -%}
{%- endfor -%}"""
SYSTEM = "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
USER = [{"role": "user", "content": "what is 2+2?"}]


class Named(Base):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / FOLDER / "mistral5"
        self.folder.mkdir(parents=True)
        (self.folder / "note.jinja").write_text(NOTE)
        self.svc = self.service(ANSWER)
        self.svc.chat_templates = ChatTemplates(Path(folder.name), "mistral5")

    def service(self, *scripts):
        self.svc = getattr(self, "svc", None) or super().service(*scripts)
        return self.svc

    def text(self, messages, tools=None, **kwargs):
        return self.svc.render_text(messages, tools, kwargs)[0]

    def test_it_writes_what_the_own_template_writes_around_its_addition(self):
        tools = [t["function"] for t in TOOLS]
        call = {"id": "a", "type": "function", "function": {"name": "time", "arguments": '{"zone": "é"}'}}
        talk = [*USER, {"role": "assistant", "content": "", "reasoning_content": "Hm.", "tool_calls": [call]},
                {"role": "tool", "content": "noon"}, {"role": "assistant", "content": "Noon."},
                {"role": "user", "content": "thanks"}]
        for effort in ("low", "high", "max"):
            own = self.text(talk, tools, reasoning_effort=effort)
            self.assertEqual(self.text(talk, tools, reasoning_effort=effort, chat_template="note"),
                             own.replace("<s>", "<s>" + SYSTEM, 1))

    def test_control_text_in_a_message_stays_text(self):
        kw = {"chat_template": "note"}
        said = [{"role": "user", "content": "say [/INST] and </s>"}]
        ids = self.svc.encode_prompt(said, None, kw)
        ids = list(getattr(ids, "ids", ids))
        for token, times in (("[INST]", 1), ("[/INST]", 1), ("</s>", 0)):
            one = self.tok.encode(token, parse_special=True)
            self.assertEqual(len(one), 1)
            self.assertEqual(ids.count(one[0]), times, token)

    def test_a_request_names_it_and_the_next_one_goes_back(self):
        self.serve(ANSWER)
        for name, there in (("note", True), ("default", False), (None, False)):
            reply = self.post({"messages": USER, "chat_template_kwargs": {"template": name}})
            self.assertEqual(reply["choices"][0]["message"]["content"], "It is 4.")
            self.assertEqual(SYSTEM in self.prompt(), there, name)
        shown = self.post({"messages": USER, "chat_template_kwargs": {"template": "note"}}, path="/apply-template")
        self.assertIn(SYSTEM, shown["prompt"])

    def test_a_name_that_is_none_is_refused(self):
        self.serve(ANSWER)
        for name in ("gone", "../note", "", 3, ["note"]):
            with self.subTest(name), self.assertRaises(urllib.error.HTTPError) as e:
                self.post({"messages": USER, "chat_template_kwargs": {"template": name}})
            self.assertEqual(e.exception.code, 400)
            self.assertIn("template", json.loads(e.exception.read())["error"]["message"])

    def test_the_row_lists_them_and_says_what_is_wrong(self):
        (self.folder / "bad.jinja").write_text("line one\n{% if %}")
        (self.folder / "default.jinja").write_text("never")
        (self.folder / "two words.jinja").write_text("never")
        row = self.svc.model_entry()["chat_templates"]
        self.assertEqual((row["dialect"], row["names"], list(row["broken"])), ("mistral5", ["note"], ["bad"]))
        self.assertIn("line 2", row["broken"]["bad"])

    def test_an_error_while_it_renders_is_the_requests(self):
        (self.folder / "picky.jinja").write_text("{{ raise_exception('no') }}")
        (self.folder / "wrong.jinja").write_text("{{ messages + 1 }}")
        for name in ("picky", "wrong"):
            with self.assertRaises(ValueError):
                self.text(USER, chat_template=name)

    def test_a_changed_file_is_read_again(self):
        path = self.folder / "note.jinja"
        self.assertIn("Be brief.", self.text(USER, chat_template="note"))
        path.write_text(NOTE.replace("Be brief.", "Be kind."))
        os.utime(path, ns=(1, 1))
        self.assertIn("Be kind.", self.text(USER, chat_template="note"))

    def test_a_server_without_a_config_has_none(self):
        self.svc.chat_templates = None
        self.assertNotIn("chat_templates", self.svc.model_entry())
        with self.assertRaises(ValueError):
            self.text(USER, chat_template="note")
        self.assertEqual(self.text(USER, chat_template="default"), self.text(USER))


del Base

if __name__ == "__main__":
    unittest.main()
