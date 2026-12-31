"""Chat templates the user keeps beside the config file, for a request to name instead of the model's own.

    <config folder>/chat-templates/<dialect>/<name>.jinja

A request picks one with `chat_template_kwargs.template`; `default` is the model's own. They stand by dialect because the
reply is still read as that dialect writes it, so a template has to keep its format. Files are read again when they change:
one that is added needs no restart."""
from __future__ import annotations

import json
import re
from pathlib import Path

import jinja2

from serve.frontend import ChatTemplate

FOLDER = "chat-templates"
OWN = "default"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
LIMIT = 1 << 20


def _call(call: dict) -> dict:
    """A tool call with its arguments as the object a template writes out."""
    fn = call.get("function", call)
    args = fn.get("arguments")
    if not isinstance(args, str):
        return call
    try:
        fn = {**fn, "arguments": json.loads(args)}
    except ValueError:
        return call
    return {**call, "function": fn} if "function" in call else fn


class UserTemplate(ChatTemplate):
    """One of these files, given tools and calls in the shape templates are commonly written for. An error in it is the
    request's: a 400 that says what is wrong."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        messages = [{**m, "tool_calls": [_call(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m
                    for m in messages]
        if tools:
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        try:
            return super().render(messages, tools, add_generation_prompt, **kwargs)
        except (jinja2.TemplateError, TypeError) as e:
            raise ValueError(f"the chat template could not be used: {e}") from None


class ChatTemplates:
    def __init__(self, folder: Path, dialect: str):
        self.folder, self.dialect = folder / FOLDER / dialect, dialect
        self._read: dict[str, tuple] = {}

    def get(self, name) -> ChatTemplate:
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError("chat_template_kwargs.template must be the name of a chat template")
        path = self.folder / f"{name}.jinja"
        try:
            stat = path.stat()
        except OSError:
            raise ValueError(f"there is no chat template {name!r} for this model") from None
        stamp = (stat.st_mtime_ns, stat.st_size)
        known = self._read.get(name)
        if known is None or known[0] != stamp:
            known = self._read[name] = (stamp, self._load(path, stat.st_size))
        if isinstance(known[1], str):
            raise ValueError(f"the chat template {name!r} can't be used: {known[1]}")
        return known[1]

    @staticmethod
    def _load(path: Path, size: int) -> ChatTemplate | str:
        """The template, or what is wrong with it."""
        if size > LIMIT:
            return "it is over 1 MiB"
        try:
            return UserTemplate(path.read_text(encoding="utf-8"))
        except jinja2.TemplateSyntaxError as e:
            return f"line {e.lineno}: {e.message}"
        except (OSError, UnicodeDecodeError, jinja2.TemplateError) as e:
            return str(e)

    def row(self) -> dict:
        """What this model's row in /v1/models says of them: the names a request may use, and why others can't be."""
        names, broken = [], {}
        for name in sorted(p.stem for p in self.folder.glob("*.jinja")):
            if name == OWN or not NAME.fullmatch(name):
                continue
            try:
                self.get(name)
                names.append(name)
            except ValueError as e:
                broken[name] = str(e)
        return {"dialect": self.dialect, "names": names, "broken": broken}
