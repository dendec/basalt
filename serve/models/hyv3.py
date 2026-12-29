"""Hy-MT3 translation with the checkpoint's default no-thinking prompt."""
from serve import frontend
from serve.models import Dialect


class HyV3(Dialect):
    name = "hyv3"
    stop_texts = ("<eos:6124c78e>",)
    reasoning_close = "</think>"
    default_thinking = False
    caps = {**Dialect.caps, "supports_system_role": True, "supports_reasoning_effort": True}

    def template(self, source):
        return frontend.ChatTemplate(source)

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low or high")
        return "low" if level == "low" else "high"

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        thinking = out.pop("enable_thinking", None)
        if thinking is False:
            out["reasoning_effort"] = "no_think"
        elif thinking:
            out.setdefault("reasoning_effort", "high")
        return out

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)
