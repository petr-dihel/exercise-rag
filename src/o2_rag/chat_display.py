"""Text-only display boundary for Gradio's built-in chatbot and saved history."""

import html

import gradio as gr
from gradio.components.chatbot import TextMessage


class TextOnlyChatbot(gr.Chatbot):
    # Reuse the built-in frontend; only the public data conversion methods differ.
    is_template = True

    @classmethod
    def get_component_class_id(cls):
        return gr.Chatbot.get_component_class_id()

    def postprocess(self, value):
        safe = []
        for message in value or []:
            content = message["content"]
            parts = content if isinstance(content, list) else [content]
            texts = []
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "text":
                    part = part.get("text")
                if not isinstance(part, str):
                    raise TypeError("Only text chat content is supported")
                texts.append({"type": "text", "text": html.escape(part)})
            safe.append({"role": message["role"], "content": texts})
        return super().postprocess(safe)

    def preprocess(self, payload):
        if payload and any(
            not isinstance(part, TextMessage)
            for message in payload.root
            for part in message.content
        ):
            raise TypeError("Only text chat content is supported")
        messages = super().preprocess(payload)
        for message in messages:
            for part in message["content"]:
                # Undo exactly our transport encoding; the next display escapes again.
                part["text"] = html.unescape(part["text"])
        return messages
