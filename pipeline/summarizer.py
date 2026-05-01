from dataclasses import asdict, dataclass, field
from typing import List, Optional

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration


@dataclass
class StructuredSummary:
    topic: str
    summary: str
    key_points: List[str] = field(default_factory=list)
    action_items: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


PROMPTS = {
    "topic": "Identify the main topic of the following transcript in a short phrase (max 10 words):\n\n{text}",
    "summary": "Summarize the following transcript in 2-3 concise sentences:\n\n{text}",
    "key_points": "Extract the key points from the following transcript as a numbered list. Each point should be one short sentence:\n\n{text}",
    "action_items": "Extract any action items, tasks, or next steps mentioned in the following transcript as a numbered list. If none, reply with 'None':\n\n{text}",
    "reduce_summary": "Combine the following partial summaries into one concise summary of 3-5 sentences:\n\n{text}",
}


class FlanT5Summarizer:
    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        device: Optional[str] = None,
        max_input_tokens: int = 512,
    ):
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load summarization model '{model_name}': {e}"
            ) from e
        self.model.eval()
        self.max_input_tokens = max_input_tokens
        # Reserve ~80 tokens of the input window for the prompt template wrapper.
        self._chunk_token_budget = max(64, max_input_tokens - 80)

    @torch.inference_mode()
    def _generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into chunks that fit within the prompt token budget.

        Splits on sentence-like boundaries when possible, falling back to a
        sliding token window for inputs without punctuation.
        """
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= self._chunk_token_budget:
            return [text]

        # Sentence-boundary split first; greedily pack sentences into chunks.
        sentences = self._split_sentences(text)
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0
        for sent in sentences:
            sent_len = len(self.tokenizer.encode(sent, add_special_tokens=False))
            if sent_len > self._chunk_token_budget:
                # Sentence alone exceeds the budget — fall through to token-window split.
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                chunks.extend(self._token_window_chunks(sent))
                continue
            if current_len + sent_len > self._chunk_token_budget and current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            current.append(sent)
            current_len += sent_len
        if current:
            chunks.append(" ".join(current))
        return chunks or self._token_window_chunks(text)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        out: List[str] = []
        buf = ""
        for ch in text:
            buf += ch
            if ch in ".!?" and len(buf.strip()) > 0:
                out.append(buf.strip())
                buf = ""
        if buf.strip():
            out.append(buf.strip())
        return out

    def _token_window_chunks(self, text: str) -> List[str]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        size = self._chunk_token_budget
        return [
            self.tokenizer.decode(ids[i : i + size], skip_special_tokens=True)
            for i in range(0, len(ids), size)
        ]

    @staticmethod
    def _parse_list(text: str) -> List[str]:
        if not text or text.strip().lower() in {"none", "n/a", "no action items"}:
            return []
        items: List[str] = []
        for raw in text.replace(";", "\n").splitlines():
            line = raw.strip()
            if not line:
                continue
            for prefix in ("-", "*", "•"):
                if line.startswith(prefix):
                    line = line[1:].strip()
                    break
            if line and line[0].isdigit():
                dot = line.find(".")
                if 0 < dot < 4:
                    line = line[dot + 1 :].strip()
            if line:
                items.append(line)
        return items

    @staticmethod
    def _dedupe(items: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for it in items:
            key = it.lower()
            if key not in seen:
                seen.add(key)
                out.append(it)
        return out

    def summarize(self, text: str) -> StructuredSummary:
        if not text.strip():
            return StructuredSummary(topic="", summary="", key_points=[], action_items=[])

        chunks = self._split_into_chunks(text)

        if len(chunks) == 1:
            chunk = chunks[0]
            return StructuredSummary(
                topic=self._generate(PROMPTS["topic"].format(text=chunk), max_new_tokens=30),
                summary=self._generate(PROMPTS["summary"].format(text=chunk), max_new_tokens=150),
                key_points=self._parse_list(
                    self._generate(PROMPTS["key_points"].format(text=chunk), max_new_tokens=250)
                ),
                action_items=self._parse_list(
                    self._generate(
                        PROMPTS["action_items"].format(text=chunk), max_new_tokens=200
                    )
                ),
            )

        # Map step: summarize each chunk and extract structured fields.
        partial_summaries: List[str] = []
        all_key_points: List[str] = []
        all_actions: List[str] = []
        for chunk in chunks:
            partial_summaries.append(
                self._generate(PROMPTS["summary"].format(text=chunk), max_new_tokens=150)
            )
            all_key_points.extend(
                self._parse_list(
                    self._generate(PROMPTS["key_points"].format(text=chunk), max_new_tokens=250)
                )
            )
            all_actions.extend(
                self._parse_list(
                    self._generate(
                        PROMPTS["action_items"].format(text=chunk), max_new_tokens=200
                    )
                )
            )

        # Reduce step: collapse partial summaries into one final summary + topic.
        joined = " ".join(partial_summaries)
        final_summary = self._generate(
            PROMPTS["reduce_summary"].format(text=joined), max_new_tokens=200
        )
        topic = self._generate(PROMPTS["topic"].format(text=joined), max_new_tokens=30)

        return StructuredSummary(
            topic=topic,
            summary=final_summary,
            key_points=self._dedupe(all_key_points),
            action_items=self._dedupe(all_actions),
        )
