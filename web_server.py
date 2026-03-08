#!/usr/bin/env python3
"""
Web-based demo for the Multilingual IME.

Run:
    uvicorn web_server:app --reload --port 8000

Then open http://localhost:8000 in a browser.
"""

import io
import json
import sys
import time

# Suppress stdout during import (dictionary loading prints)
_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from ime_core import IMEState, PUNCTUATION, map_punctuation, is_sentence_boundary
from japanese_ime import JapaneseIME
from chinese_ime import ChineseIME
from english_module import EnglishModule
from language_detector import LanguageDetector
from ngram_model import NgramModel

sys.stdout = _real_stdout

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

# Pre-load dictionaries once at startup (takes ~2-3s)
print("Loading dictionaries...")
_load_start = time.time()
_ngram = NgramModel()
_jp = JapaneseIME()
_cn = ChineseIME(ngram_model=_ngram)
_en = EnglishModule()
_det = LanguageDetector(_jp, _cn, _en)
SHARED_MODULES = (_ngram, _jp, _cn, _en, _det)
print(f"Dictionaries loaded in {time.time() - _load_start:.1f}s")

app = FastAPI(title="Multilingual IME Demo")

STATIC_DIR = Path(__file__).parent / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


class WebIME:
    """Server-side IME state for a single WebSocket connection."""

    def __init__(self):
        self.ime = IMEState(shared_modules=SHARED_MODULES)
        self.segments: list[tuple[str, str]] = []
        self.cursor: int = 0
        self.composing: str = ""
        self.candidate_page: int = 0
        self.page_size: int = 9
        self.status_msg: str = ""
        self._word_count: int = 0

    # ── Candidate / commit helpers (mirrors InlineIME) ───────────────

    def update_candidates(self):
        self.ime.update_candidates(self.composing)

    def commit_top(self):
        text = self.ime.candidates[0]["text"] if self.ime.candidates else self.composing
        self._do_commit(text)

    def commit_index(self, idx: int):
        if idx < len(self.ime.candidates):
            self._do_commit(self.ime.candidates[idx]["text"])

    def _do_commit(self, text: str):
        text = self.ime.commit(self.composing, text)
        self.segments.insert(self.cursor, (self.composing, text))
        self.cursor += 1
        self._word_count += 1
        self.composing = ""
        self.candidate_page = 0
        self.update_candidates()

    # ── Key handling ─────────────────────────────────────────────────

    def handle_key(self, key: str):
        if key == "ArrowDown":
            self._scroll_candidates(1)
        elif key == "ArrowUp":
            self._scroll_candidates(-1)
        elif key == "ArrowLeft":
            self._move_cursor(-1)
        elif key == "ArrowRight":
            self._move_cursor(1)
        elif key == "Backspace":
            self._handle_backspace()
        elif key == "Tab":
            self.status_msg = self.ime.cycle_forced_lang()
            self.update_candidates()
        elif key == "CtrlN":
            self._handle_newline()
        elif key == "Space":
            self._handle_space()
        elif key == "Enter":
            self._handle_enter()
        elif len(key) == 1 and key in "123456789":
            self._handle_digit(key)
        elif len(key) == 1 and key in PUNCTUATION:
            self._handle_punctuation(key)
        elif len(key) == 1 and key.isprintable():
            self.composing += key
            self.candidate_page = 0
            self.status_msg = ""
            self.update_candidates()

    def _scroll_candidates(self, direction: int):
        if not self.ime.candidates:
            return
        total = len(self.ime.candidates)
        if direction > 0 and (self.candidate_page + 1) * self.page_size < total:
            self.candidate_page += 1
        elif direction < 0 and self.candidate_page > 0:
            self.candidate_page -= 1

    def _move_cursor(self, direction: int):
        if self.composing:
            return
        new_pos = self.cursor + direction
        if 0 <= new_pos <= len(self.segments):
            self.cursor = new_pos
            if direction < 0 and self.cursor < len(self.segments):
                self.status_msg = f"cursor at: {self.segments[self.cursor][1]}"
            else:
                self.status_msg = ""

    def _handle_backspace(self):
        if self.composing:
            self.composing = self.composing[:-1]
            self.candidate_page = 0
            self.update_candidates()
        elif self.cursor > 0:
            removed = self.segments.pop(self.cursor - 1)
            self.cursor -= 1
            self.status_msg = f"deleted: {removed[1]}"

    def _handle_newline(self):
        if self.composing:
            self.commit_top()
        self.segments.insert(self.cursor, ("", "\n"))
        self.cursor += 1
        self.status_msg = ""

    def _handle_space(self):
        if self.composing:
            self.commit_top()
            self.status_msg = ""
        self.segments.insert(self.cursor, ("", " "))
        self.cursor += 1

    def _handle_enter(self):
        if self.composing:
            self.commit_top()
            self.status_msg = ""

    def _handle_digit(self, key: str):
        idx = int(key) - 1
        page_offset = self.candidate_page * self.page_size
        absolute_idx = page_offset + idx
        if self.composing and absolute_idx < len(self.ime.candidates):
            self.status_msg = f"selected: {self.ime.candidates[absolute_idx]['text']}"
            self.commit_index(absolute_idx)
        elif not self.composing:
            self.segments.insert(self.cursor, ("", key))
            self.cursor += 1

    def _handle_punctuation(self, key: str):
        if self.composing:
            self.commit_top()
        lang = self.ime.get_punctuation_lang()
        mapped = map_punctuation(key, lang)
        self.segments.insert(self.cursor, ("", mapped))
        self.cursor += 1
        self.status_msg = ""
        if key in ".!?" or mapped in "。！？":
            self.ime.reset_context()

    # ── State serialization ──────────────────────────────────────────

    def get_state(self) -> dict:
        from ime_core import apply_casing

        # Build composing preview
        composing_preview = ""
        if self.composing:
            if self.ime.candidates:
                composing_preview = apply_casing(self.composing, self.ime.candidates[0]["text"])
            else:
                composing_preview = self.composing

        # Serialize candidates for current page
        start = self.candidate_page * self.page_size
        end = min(start + self.page_size, len(self.ime.candidates))
        page_candidates = []
        for i in range(start, end):
            c = self.ime.candidates[i]
            entry = {"text": c["text"]}
            if "reading" in c:
                entry["reading"] = c["reading"]
            if c.get("partial"):
                entry["partial"] = True
            page_candidates.append(entry)

        return {
            "segments": [{"reading": r, "text": t} for r, t in self.segments],
            "cursor": self.cursor,
            "composing": self.composing,
            "composing_preview": composing_preview,
            "candidates": page_candidates,
            "candidate_page": self.candidate_page,
            "total_candidates": len(self.ime.candidates),
            "page_size": self.page_size,
            "probs": self.ime.probs if self.ime.probs else {"japanese": 0.33, "chinese": 0.33, "english": 0.34},
            "detected_lang": self.ime.detected_lang,
            "force_lang": self.ime.force_lang,
            "status_msg": self.status_msg,
            "word_count": self._word_count,
        }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ime = WebIME()
    ime.update_candidates()

    # Send initial state
    await ws.send_text(json.dumps(ime.get_state()))

    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "key":
                ime.handle_key(msg["key"])
            await ws.send_text(json.dumps(ime.get_state()))
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_server:app", host="0.0.0.0", port=8000, reload=True)
