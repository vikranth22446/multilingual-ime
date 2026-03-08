#!/usr/bin/env python3
"""
Inline IME — a real-keyboard-style terminal IME.

One continuous text area. The composing region appears inline (underlined).
Type naturally across languages with spaces. Punctuation auto-converts.

Controls:
  Type        : compose at cursor
  1-9         : select candidate
  Space       : commit top candidate + space
  Enter       : commit top candidate (no space)
  Backspace   : delete composing char, or delete char before cursor
  ← / →       : move cursor (when not composing)
  Tab         : force language cycle
  ↓ / ↑       : scroll candidates
  Esc         : quit
"""

import curses
import io
import sys
import time

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from ime_core import (
    IMEState, PUNCTUATION, SENTENCE_ENDINGS,
    display_width, map_punctuation, is_sentence_boundary,
)

sys.stdout = _real_stdout


class InlineIME:
    def __init__(self):
        self.ime = IMEState()

        # Text model: list of (reading, display_text) segments
        self.segments: list[tuple[str, str]] = []
        self.cursor: int = 0

        # Composition
        self.composing: str = ""
        self.candidate_page: int = 0
        self.page_size: int = 5
        self.status_msg: str = ""

        # Typing stats
        self._start_time: float = time.time()
        self._word_count: int = 0

    @property
    def full_text(self):
        return "".join(seg[1] for seg in self.segments)

    # ── Candidate management ────────────────────────────────────────────

    def update_candidates(self):
        self.ime.update_candidates(self.composing)

    def commit_top(self):
        """Commit the top candidate (or raw input if none)."""
        text = self.ime.candidates[0]["text"] if self.ime.candidates else self.composing
        self._do_commit(text)

    def commit_index(self, idx: int):
        """Commit candidate at the given index."""
        if idx < len(self.ime.candidates):
            self._do_commit(self.ime.candidates[idx]["text"])

    def _do_commit(self, text: str):
        """Commit text, insert segment, reset composing state."""
        text = self.ime.commit(self.composing, text)
        self.segments.insert(self.cursor, (self.composing, text))
        self.cursor += 1
        self._word_count += 1
        self.composing = ""
        self.candidate_page = 0
        self.update_candidates()

    # ── Drawing ─────────────────────────────────────────────────────────

    def draw(self, stdscr):
        stdscr.clear()
        h, w = stdscr.getmaxyx()
        self._init_colors()

        row = self._draw_title(stdscr, w, 0)
        row = self._draw_text_area(stdscr, w, row + 1)
        row = self._draw_typing_indicator(stdscr, w, row + 1)
        row = self._draw_language_bar(stdscr, w, row)
        row = self._draw_candidates(stdscr, h, w, row)
        self._draw_help(stdscr, h, w, row)

        stdscr.refresh()

    @staticmethod
    def _init_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)
        curses.init_pair(3, curses.COLOR_YELLOW, -1)
        curses.init_pair(4, curses.COLOR_MAGENTA, -1)
        curses.init_pair(5, curses.COLOR_WHITE, curses.COLOR_BLUE)
        curses.init_pair(6, curses.COLOR_RED, -1)
        curses.init_pair(7, curses.COLOR_GREEN, -1)
        curses.init_pair(8, curses.COLOR_BLUE, -1)

    def _draw_title(self, stdscr, w, row):
        title = " Inline IME "
        pad = (w - len(title)) // 2
        stdscr.addstr(row, 0, "─" * pad + title + "─" * (w - pad - len(title)),
                      curses.color_pair(1))
        return row + 1

    def _draw_text_area(self, stdscr, w, row):
        """Draw segments + inline composing preview + cursor."""
        col = 1

        # Segments before cursor
        for i in range(self.cursor):
            text = self.segments[i][1]
            if text == "\n":
                row += 1
                col = 1
                continue
            tw = display_width(text)
            if col + tw >= w - 1:
                row += 1
                col = 1
            stdscr.addstr(row, col, text, curses.color_pair(2))
            col += tw

        # Composing preview (underlined)
        from ime_core import apply_casing
        if self.composing:
            if self.ime.candidates:
                preview = apply_casing(self.composing, self.ime.candidates[0]["text"])
            else:
                preview = self.composing
            pw = display_width(preview)
            if col + pw >= w - 1:
                row += 1
                col = 1
            stdscr.addstr(row, col, preview,
                          curses.color_pair(3) | curses.A_UNDERLINE)
            col += pw

        # Cursor marker
        if col < w - 1:
            stdscr.addstr(row, col, "▏", curses.color_pair(3) | curses.A_BOLD)

        # Segments after cursor
        after_col = col + 1
        for i in range(self.cursor, len(self.segments)):
            text = self.segments[i][1]
            if text == "\n":
                row += 1
                after_col = 1
                continue
            tw = display_width(text)
            if after_col + tw >= w - 1:
                row += 1
                after_col = 1
            stdscr.addstr(row, after_col, text, curses.color_pair(2))
            after_col += tw

        return row + 1

    def _draw_typing_indicator(self, stdscr, w, row):
        if self.composing:
            stdscr.addstr(row, 0, f"  typing: {self.composing}"[:w - 1], curses.A_DIM)
            return row + 1
        return row

    def _draw_language_bar(self, stdscr, w, row):
        if not self.ime.probs:
            return row
        bar_w = min(20, w - 20)
        for label, key, color in [("JP", "japanese", 6), ("CN", "chinese", 7), ("EN", "english", 8)]:
            p = self.ime.probs.get(key, 0)
            filled = int(p * bar_w)
            bar = "█" * filled + "░" * (bar_w - filled)
            marker = "◀" if self.ime.detected_lang == key else " "
            forced = " forced" if self.ime.force_lang == key else ""
            line = f" {label} {bar} {p:>4.0%}{marker}{forced}"
            stdscr.addstr(row, 0, line[:w - 1], curses.color_pair(color))
            row += 1
        return row + 1

    def _draw_candidates(self, stdscr, h, w, row):
        candidates = self.ime.candidates
        if not candidates:
            if self.composing:
                stdscr.addstr(row, 1, "(no matches)", curses.A_DIM)
            return row + 1

        total = len(candidates)
        start = self.candidate_page * self.page_size
        end = min(start + self.page_size, total)
        for i in range(start, end):
            c = candidates[i]
            reading = f" [{c['reading']}]" if "reading" in c else ""
            partial = " ·" if c.get("partial") else ""
            line = f" {i + 1}. {c['text']}{reading}{partial}"
            # Truncate wide characters safely
            if display_width(line) >= w - 1:
                truncated = ""
                for ch in line:
                    if display_width(truncated + ch) >= w - 1:
                        break
                    truncated += ch
                line = truncated
            stdscr.addstr(row, 0, line, curses.A_BOLD if i == 0 else 0)
            row += 1
        if end < total:
            stdscr.addstr(row, 1, f"↓ {total - end} more", curses.A_DIM)
            row += 1
        return row

    def _draw_help(self, stdscr, h, w, row):
        help_row = h - 2
        if help_row <= row + 1:
            return
        stdscr.addstr(help_row, 0, "─" * (w - 1), curses.color_pair(1))
        help_text = "1-9:select  ↓↑:scroll  Space:commit+sp  Enter:commit  ^N:newline  Tab:lang  Esc:quit"
        stdscr.addstr(help_row + 1, 0, help_text[:w - 1], curses.A_DIM)

        # Words/sec counter (bottom right)
        elapsed = time.time() - self._start_time
        if elapsed > 0 and self._word_count > 0:
            wps = self._word_count / elapsed
            wpm = wps * 60
            stats = f"{self._word_count}w  {wpm:.0f}wpm"
            x = max(0, w - len(stats) - 1)
            stdscr.addstr(help_row + 1, x, stats, curses.color_pair(1))

        if self.status_msg and help_row > row + 2:
            stdscr.addstr(help_row - 1, 0, self.status_msg[:w - 1], curses.color_pair(4))

    # ── Event loop ──────────────────────────────────────────────────────

    def run(self, stdscr):
        curses.curs_set(0)
        stdscr.nodelay(False)
        stdscr.timeout(-1)

        self.update_candidates()
        self.draw(stdscr)

        while True:
            try:
                key = stdscr.get_wch()
            except curses.error:
                continue

            code = ord(key) if isinstance(key, str) else key

            if self._handle_key(key, code):
                break

            self.draw(stdscr)

        self.ime.history.save()

    def _handle_key(self, key, code) -> bool:
        """Handle a single keypress. Returns True to quit."""
        if code == 27:  # Esc
            return True

        if code == curses.KEY_DOWN:
            self._scroll_candidates(1)
        elif code == curses.KEY_UP:
            self._scroll_candidates(-1)
        elif code == curses.KEY_LEFT:
            self._move_cursor(-1)
        elif code == curses.KEY_RIGHT:
            self._move_cursor(1)
        elif code in (curses.KEY_BACKSPACE, 127, 8):
            self._handle_backspace()
        elif code == 9:  # Tab
            self.status_msg = self.ime.cycle_forced_lang()
            self.update_candidates()
        elif code == 14:  # Ctrl+N — newline
            self._handle_newline()
        elif code == 32:  # Space
            self._handle_space()
        elif code in (10, 13):  # Enter
            self._handle_enter()
        elif isinstance(key, str) and key in "123456789":
            self._handle_digit(key)
        elif isinstance(key, str) and key in PUNCTUATION:
            self._handle_punctuation(key)
        elif isinstance(key, str) and key.isprintable() and code >= 32:
            self.composing += key
            self.candidate_page = 0
            self.status_msg = ""
            self.update_candidates()

        return False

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
        if self.composing and idx < len(self.ime.candidates):
            self.status_msg = f"→ {self.ime.candidates[idx]['text']}"
            self.commit_index(idx)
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


def main():
    print("Loading dictionaries...")
    ime = InlineIME()
    print("Ready! Launching inline IME...\n")
    curses.wrapper(ime.run)
    print(f"\nFinal text: {ime.full_text}")
    print(f"User history: {ime.ime.history.stats()}")


if __name__ == "__main__":
    main()
