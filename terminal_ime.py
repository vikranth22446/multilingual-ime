#!/usr/bin/env python3
"""
Terminal UI for the multilingual IME prototype.

Traditional split-view: input buffer on top, committed text below.
Supports candidate grid expansion and inline segment editing.

Controls:
  Type        : input characters
  1-9         : select candidate by number
  Space/Enter : commit top candidate
  Backspace   : delete last character
  Tab         : force cycle detected language
  ↓ / ↑       : scroll candidate pages
  → / ←       : expand grid / navigate committed segments
  Enter       : (edit mode) re-convert selected segment
  Esc         : quit
"""

import curses
import io
import sys
import time

_real_stdout = sys.stdout
sys.stdout = io.StringIO()

from ime_core import IMEState, display_width, is_sentence_boundary

sys.stdout = _real_stdout


class TerminalIME:
    def __init__(self):
        self.ime = IMEState()

        self.input_buffer: str = ""
        self.committed_text: str = ""
        self.committed_segments: list[tuple[str, str]] = []

        self.status_msg: str = ""
        self._start_time: float = time.time()
        self._word_count: int = 0
        self.expanded: bool = False
        self.candidate_page: int = 0
        self.compact_size: int = 5
        self.cols_per_row: int = 3
        self.editing_segment: int = -1

    # ── Candidate management ────────────────────────────────────────────

    def update(self):
        self.ime.update_candidates(self.input_buffer)

    def commit(self, candidate_text: str):
        """Commit a candidate to the output."""
        reading = self.input_buffer

        text = self.ime.commit(reading, candidate_text)

        if self.editing_segment >= 0:
            self.committed_segments[self.editing_segment] = (reading, text)
            self.committed_text = "".join(seg[1] for seg in self.committed_segments)
            self.editing_segment = -1
        else:
            self.committed_text += text
            self.committed_segments.append((reading, text))

        if is_sentence_boundary(text):
            self.ime.reset_context()

        self._word_count += 1
        self.input_buffer = ""
        self.ime.force_lang = None
        self.expanded = False
        self.candidate_page = 0
        self.update()

    # ── Drawing ─────────────────────────────────────────────────────────

    def draw(self, stdscr):
        stdscr.clear()
        h, w = stdscr.getmaxyx()
        self._init_colors()

        row = self._draw_title(stdscr, w, 0)
        row = self._draw_output(stdscr, w, row)
        row = self._draw_input(stdscr, w, row)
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
        title = " Multilingual IME "
        pad = (w - len(title)) // 2
        stdscr.addstr(row, 0, "─" * pad + title + "─" * (w - pad - len(title)),
                      curses.color_pair(1))
        return row + 1

    def _draw_output(self, stdscr, w, row):
        stdscr.addstr(row, 0, "Output: ", curses.color_pair(1))
        if self.committed_segments:
            col = 8
            for idx, (_, text) in enumerate(self.committed_segments):
                if text == "\n":
                    row += 1
                    col = 8
                    continue
                if col + display_width(text) >= w - 1:
                    row += 1
                    col = 8
                attr = curses.color_pair(5) | curses.A_BOLD if idx == self.editing_segment \
                    else curses.color_pair(2) | curses.A_BOLD
                stdscr.addstr(row, col, text, attr)
                col += display_width(text)
        elif not self.committed_text:
            stdscr.addstr(row, 8, "(empty)", curses.color_pair(2) | curses.A_BOLD)
        else:
            stdscr.addstr(row, 8, self.committed_text[:w - 9],
                          curses.color_pair(2) | curses.A_BOLD)
        return row + 2

    def _draw_input(self, stdscr, w, row):
        stdscr.addstr(row, 0, "Input:  ", curses.color_pair(1))
        if self.input_buffer:
            stdscr.addstr(row, 8, self.input_buffer,
                          curses.color_pair(3) | curses.A_UNDERLINE)
            cursor_x = 8 + display_width(self.input_buffer)
            if cursor_x < w:
                stdscr.addstr(row, cursor_x, "▎", curses.color_pair(3))
        else:
            stdscr.addstr(row, 8, "▎", curses.color_pair(3))
        return row + 2

    def _draw_language_bar(self, stdscr, w, row):
        stdscr.addstr(row, 0, "Language:", curses.color_pair(1))
        row += 1
        if not self.ime.probs:
            return row + 1

        bar_w = min(30, w - 16)
        for label, key, color in [("JP", "japanese", 6), ("CN", "chinese", 7), ("EN", "english", 8)]:
            prob = self.ime.probs.get(key, 0)
            filled = int(prob * bar_w)
            bar = "█" * filled + "░" * (bar_w - filled)
            is_detected = self.ime.detected_lang == key
            is_forced = self.ime.force_lang == key
            marker = " ◀" if is_detected else "  "
            forced = " (forced)" if is_forced else ""
            line = f"  {label} {bar} {prob:>5.0%}{marker}{forced}"
            stdscr.addstr(row, 0, line[:w - 1], curses.color_pair(color))
            row += 1
        return row + 1

    def _draw_candidates(self, stdscr, h, w, row):
        candidates = self.ime.candidates
        total = len(candidates)

        # Header
        if total > 0:
            hints = []
            if total > self.compact_size:
                hints.append("↓↑:scroll")
            if not self.expanded and total > self.compact_size:
                hints.append("→:grid")
            if self.expanded:
                hints.append("←:list")
            if self.candidate_page > 0:
                hints.append(f"pg {self.candidate_page + 1}")
            hint_str = "  " + "  ".join(hints) if hints else ""
            stdscr.addstr(row, 0, f"Candidates ({total}):{hint_str}", curses.color_pair(1))
        else:
            stdscr.addstr(row, 0, "Candidates:", curses.color_pair(1))
        row += 1

        if not candidates:
            msg = "(no matches)" if self.input_buffer else "(type to see candidates)"
            stdscr.addstr(row, 0, f"  {msg}", curses.A_DIM)
            return row + 1

        start = self.candidate_page * self.compact_size
        if self.expanded:
            row = self._draw_grid(stdscr, h, w, row, start)
        else:
            row = self._draw_vertical(stdscr, h, w, row, start)
        return row

    def _draw_vertical(self, stdscr, h, w, row, start):
        candidates = self.ime.candidates
        total = len(candidates)
        max_show = min(self.compact_size, total - start, h - row - 4)

        for i in range(start, start + max_show):
            c = candidates[i]
            reading = f"  [{c['reading']}]" if "reading" in c else ""
            partial = " ·partial" if c.get("partial") else ""
            line = f"  {i + 1}. {c['text']}{reading}{partial}"
            if display_width(line) >= w - 1:
                truncated = ""
                for ch in line:
                    if display_width(truncated + ch) >= w - 1:
                        break
                    truncated += ch
                line = truncated
            stdscr.addstr(row, 0, line, curses.A_BOLD if i == 0 else 0)
            row += 1

        remaining = total - start - max_show
        if remaining > 0:
            stdscr.addstr(row, 2, f"↓ {remaining} more", curses.A_DIM)
            row += 1
        return row

    def _draw_grid(self, stdscr, h, w, row, start):
        candidates = self.ime.candidates
        total = len(candidates)
        max_grid_rows = max(1, h - row - 5)
        per_page = self.cols_per_row * max_grid_rows
        page_start = self.candidate_page * per_page
        page_end = min(total, page_start + per_page)

        for grid_start in range(page_start, page_end, self.cols_per_row):
            col = 2
            for i in range(grid_start, min(grid_start + self.cols_per_row, page_end)):
                c = candidates[i]
                reading = f"[{c['reading']}]" if "reading" in c else ""
                label = f"{i + 1}.{c['text']}{reading}"
                label_w = display_width(label)
                if col + label_w + 2 >= w:
                    break
                stdscr.addstr(row, col, label, curses.A_BOLD if i == 0 else 0)
                col += label_w + 3
            row += 1

        remaining = total - page_end
        if remaining > 0:
            stdscr.addstr(row, 2, f"↓ {remaining} more", curses.A_DIM)
            row += 1
        return row

    def _draw_help(self, stdscr, h, w, row):
        help_row = h - 2
        if help_row <= row + 1:
            return
        stdscr.addstr(help_row, 0, "─" * (w - 1), curses.color_pair(1))
        help_text = "1-9:select  ↓↑:expand  ←→:edit  Space:commit  ^N:newline  Tab:lang  Bksp:del  Esc:quit"
        stdscr.addstr(help_row + 1, 0, help_text[:w - 1], curses.A_DIM)

        # Words/sec counter (bottom right)
        elapsed = time.time() - self._start_time
        if elapsed > 0 and self._word_count > 0:
            wpm = self._word_count / elapsed * 60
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

        self.update()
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
            self._scroll_down()
        elif code == curses.KEY_UP:
            self._scroll_up()
        elif code == curses.KEY_LEFT:
            self._handle_left()
        elif code == curses.KEY_RIGHT:
            self._handle_right()
        elif code in (curses.KEY_BACKSPACE, 127, 8):
            self._handle_backspace()
        elif code == 9:  # Tab
            self.status_msg = self.ime.cycle_forced_lang()
            self.update()
        elif code == 14:  # Ctrl+N — newline
            self._handle_newline()
        elif code == 32:  # Space
            self._handle_space()
        elif code in (10, 13):  # Enter
            self._handle_enter()
        elif isinstance(key, str) and key in "123456789":
            self._handle_digit(key)
        elif isinstance(key, str) and key.isprintable() and code >= 32:
            self.input_buffer += key
            self.status_msg = ""
            self.candidate_page = 0
            self.editing_segment = -1
            self.update()

        return False

    def _scroll_down(self):
        if not self.ime.candidates:
            return
        total = len(self.ime.candidates)
        if self.expanded:
            per_page = self.cols_per_row * max(1, curses.LINES - 18)
        else:
            per_page = self.compact_size
        if (self.candidate_page + 1) * per_page < total:
            self.candidate_page += 1

    def _scroll_up(self):
        if self.candidate_page > 0:
            self.candidate_page -= 1

    def _handle_left(self):
        if self.expanded:
            self.expanded = False
            self.candidate_page = 0
        elif not self.input_buffer and self.committed_segments:
            if self.editing_segment < 0:
                self.editing_segment = len(self.committed_segments) - 1
            elif self.editing_segment > 0:
                self.editing_segment -= 1
            seg = self.committed_segments[self.editing_segment]
            self.status_msg = f"Editing: {seg[1]} (←→ navigate, Enter to re-convert, Del to remove)"

    def _handle_right(self):
        if self.editing_segment >= 0:
            if self.editing_segment < len(self.committed_segments) - 1:
                self.editing_segment += 1
                seg = self.committed_segments[self.editing_segment]
                self.status_msg = f"Editing: {seg[1]} (←→ navigate, Enter to re-convert, Del to remove)"
            else:
                self.editing_segment = -1
                self.status_msg = ""
        elif self.ime.candidates and not self.expanded:
            self.expanded = True
            self.candidate_page = 0

    def _handle_backspace(self):
        if self.editing_segment >= 0:
            removed = self.committed_segments.pop(self.editing_segment)
            self.committed_text = "".join(seg[1] for seg in self.committed_segments)
            self.status_msg = f"Removed: {removed[1]}"
            if self.editing_segment >= len(self.committed_segments):
                self.editing_segment = len(self.committed_segments) - 1
            if not self.committed_segments:
                self.editing_segment = -1
                self.status_msg = ""
        elif self.input_buffer:
            self.input_buffer = self.input_buffer[:-1]
            self.status_msg = ""
            self.candidate_page = 0
            self.update()
        elif self.committed_segments:
            removed = self.committed_segments.pop()
            self.committed_text = "".join(seg[1] for seg in self.committed_segments)
            self.status_msg = f"Removed: {removed[1]}"

    def _handle_newline(self):
        if self.input_buffer:
            if self.ime.candidates:
                self.commit(self.ime.candidates[0]["text"])
            else:
                self.commit(self.input_buffer)
        self.committed_text += "\n"
        self.committed_segments.append(("", "\n"))
        self.status_msg = ""

    def _handle_space(self):
        if self.input_buffer:
            if self.ime.candidates:
                self.commit(self.ime.candidates[0]["text"])
            else:
                self.commit(self.input_buffer)
            self.status_msg = ""
        self.committed_text += " "
        self.committed_segments.append(("", " "))

    def _handle_enter(self):
        if self.editing_segment >= 0 and not self.input_buffer:
            reading, text = self.committed_segments[self.editing_segment]
            self.input_buffer = reading if reading else text
            self.status_msg = f"Re-converting: {text}"
            self.update()
        elif self.input_buffer:
            if self.ime.candidates:
                self.commit(self.ime.candidates[0]["text"])
                self.status_msg = ""
            else:
                self.commit(self.input_buffer)
                self.status_msg = "Committed raw input"

    def _handle_digit(self, key: str):
        idx = int(key) - 1
        if self.input_buffer and idx < len(self.ime.candidates):
            selected = self.ime.candidates[idx]["text"]
            self.status_msg = f"Selected: {selected}"
            self.commit(selected)


def main():
    print("Loading dictionaries...")
    ime = TerminalIME()
    print("Ready! Launching terminal UI...\n")
    curses.wrapper(ime.run)
    print(f"\nFinal output: {ime.committed_text}")
    print(f"User history: {ime.ime.history.stats()}")


if __name__ == "__main__":
    main()
