"""Logging setup for scripts (stdlib only). Library modules only call `logging.getLogger(__name__)`."""
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ANSI escape codes
RESET, DIM, CYAN = "\033[0m", "\033[2m", "\033[36m"
LEVEL_COLORS = {"DEBUG": "\033[34m", "INFO": "\033[32m", "WARNING": "\033[33m",
                "ERROR": "\033[31m", "CRITICAL": "\033[1;31m"}  # blue, green, yellow, red, bold red


class ColorFormatter(logging.Formatter):
    """FORMAT with a dim time, a colored level and a cyan logger name."""

    def format(self, record: logging.LogRecord) -> str:
        color = LEVEL_COLORS.get(record.levelname, "")
        return (f"{DIM}{self.formatTime(record, DATE_FORMAT)}{RESET} "
                f"{color}{record.levelname}{RESET} {CYAN}{record.name}{RESET}: "
                + super().format(record))


def use_color(stream) -> bool:
    """Color only in a terminal, and not when NO_COLOR is set (https://no-color.org)."""
    return stream.isatty() and "NO_COLOR" not in os.environ


def setup_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> None:
    """Log to the console (colored in a terminal) and, if given, append to `log_file`
    (plain text; its folder is created)."""
    console = logging.StreamHandler(sys.stdout)
    if use_color(sys.stdout):
        if os.name == "nt":
            os.system("")  # makes the classic Windows console interpret ANSI codes
        console.setFormatter(ColorFormatter("%(message)s"))
    else:
        console.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
    handlers = [console]

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
        handlers.append(file_handler)
    logging.basicConfig(level=level, handlers=handlers, force=True)


def minutes(since: float) -> str:
    """Time since `since` (time.perf_counter), as minutes or hours."""
    elapsed = (time.perf_counter() - since) / 60
    return f"{elapsed:.1f} min" if elapsed < 90 else f"{elapsed / 60:.1f} h"
