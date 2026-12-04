"""Input reading, output escaping and exit codes shared by the commands."""

import argparse
import errno
import io
import json
import os
import sys
from typing import Any, Iterable, Iterator, List, NoReturn, Optional, Tuple

EXIT_OK = 0
EXIT_GARBLED = 1
EXIT_ERROR = 2


class CliError(Exception):
    """User-facing error; message goes to stderr with exit code 2."""


def read_lines(handle: Iterable[str]) -> Iterator[str]:
    """Yield lines split on "\n" only, dropping one trailing "\r".

    ``str.splitlines`` would also split on form feeds, information
    separators, NEL and the Unicode line and paragraph separators, hiding
    the very characters some strategies detect. Open handles with
    ``newline="\n"``; ``newline=""`` would still end lines at a bare "\r".
    A UTF-8 byte order mark at the start of the input is dropped.
    """
    first = True
    for chunk in handle:
        if first:
            first = False
            if chunk.startswith("\ufeff"):
                chunk = chunk[1:]
        if chunk.endswith("\n"):
            chunk = chunk[:-1]
        if chunk.endswith("\r"):
            chunk = chunk[:-1]
        yield chunk


def open_text(path: str) -> Any:
    return open(path, encoding="utf-8", errors="replace", newline="\n")


def load_allowlist(path: str) -> List[str]:
    try:
        with open_text(path) as handle:
            lines = list(read_lines(handle))
    except OSError as error:
        raise CliError(f"cannot read allowlist {path}: {error}")
    words = []
    for line in lines:
        word = line.split("#", 1)[0].strip()
        if word:
            words.append(word)
    return words


def read_stdin() -> Iterator[str]:
    buffer = getattr(sys.stdin, "buffer", None)
    if buffer is None:
        yield from read_lines(sys.stdin)
        return
    wrapper = io.TextIOWrapper(
        buffer, encoding="utf-8", errors="replace", newline="\n"
    )
    try:
        yield from read_lines(wrapper)
    finally:
        # Detach so collecting the wrapper never closes sys.stdin.
        wrapper.detach()


def iter_lines(inputs: List[str]) -> Iterator[str]:
    sources = inputs or ["-"]
    for source in sources:
        if source == "-":
            yield from read_stdin()
            continue
        try:
            handle = open_text(source)
        except OSError as error:
            raise CliError(f"cannot read {source}: {error}")
        with handle:
            try:
                for line in read_lines(handle):
                    yield line
            except OSError as error:
                raise CliError(f"cannot read {source}: {error}")


def split_names(
    value: Optional[str], option: str, allow_empty: bool = False
) -> Optional[List[str]]:
    """Comma list of names; None when the option was not given. An
    option given with no names is a usage error unless allow_empty."""
    if value is None:
        return None
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names and not allow_empty:
        raise CliError(f"{option} needs at least one name")
    return names


def field_problem(obj: Any, field: str) -> Optional[str]:
    if not isinstance(obj, dict):
        return "not a JSON object"
    if field not in obj:
        return f"missing field '{field}'"
    if not isinstance(obj[field], str):
        return f"field '{field}' is not a string"
    return None


def numbered_inputs(args: argparse.Namespace) -> Iterable[Tuple[int, str]]:
    """The -t texts, or else the lines of the inputs, numbered from 1."""
    if args.text is not None:
        return enumerate(args.text, 1)
    return enumerate(iter_lines(args.inputs), 1)


def parse_field_line(line: str, field: str) -> Tuple[Any, Optional[str]]:
    """A --field input line as a JSON object, or the problem with it."""
    try:
        obj = json.loads(line)
    except ValueError as error:
        return None, f"invalid JSON: {error}"
    return obj, field_problem(obj, field)


# Tab plus every character str.splitlines() breaks on, as Python escapes.
_ROW_ESCAPES = str.maketrans(
    {
        "\t": "\\t",
        "\n": "\\n",
        "\r": "\\r",
        "\x0b": "\\x0b",
        "\x0c": "\\x0c",
        "\x1c": "\\x1c",
        "\x1d": "\\x1d",
        "\x1e": "\\x1e",
        "\x85": "\\x85",
        "\u2028": "\\u2028",
        "\u2029": "\\u2029",
    }
)


def escape_text(text: str) -> str:
    """Keep one text on one row for any line reader, even splitlines().

    Tabs and line breaks become Python escapes. Backslashes are left alone,
    so the text column of text and TSV output is not reversible; JSONL is
    the lossless format.
    """
    return text.translate(_ROW_ESCAPES)


def is_closed_pipe(error: OSError) -> bool:
    """Whether a write failed because the reader closed the pipe.

    POSIX raises BrokenPipeError. On Windows a write after the reader has
    gone fails with ERROR_NO_DATA, which the C runtime reports as a plain
    OSError with errno EINVAL; a write blocked when the reader goes gets
    ERROR_BROKEN_PIPE, which is BrokenPipeError.
    """
    if isinstance(error, BrokenPipeError):
        return True
    return sys.platform == "win32" and error.errno == errno.EINVAL


def _raise_write_error(error: OSError) -> NoReturn:
    if is_closed_pipe(error) and not isinstance(error, BrokenPipeError):
        raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE)) from error
    raise error


class DataWriter(io.TextIOWrapper):
    """Text writer for data output: rows end in "\n" on every platform, and
    a closed downstream pipe always surfaces as BrokenPipeError."""

    def write(self, text: str) -> int:
        try:
            return super().write(text)
        except OSError as error:
            _raise_write_error(error)

    def flush(self) -> None:
        try:
            super().flush()
        except OSError as error:
            _raise_write_error(error)


def open_stdout(
    errors: str = "strict", line_buffering: bool = False
) -> Optional[DataWriter]:
    """A UTF-8 DataWriter over sys.stdout's buffer, regardless of locale or
    console code page; None when sys.stdout has no buffer. Hand it back
    with release_stdout so sys.stdout is never closed."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        return None
    sys.stdout.flush()
    return DataWriter(
        buffer,
        encoding="utf-8",
        errors=errors,
        newline="\n",
        line_buffering=line_buffering,
    )


def release_stdout(writer: Optional[DataWriter]) -> None:
    """Flush and detach a writer from open_stdout; a closed pipe here is
    quiet, as it is during the run."""
    if writer is None:
        return
    try:
        writer.flush()
    except BrokenPipeError:
        silence_stdout()
    # Detach so collecting the wrapper never closes sys.stdout.
    writer.detach()


def silence_stdout() -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        pass
