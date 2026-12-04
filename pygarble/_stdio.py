"""Stdout plumbing shared by the pygarble and pygarble-screen commands.

Both write data (TSV, JSONL, redacted documents), so output is UTF-8 with
"\n" line endings on every platform, and a reader that closes the pipe
early (``| head``) ends the command quietly.
"""

import errno
import io
import os
import sys
from typing import NoReturn, Optional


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


class StdoutError(Exception):
    """Standard output is missing, closed or failed to take a write.

    Deliberately not an OSError, so callers cannot mistake it for an input
    or backend failure. A closed pipe is BrokenPipeError instead.
    """


def _raise_write_error(error: OSError) -> NoReturn:
    if isinstance(error, BrokenPipeError):
        raise error
    if is_closed_pipe(error):
        raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE)) from error
    raise StdoutError("cannot write output") from error


class DataWriter(io.TextIOWrapper):
    """Text writer for data output: rows end in "\n" on every platform, a
    closed downstream pipe always surfaces as BrokenPipeError and any other
    write failure as StdoutError. It borrows sys.stdout's buffer, so
    closing it (also when it is garbage-collected) never closes that."""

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

    def close(self) -> None:
        # The buffer belongs to sys.stdout; release_stdout detaches it.
        pass


def open_stdout(
    errors: str = "strict", line_buffering: bool = False
) -> Optional[DataWriter]:
    """A UTF-8 DataWriter over sys.stdout's buffer, regardless of locale or
    console code page; None when sys.stdout has no buffer. Raises
    StdoutError when sys.stdout is missing or closed. Hand the writer back
    with release_stdout."""
    stdout = sys.stdout
    if stdout is None or stdout.closed:
        raise StdoutError("cannot write output")
    buffer = getattr(stdout, "buffer", None)
    if buffer is None:
        return None
    stdout.flush()
    return DataWriter(
        buffer,
        encoding="utf-8",
        errors=errors,
        newline="\n",
        line_buffering=line_buffering,
    )


def release_stdout(writer: Optional[DataWriter]) -> None:
    """Detach a writer from open_stdout; never raises and never closes
    sys.stdout. Callers flush inside their own error handling first, so
    output still pending here has already failed and is dropped."""
    if writer is None:
        return
    try:
        writer.detach()
    except (OSError, StdoutError, ValueError):
        silence_stdout()


def silence_stdout() -> None:
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        pass
