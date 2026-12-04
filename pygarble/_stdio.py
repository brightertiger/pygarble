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
