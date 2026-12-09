"""Bounded, opt-in JSON Lines evidence for server operators."""
import json
import logging
import os
import threading
from pathlib import Path
from uuid import uuid4


LOGGER = logging.getLogger(__name__)


class BatchDiagnostics:
    def __init__(self, directory, session_id, byte_limit):
        self.path = Path(directory) / f"{session_id}-{uuid4().hex}.jsonl"
        self.limit = byte_limit
        self.written = 0
        self.closed = False
        self.lock = threading.Lock()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    def __call__(self, event, **fields):
        with self.lock:
            if self.closed:
                return
            try:
                line = (json.dumps(dict(event=event, **fields), allow_nan=False,
                                   separators=(",", ":")) + "\n").encode()
            except (TypeError, ValueError):
                line = b'{"event":"unserializable_evidence"}\n'
            if self.written + len(line) > self.limit - 64:
                line = b'{"event":"capacity_reached","omitted_events":true}\n'
                self.closed = True
                if self.written + len(line) > self.limit:
                    return
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "ab") as stream:
                    stream.write(line)
                self.written += len(line)
            except OSError:
                self.closed = True
                LOGGER.warning("Batch diagnostic recording stopped after a write error")

    def finish(self):
        with self.lock:
            self.closed = True
