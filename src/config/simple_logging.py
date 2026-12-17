"""Project-local logging: 20 MB, five backups, and repeated-warning summaries."""
import atexit
import fcntl
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import sys

MAX_BYTES = 20_000_000
BACKUPS = 5
_WARNING = re.compile(r'\.py:\d+: \w*Warning:|\bWARNING\b')
_NEW_RECORD = re.compile(r'^\d{4}-\d\d-\d\d|^(?:INFO|ERROR|CRITICAL|DEBUG|WARNING):|^(?:INICIO|FIM|Fim|ETAPA|PROGRESSO|LOG|FILA|DADOS)[:= ]')


class RotatingLog(RotatingFileHandler):
    """A tiny lock protects rotation when multiple workers write to the same log."""
    def __init__(self, path, max_bytes=MAX_BYTES, backups=BACKUPS):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        super().__init__(path, maxBytes=max_bytes, backupCount=backups, encoding='utf-8', delay=True)

    def emit(self, record):
        with open(self.baseFilename + '.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                # Reopening avoids writing into a backup rotated by another worker.
                super().emit(record)
            finally:
                if self.stream is not None:
                    self.stream.close()
                    self.stream = None


class RepeatedWarnings(logging.Filter):
    def __init__(self, emit_summary):
        super().__init__()
        self.groups = {}
        self.emit_summary = emit_summary
        atexit.register(self.flush)

    def message(self, text):
        key = re.sub(r'(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', '#', text)
        if key not in self.groups:
            if len(self.groups) >= 500:
                self.flush()
                self.groups.clear()
            self.groups[key] = [text.splitlines()[0][:500], 0, 0]
            return text
        group = self.groups[key]
        group[1] += 1
        group[2] += 1
        if group[2] >= 1000:
            result = self.summary(group)
            group[2] = 0
            return result
        return None

    @staticmethod
    def summary(group):
        return f'AVISOS_REPETIDOS: {group[2]} repeticoes adicionais; acumuladas={group[1]}; exemplo={group[0]}'

    def flush(self):
        for group in self.groups.values():
            if group[2]:
                text = self.summary(group)
                group[2] = 0
                self.emit_summary(text)

    def filter(self, record):
        if record.levelno != logging.WARNING or 'AVISOS_REPETIDOS:' in record.getMessage():
            return True
        if hasattr(record, '_simple_log_allowed'):
            return record._simple_log_allowed
        result = self.message(record.getMessage())
        record._simple_log_allowed = result is not None
        if result is not None:
            record.msg, record.args = result, ()
        return record._simple_log_allowed


_filters = []


def configure_logging(root):
    path = Path(root) / 'realtime.log'
    for previous in _filters:
        previous.flush()
        atexit.unregister(previous.flush)
    _filters.clear()
    stream = logging.StreamHandler()
    handlers = [stream]
    if os.environ.get('CLIMATE_MANAGED_LOG') != '1':
        handlers.append(RotatingLog(path))
        def summary(text):
            record = logging.LogRecord('logging', logging.WARNING, __file__, 0, text, (), None)
            logging.getLogger().handle(record)
        warnings_filter = RepeatedWarnings(summary)
        _filters.append(warnings_filter)
        for handler in handlers:
            handler.addFilter(warnings_filter)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    for handler in handlers:
        handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    logging.captureWarnings(True)
    return path


def capture(path):
    """The one disk writer used by shell launchers; exceptions are never filtered."""
    writer = RotatingLog(path)
    writer.setFormatter(logging.Formatter('%(message)s'))
    def output(text):
        writer.emit(logging.makeLogRecord({'msg': text.rstrip('\n'), 'levelno': logging.INFO}))
        try:
            print(text.rstrip('\n'), flush=True)
        except BrokenPipeError:
            pass
    repeated = RepeatedWarnings(output)
    pending = []
    def flush_warning():
        if pending:
            result = repeated.message(''.join(pending).rstrip('\n'))
            if result is not None:
                output(result)
            pending.clear()
    try:
        for line in sys.stdin:
            error = ('Traceback (most recent call last)' in line or
                     bool(re.search(r'\b(?:ERROR|CRITICAL)\b', line)) or
                     bool(re.match(r'^\w*(?:Error|Exception):', line)))
            warning = bool(_WARNING.search(line)) and not error and 'AVISOS_REPETIDOS:' not in line
            if pending and (warning or error or _NEW_RECORD.search(line) or not line.strip()):
                flush_warning()
            if warning:
                pending.append(line)
            elif pending:
                pending.append(line)
                if sum(map(len, pending)) > 65536:
                    flush_warning()
            else:
                output(line)
        flush_warning()
        repeated.flush()
    finally:
        writer.close()


if __name__ == '__main__':
    capture(Path(sys.argv[1]))
