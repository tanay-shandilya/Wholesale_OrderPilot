import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "orderpilot.log"


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects for easy parsing."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Merge custom fields passed via `extra={"extra_data": {...}}`
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_entry.update(record.extra_data)
        return json.dumps(log_entry, ensure_ascii=False)


def get_logger(name: str = "orderpilot") -> logging.Logger:
    logger = logging.getLogger(name)

    # Prevent duplicate handlers when Streamlit reruns the script
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    # 1. Rotating File Handler (max 5 MB per file, keeps 3 backups) -> JSON format
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(JsonFormatter())

    # 2. Console Handler -> Clean human-readable format
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s | %(name)s | %(message)s", "%H:%M:%S")
    )

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False
    return logger