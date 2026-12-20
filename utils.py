import asyncio
import base64
import functools
import io
import logging
from typing import Callable, Optional

from pypdf import PdfReader
from docx import Document


logger = logging.getLogger(__name__)


def log_calls(func):
    """Логирует начало и успешное завершение функции."""
    func_logger = logging.getLogger(func.__module__)

    if asyncio.iscoroutinefunction(func):

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            func_logger.info("start: %s", func.__qualname__)
            result = await func(*args, **kwargs)
            func_logger.info("finish: %s", func.__qualname__)
            return result

        return wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        func_logger.info("start: %s", func.__qualname__)
        result = func(*args, **kwargs)
        func_logger.info("finish: %s", func.__qualname__)
        return result

    return wrapper


MAX_TELEGRAM_MESSAGE_LENGTH = 4096


@log_calls
def split_text_into_chunks(text: str, max_length: int = MAX_TELEGRAM_MESSAGE_LENGTH) -> list[str]:
    """Разбивает длинный текст на части не более max_length символов.

    Разделение происходит по границам абзадов или слов, чтобы не разрывать
    слова и форматирование.

    Args:
        text: Исходный текст для разбиения.
        max_length: Максимальная длина одной части (по умолчанию 4096).

    Returns:
        Список текстовых частей, каждая не длиннее max_length символов.
    """
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text

    while len(remaining) > max_length:
        cut = remaining.rfind("\n", 0, max_length)
        if cut == -1:
            cut = remaining.rfind(" ", 0, max_length)
        if cut == -1 or cut < max_length // 2:
            cut = max_length
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()

    if remaining:
        chunks.append(remaining)

    return chunks


class DebounceBuffer:
    """Буферизирует входящие текстовые сообщения от одного пользователя
    с задержкой, чтобы склеить части длинного сообщения от Telegram.

    Каждый вызов add() сбрасывает таймер. По истечении задержки без новых
    сообщений накопленные части склеиваются и передаются через callback.

    Attributes:
        delay: Задержка в секундах перед срабатыванием callback.
        _parts: Накопленные части сообщения.
        _task: Асинхронная задача таймера.
        _lock: Блокировка для защиты от 경쟁 условий.
        callback: Функция обратного вызова, вызываемая после склейки.
    """

    @log_calls
    def __init__(self, delay: float = 1.5) -> None:
        """Инициализирует буфер дебаунса.

        Args:
            delay: Задержка в секундах перед обработкой накопленного текста.
        """
        self.delay = delay
        self._parts: list[str] = []
        self._task: Optional[asyncio.Task[None]] = None
        self._lock = asyncio.Lock()
        self.callback: Optional[Callable[[str], None]] = None

    @log_calls
    async def add(self, text: str) -> None:
        """Добавляет часть текста в буфер и сбрасывает таймер дебаунса.

        Args:
            text: Часть текста для добавления в буфер.
        """
        async with self._lock:
            self._parts.append(text)
            if self._task is not None:
                self._task.cancel()
            self._task = asyncio.create_task(self._flush_after_delay())

    @log_calls
    async def _flush_after_delay(self) -> None:
        """Ожидает задержку и передаёт склеенный текст в callback."""
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            return
        async with self._lock:
            combined = "\n".join(self._parts)
            self._parts = []
            self._task = None
        if self.callback is not None and combined.strip():
            await self.callback(combined)

    @log_calls
    async def flush(self) -> str:
        """Принудительно сбрасывает буфер, отменяя таймер.

        Returns:
            Склеенный текст из накопленных частей.
        """
        async with self._lock:
            if self._task is not None:
                self._task.cancel()
            combined = "\n".join(self._parts)
            self._parts = []
            self._task = None
        return combined


@log_calls
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Извлекает текст из PDF-файла.

    Args:
        file_bytes: Байты PDF-файла.

    Returns:
        Извлечённый текст всех страниц, объединённый через перенос строки.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    parts: list[str] = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts)


@log_calls
def extract_text_from_docx(file_bytes: bytes) -> str:
    """Извлекает текст из DOCX-файла, включая содержимое таблиц.

    Args:
        file_bytes: Байты DOCX-файла.

    Returns:
        Извлечённый текст абзацев и таблиц, объединённый через перенос строки.
    """
    doc = Document(io.BytesIO(file_bytes))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text:
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text for cell in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts)


@log_calls
def extract_text_from_txt(file_bytes: bytes) -> str:
    """Декодирует байты текстового файла в строку UTF-8.

    Args:
        file_bytes: Байты текстового файла.

    Returns:
        Декодированная строка (с заменой некорректных символов).
    """
    return file_bytes.decode("utf-8", errors="replace")


@log_calls
def encode_base64(file_bytes: bytes) -> str:
    """Кодирует байты в строку Base64.

    Args:
        file_bytes: Исходные байты для кодирования.

    Returns:
        Base64-представление байтов в виде строки UTF-8.
    """
    return base64.b64encode(file_bytes).decode("utf-8")
