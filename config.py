import os
from dotenv import load_dotenv

load_dotenv()

from utils import log_calls


@log_calls
def _get_int_env(name: str, default: int = 0) -> int:
    """Безопасно читает целочисленную переменную окружения.

    Args:
        name: Имя переменной окружения.
        default: Значение по умолчанию, если переменная отсутствует или некорректна.

    Returns:
        Целое значение переменной или default.
    """
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


class Config:
    """Конфигурация бота, загружаемая из переменных окружения (.env)."""

    TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    ALLOWED_USER_ID: int = _get_int_env("ALLOWED_USER_ID", 0)
    TEXT_MODEL: str = os.getenv("TEXT_MODEL", "mistral-large-latest")
    VISION_MODEL: str = os.getenv("VISION_MODEL", "pixtral-large-latest")

    TELEGRAM_API_URL: str = os.getenv("TELEGRAM_API_URL", "https://api.telegram.org")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    GROQ_BASE_URL: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

    DB_PATH: str = os.getenv(
        "DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assistant.db")
    )

    WEBHOOK_URL: str = os.getenv("WEBHOOK_URL", "")

    @staticmethod
    @log_calls
    def get_proxy_url() -> str | None:
        """Возвращает URL системного HTTP/HTTPS-прокси из окружения.

        Приоритет: HTTPS_PROXY, затем HTTP_PROXY. Возвращает None, если не задано.
        """
        return os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or None

    @classmethod
    @log_calls
    def validate(cls) -> list[str]:
        """Проверяет наличие обязательных параметров конфигурации.

        Returns:
            Список строк с описаниями найденных ошибок (пустой, если всё в порядке).
        """
        errors: list[str] = []
        if not cls.TELEGRAM_TOKEN:
            errors.append("TELEGRAM_TOKEN не задан в .env")
        if not cls.OPENROUTER_API_KEY:
            errors.append("OPENROUTER_API_KEY не задан в .env")
        if not cls.GROQ_API_KEY:
            errors.append("GROQ_API_KEY не задан в .env")
        if cls.ALLOWED_USER_ID == 0:
            errors.append("ALLOWED_USER_ID не задан в .env")
        return errors
