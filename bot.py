import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer

from config import Config
from database import Database
from llm import LLMClient
import handlers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    """Точка входа в приложение: инициализирует и запускает бота.

    Выполняет следующие шаги:
    1. Валидирует конфигурацию из .env.
    2. Инициализирует базу данных и создаёт таблицы.
    3. Создаёт клиент LLM и привязывает зависимости к обработчикам.
    4. Настраивает бота с токеном и режимом разбора Markdown.
    5. Запускает polling через Dispatcher.
    """
    # Валидация конфигурации
    errors = Config.validate()
    if errors:
        for e in errors:
            logger.error(e)
        sys.exit(1)

    # Инициализация базы данных
    db = Database(Config.DB_PATH)
    await db.connect()

    # Инициализация LLM клиента
    llm_client = LLMClient(db)

    # Привязка зависимостей к обработчикам
    handlers.db = db
    handlers.llm = llm_client

    # Инициализация бота
    if Config.TELEGRAM_API_URL:
        session = AiohttpSession(
            api=TelegramAPIServer.from_base(Config.TELEGRAM_API_URL)
        )
        bot = Bot(
            token=Config.TELEGRAM_TOKEN,
            session=session,
            default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
        )
    else:
        bot = Bot(
            token=Config.TELEGRAM_TOKEN,
            default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
        )
    handlers.bot = bot

    dp = Dispatcher()
    dp.include_router(handlers.router)

    logger.info("Бот запускается...")
    try:
        await dp.start_polling(bot)
    finally:
        await db.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
