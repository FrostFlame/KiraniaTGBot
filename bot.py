import asyncio
import logging
import sys

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ParseMode
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

from config import Config
from database import Database
from llm import LLMClient
import handlers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

HEALTH_HOST = "0.0.0.0"
HEALTH_PORT = 7860
WEBHOOK_PATH = "/webhook"


async def health_handler(request: web.Request) -> web.Response:
    """Обработчик healthcheck (GET / -> 200 OK)."""
    return web.Response(text="OK", status=200)


async def start_health_server() -> web.AppRunner:
    """Запускает фоновый HTTP-сервер healthcheck на порту 7860."""
    app = web.Application()
    app.router.add_get("/", health_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, HEALTH_HOST, HEALTH_PORT)
    await site.start()
    logger.info("Healthcheck сервер запущен на %s:%s", HEALTH_HOST, HEALTH_PORT)
    return runner


async def setup() -> tuple[Bot, Dispatcher, Database, LLMClient]:
    """Инициализирует все зависимости: конфиг, БД, LLM, бота и диспетчер."""
    errors = Config.validate()
    if errors:
        for e in errors:
            logger.error(e)
        sys.exit(1)

    db = Database()
    await db.connect()

    llm_client = LLMClient(db)

    handlers.db = db
    handlers.llm = llm_client

    session = AiohttpSession(
        api=TelegramAPIServer.from_base(Config.TELEGRAM_API_URL),
        proxy=Config.get_proxy_url() if Config.TELEGRAM_API_URL == "https://api.telegram.org" else None,
    )
    bot = Bot(
        token=Config.TELEGRAM_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
        session=session,
    )
    handlers.bot = bot

    dp = Dispatcher()
    dp.include_router(handlers.router)

    return bot, dp, db, llm_client


async def create_web_app() -> web.Application:
    """Создаёт aiohttp-приложение с вебхуком по пути /webhook (для WSGI/ASGI)."""
    bot, dp, db, llm_client = await setup()

    app = web.Application()
    app.router.add_get("/", health_handler)

    webhook_requests_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
    )
    webhook_requests_handler.register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    return app


async def run_webhook() -> None:
    """Запускает бота в режиме вебхука (aiohttp-сервер)."""
    bot, dp, db, llm_client = await setup()

    webhook_url = f"{Config.WEBHOOK_URL.rstrip('/')}{WEBHOOK_PATH}"
    await bot.set_webhook(webhook_url)
    logger.info("Вебхук установлен: %s", webhook_url)

    app = web.Application()
    app.router.add_get("/", health_handler)

    webhook_requests_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
    )
    webhook_requests_handler.register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, HEALTH_HOST, HEALTH_PORT)
    await site.start()
    logger.info("Вебхук-сервер запущен на %s:%s", HEALTH_HOST, HEALTH_PORT)

    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
        await db.close()
        await bot.session.close()


async def main() -> None:
    """Точка входа в приложение.

    Если задан WEBHOOK_URL — запускает вебхук-сервер (для PythonAnywhere).
    Иначе — обычный запуск через polling для локальных тестов.
    """
    if Config.WEBHOOK_URL:
        await run_webhook()
        return

    bot, dp, db, llm_client = await setup()

    runner = await start_health_server()

    logger.info("Бот запускается (polling)...")
    try:
        await dp.start_polling(bot)
    finally:
        await runner.cleanup()
        await db.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
