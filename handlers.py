import logging
from typing import Optional

from aiogram import Router, F, Bot
from aiogram.types import Message, FSInputFile
from aiogram.filters import Command
from aiogram.enums import ParseMode

from config import Config
from database import Database
from llm import LLMClient
from utils import (
    DebounceBuffer,
    log_calls,
    split_text_into_chunks,
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_txt,
    encode_base64,
)

logger = logging.getLogger(__name__)

router = Router()

# Глобальные зависимости (устанавливаются из bot.py)
db: Optional[Database] = None
llm: Optional[LLMClient] = None
bot: Optional[Bot] = None

# Дебаунс-буферы по пользователям: user_id -> DebounceBuffer
_debounce_buffers: dict[int, DebounceBuffer] = {}

# Кэш ID бота, чтобы не делать get_me() на каждом сообщении
_bot_id: Optional[int] = None

# Флаг: было ли последнее исходящее сообщение в чате переводом (для корректного реплаи)
_last_was_translation: dict[int, bool] = {}

# Лимит длины извлечённого текста документа перед отправкой в LLM
MAX_DOC_TEXT_CHARS = 24000


@log_calls
def get_debounce_buffer(user_id: int) -> DebounceBuffer:
    """Возвращает буфер дебаунса для пользователя, создавая его при первом обращении.

    Args:
        user_id: ID пользователя Telegram.

    Returns:
        Экземпляр DebounceBuffer для данного пользователя.
    """
    if user_id not in _debounce_buffers:
        _debounce_buffers[user_id] = DebounceBuffer(delay=1.5)
    return _debounce_buffers[user_id]


@log_calls
async def ensure_bot_id() -> int:
    """Возвращает ID бота, кэшируя результат после первого вызова get_me().

    Returns:
        Числовой ID бота в Telegram.
    """
    global _bot_id
    if _bot_id is None:
        assert bot is not None
        me = await bot.get_me()
        _bot_id = me.id
    return _bot_id


# ---------- Проверка доступа ----------

@log_calls
async def is_allowed(user_id: int) -> bool:
    """Проверяет, разрешён ли пользователю использовать бота.

    Бот отвечает только пользователю с ID, совпадающим с ALLOWED_USER_ID.

    Args:
        user_id: ID пользователя Telegram.

    Returns:
        True, если пользователь разрешён, иначе False.
    """
    allowed = user_id == Config.ALLOWED_USER_ID
    if allowed:
        logger.info("Разрешено обращение от telegram_user_id=%s", user_id)
    else:
        logger.warning(
            "Отклонено обращение от telegram_user_id=%s (ALLOWED_USER_ID=%s)",
            user_id,
            Config.ALLOWED_USER_ID,
        )
    return allowed


@log_calls
async def send_access_denied(message: Message) -> None:
    """Отправляет пользователю сообщение о запрете доступа.

    Args:
        message: Сообщение пользователя, на которое нужно ответить.
    """
    await message.answer("Доступ запрещён")


# ---------- Отправка длинных сообщений ----------

@log_calls
async def send_long_message_to(chat_id: int, text: str) -> None:
    """Отправляет длинный текст, разбивая его на части не более 4096 символов.

    Args:
        chat_id: ID чата для отправки.
        text: Текст для отправки.
    """
    chunks = split_text_into_chunks(text, 4096)
    assert bot is not None
    for chunk in chunks:
        await bot.send_message(chat_id, chunk, parse_mode=ParseMode.MARKDOWN)


# ---------- Команды ----------

@router.message(Command("start", "help"))
@log_calls
async def cmd_start_help(message: Message) -> None:
    """Обрабатывает команды /start и /help: выводит справку по боту.

    Args:
        message: Сообщение с командой.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    text = (
        "🤖 *Личный ассистент, переводчик и помощник ДМа*\n\n"
        "Команды:\n"
        "/rules — показать правила поведения\n"
        "/del_rule <id> — удалить правило по ID\n"
        "/glossary — показать словарь терминов\n"
        "/del_term <слово> — удалить термин из словаря\n"
        "/notes [запрос или категория] — найти заметки\n"
        "/del_note <id> — удалить заметку по ID\n"
        "/clear — очистить историю диалога\n"
        "/backup — сделать резервную копию базы данных\n\n"
        "Также ты можешь:\n"
        "• Присылать текст для перевода или запросы ассистенту\n"
        "• Отправлять голосовые и аудио (только для ассистента/заметок)\n"
        "• Присылать фото (анализ через VISION_MODEL)\n"
        "• Присылать документы .txt, .pdf, .docx (извлечение текста)"
    )
    await message.answer(text, parse_mode=ParseMode.MARKDOWN)


@router.message(Command("rules"))
@log_calls
async def cmd_rules(message: Message) -> None:
    """Показывает все правила поведения из таблицы rules.

    Args:
        message: Сообщение с командой /rules.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    rules = await db.get_rules()
    if not rules:
        await message.answer("Правил пока нет.")
        return
    text = "📜 *Правила поведения:*\n\n" + "\n".join(f"{r['id']}. {r['rule_text']}" for r in rules)
    await send_long_message_to(message.chat.id, text)


@router.message(Command("del_rule"))
@log_calls
async def cmd_del_rule(message: Message) -> None:
    """Удаляет правило поведения по указанному ID.

    Args:
        message: Сообщение с командой /del_rule <id>.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    args = message.text.split(maxsplit=1)
    if len(args) < 2 or not args[1].isdigit():
        await message.answer("Использование: /del_rule <id>")
        return
    rule_id = int(args[1])
    ok = await db.delete_rule(rule_id)
    if ok:
        await message.answer(f"Правило #{rule_id} удалено.")
    else:
        await message.answer(f"Правило #{rule_id} не найдено.")


@router.message(Command("glossary"))
@log_calls
async def cmd_glossary(message: Message) -> None:
    """Показывает все термины из словаря перевода (таблица glossary).

    Args:
        message: Сообщение с командой /glossary.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    terms = await db.get_glossary()
    if not terms:
        await message.answer("Словарь терминов пуст.")
        return
    text = "📖 *Словарь терминов:*\n\n" + "\n".join(f"{g['term']}: {g['translation']}" for g in terms)
    await send_long_message_to(message.chat.id, text)


@router.message(Command("del_term"))
@log_calls
async def cmd_del_term(message: Message) -> None:
    """Удаляет термин из словаря перевода.

    Args:
        message: Сообщение с командой /del_term <слово>.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    args = message.text.split(maxsplit=1)
    if len(args) < 2:
        await message.answer("Использование: /del_term <слово>")
        return
    term = args[1].strip()
    ok = await db.delete_glossary_term(term)
    if ok:
        await message.answer(f"Термин «{term}» удалён из словаря.")
    else:
        await message.answer(f"Термин «{term}» не найден.")


@router.message(Command("notes"))
@log_calls
async def cmd_notes(message: Message) -> None:
    """Ищет и показывает заметки из таблицы notes по запросу или категории.

    Если запрос совпадает с известной категорией, выводит все заметки этой категории.
    Если запрос пустой и категория не указана, показывает все заметки.

    Args:
        message: Сообщение с командой /notes [запрос или категория].
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    args = message.text.split(maxsplit=1)
    query = args[1].strip() if len(args) > 1 else ""
    category = None

    known_categories = {"D&D", "Быт", "Работа/Код", "Идеи", "Покупки", "Личное", "Прочее"}
    if query and query in known_categories:
        category = query
        query = ""

    if not query and not category:
        notes = await db.get_all_notes()
    else:
        notes = await db.search_notes(query, category)

    if not notes:
        await message.answer("Заметки не найдены.")
        return

    text = "📝 *Заметки:*\n\n"
    for n in notes[:20]:
        text += f"#{n['id']} [{n['category']}] {n['title']}\n{n['content'][:200]}\n\n"
    await send_long_message_to(message.chat.id, text)


@router.message(Command("del_note"))
@log_calls
async def cmd_del_note(message: Message) -> None:
    """Удаляет заметку по указанному ID.

    Args:
        message: Сообщение с командой /del_note <id>.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    args = message.text.split(maxsplit=1)
    if len(args) < 2 or not args[1].isdigit():
        await message.answer("Использование: /del_note <id>")
        return
    note_id = int(args[1])
    ok = await db.delete_note(note_id)
    if ok:
        await message.answer(f"Заметка #{note_id} удалена.")
    else:
        await message.answer(f"Заметка #{note_id} не найдена.")


@router.message(Command("clear"))
@log_calls
async def cmd_clear(message: Message) -> None:
    """Очищает историю диалога (таблица chat_history).

    Args:
        message: Сообщение с командой /clear.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert db is not None
    count = await db.clear_chat_history()
    await message.answer(f"История диалога очищена (удалено записей: {count}).")


@router.message(Command("backup"))
@log_calls
async def cmd_backup(message: Message) -> None:
    """Отправляет пользователю файл базы данных assistant.db (только для ALLOWED_USER_ID).

    Args:
        message: Сообщение с командой /backup.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return
    assert bot is not None
    assert db is not None
    try:
        file = FSInputFile(db.db_path, filename="assistant.db")
        await bot.send_document(
            chat_id=message.chat.id,
            document=file,
            caption="💾 Резервная копия базы данных (assistant.db)",
        )
    except Exception as exc:
        logger.exception("Ошибка при отправке резервной копии")
        await message.answer(f"Ошибка при отправке резервной копии: {exc}")


# ---------- Определение режима перевода ----------

TRIGGER_WORDS = ("переведи", "перевод", "translate", "translation", "перевесть")


@log_calls
def is_translation_request(text: str) -> bool:
    """Определяет, является ли текст запросом на перевод.

    Проверяет, начинается ли текст с одного из триггерных слов.

    Args:
        text: Текст сообщения пользователя.

    Returns:
        True, если текст начинается с триггера перевода, иначе False.
    """
    lowered = text.strip().lower()
    for word in TRIGGER_WORDS:
        if lowered.startswith(word):
            return True
    return False


@log_calls
def strip_trigger(text: str) -> str:
    """Удаляет триггерное слово перевода из начала текста.

    Args:
        text: Исходный текст.

    Returns:
        Текст без триггерного слова в начале, или исходный текст, если триггер не найден.
    """
    cleaned = text
    for word in TRIGGER_WORDS:
        if cleaned.lower().startswith(word):
            cleaned = cleaned[len(word):].strip()
            break
    return cleaned or text


# ---------- Обработка текстового сообщения ----------

@log_calls
async def process_text_message(
    text: str,
    user_id: int,
    chat_id: int,
    reply_to_translation: bool = False,
) -> None:
    """Обрабатывает входящее текстовое сообщение пользователя.

    Определяет режим работы (перевод, правка перевода, запрос ассистенту)
    и вызывает соответствующий метод LLMClient.

    Args:
        text: Текст сообщения.
        user_id: ID пользователя.
        chat_id: ID чата.
        reply_to_translation: Является ли сообщение правкой к предыдущему переводу.
    """
    assert llm is not None
    assert bot is not None

    if reply_to_translation:
        prompt = (
            "Пользователь исправляет предыдущий перевод. Примени правку, "
            "сохрани исправленные термины через save_glossary_term, если это термины, "
            "и следуй правилам из таблицы rules. Верни исправленный перевод без вступлений.\n\n"
            f"Исправление пользователя: {text}"
        )
        result = await llm.chat_completion(prompt, use_tools=True, save_to_history=False)
        await send_long_message_to(chat_id, result)
        _last_was_translation[chat_id] = False
        return

    if is_translation_request(text):
        cleaned = strip_trigger(text)
        result = await llm.translate_text(cleaned)
        await send_long_message_to(chat_id, result)
        _last_was_translation[chat_id] = True
        return

    result = await llm.chat_completion(text, use_tools=True, save_to_history=True)
    await send_long_message_to(chat_id, result)
    _last_was_translation[chat_id] = False


@router.message(F.text & ~F.command)
@log_calls
async def handle_text(message: Message) -> None:
    """Обрабатывает входящие текстовые сообщения (не команды).

    В режиме вебхука (Config.WEBHOOK_URL задан) текст обрабатывается сразу,
    без дебаунс-буфера: в WSGI-окружении PythonAnywhere цикл событий завершается
    сразу после обработки вебхука, и фоновая задача не успевает сработать.
    В режиме polling сообщения склеиваются дебаунс-буфером.

    Args:
        message: Входящее текстовое сообщение.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return

    user_id = message.from_user.id
    chat_id = message.chat.id
    text = message.text or ""

    # Определяем, является ли ответом на перевод бота
    reply_to_translation = False
    if message.reply_to_message and message.reply_to_message.from_user:
        if message.reply_to_message.from_user.id == await ensure_bot_id():
            reply_to_translation = _last_was_translation.get(chat_id, False)

    if Config.WEBHOOK_URL:
        await process_text_message(text, user_id, chat_id, reply_to_translation)
        return

    buffer = get_debounce_buffer(user_id)
    buffer.callback = lambda combined, uid=user_id, cid=chat_id, rtt=reply_to_translation: \
        process_text_message(combined, uid, cid, rtt)
    await buffer.add(text)


@router.message(F.voice | F.audio)
@log_calls
async def handle_voice_audio(message: Message) -> None:
    """Обрабатывает голосовые сообщения и аудиофайлы.

    Скачивает аудио, расшифровывает через Groq Whisper и передаёт текст
    в обработчик ассистента (не для перевода).

    Args:
        message: Сообщение с голосовым сообщением или аудиофайлом.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return

    user_id = message.from_user.id
    chat_id = message.chat.id
    assert bot is not None
    assert llm is not None

    if message.voice:
        file_id = message.voice.file_id
        filename = "voice.ogg"
    else:
        file_id = message.audio.file_id
        filename = message.audio.file_name or "audio.mp3"

    file_info = await bot.get_file(file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    if file_bytes is None:
        await message.answer("Не удалось скачать аудио.")
        return
    audio_bytes = file_bytes.read()

    try:
        text = await llm.transcribe_audio(audio_bytes, filename)
    except Exception as exc:
        logger.exception("Ошибка расшифровки аудио")
        await message.answer(f"Ошибка расшифровки аудио: {exc}")
        return

    if not text.strip():
        await message.answer("Не удалось распознать речь в аудио.")
        return

    await message.answer(f"🎙️ Распознано: {text}")
    await process_text_message(text, user_id, chat_id, reply_to_translation=False)


@router.message(F.document)
@log_calls
async def handle_document(message: Message) -> None:
    """Обрабатывает документы .txt, .pdf, .docx.

    Извлекает текст из документа и отправляет его вместе с подписью
    в основной обработчик ассистента.

    Args:
        message: Сообщение с документом.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return

    user_id = message.from_user.id
    chat_id = message.chat.id
    assert bot is not None
    assert llm is not None

    doc = message.document
    file_name = doc.file_name or "file"
    file_info = await bot.get_file(doc.file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    if file_bytes is None:
        await message.answer("Не удалось скачать документ.")
        return
    data = file_bytes.read()

    ext = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
    caption = message.caption or ""

    try:
        if ext == "txt":
            extracted = extract_text_from_txt(data)
        elif ext == "pdf":
            extracted = extract_text_from_pdf(data)
        elif ext == "docx":
            extracted = extract_text_from_docx(data)
        else:
            await message.answer(f"Неподдерживаемый формат документа: {ext}")
            return
    except Exception as exc:
        logger.exception("Ошибка извлечения текста из документа")
        await message.answer(f"Ошибка извлечения текста: {exc}")
        return

    combined = f"{caption}\n\n{extracted}".strip() if caption else extracted
    if len(combined) > MAX_DOC_TEXT_CHARS:
        combined = combined[:MAX_DOC_TEXT_CHARS] + "\n\n[Текст документа обрезан из-за длины.]"
    await process_text_message(combined, user_id, chat_id, reply_to_translation=False)


@router.message(F.photo)
@log_calls
async def handle_photo(message: Message) -> None:
    """Обрабатывает фотографии: анализирует через VISION_MODEL.

    Изображение кодируется в base64 и отправляется вместе с вопросом
    (подписью к фото). В историю чата сохраняется только текст.

    Args:
        message: Сообщение с фотографией.
    """
    if not await is_allowed(message.from_user.id):
        await send_access_denied(message)
        return

    user_id = message.from_user.id
    chat_id = message.chat.id
    assert bot is not None
    assert llm is not None

    photo = message.photo[-1]
    file_info = await bot.get_file(photo.file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    if file_bytes is None:
        await message.answer("Не удалось скачать фото.")
        return
    data = file_bytes.read()

    b64 = encode_base64(data)
    question = message.caption or "Опиши, что изображено на фото."

    try:
        result = await llm.vision_completion(question, b64, image_mime="image/jpeg")
    except Exception as exc:
        logger.exception("Ошибка анализа фото")
        await message.answer(f"Ошибка анализа фото: {exc}")
        return

    await send_long_message_to(chat_id, result)
