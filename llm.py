import base64
import json
import logging
from typing import Optional

import httpx
from openai import AsyncOpenAI

from config import Config
from database import Database
from tools import ToolExecutor
from utils import log_calls, split_text_into_chunks
logger = logging.getLogger(__name__)


@log_calls
def _build_http_client() -> httpx.AsyncClient:
    """Создаёт httpx.AsyncClient с системным прокси, если задан в окружении."""
    proxy_url = Config.get_proxy_url()
    if proxy_url:
        return httpx.AsyncClient(proxy=proxy_url)
    return httpx.AsyncClient()


SYSTEM_PROMPT_BASE = """Ты — личный ассистент, переводчик и помощник ДМа в D&D.

Твои обязанности:
1. Отвечать на вопросы пользователя, помогать с делами и идеями.
2. Переводить письменные тексты точно и естественно, без лишних вступлений.
3. Помогать с D&D-кампанией: правила, персонажи, приключения, итоги сессий.
4. Вести заметки и использовать инструменты для сохранения информации.

Правила поведения и формата ответов (всегда учитывай):
{rules_block}

Словарь терминов для перевода (всегда учитывай):
{glossary_block}

Инструменты:
- save_rule(rule_text) — сохранить правило поведения/формата.
- save_glossary_term(term, translation) — сохранить перевод термина.
- save_note(category, title, content, tags) — сохранить заметку.
- search_notes(query, category=None) — найти заметки.
- delete_note(note_id) — удалить заметку по ID.

Если пользователь просит изменить стиль, род или манеру ответов — используй save_rule.
Если пользователь исправляет перевод или просит закрепить термин — используй save_glossary_term.
Если нужно сохранить факт, идею, итог сессии или бытовую заметку — используй save_note.
Если нужно найти старую заметку — используй search_notes.
Если нужно удалить заметку — используй delete_note.

Отвечай на русском языке, если не указано иное. Будь лаконичным и полезным.
"""


class LLMClient:
    """Клиент для взаимодействия с LLM через OpenAI-совместимый API.

    Поддерживает текстовые запросы с tool calling, перевод текстов,
   vision-анализ изображений и расшифровку аудио через Groq Whisper.

    Attributes:
        db: Объект базы данных для получения правил, глоссария и истории.
        llm: Клиент AsyncOpenAI для OpenRouter (текст, перевод, зрение).
        groq: Клиент AsyncOpenAI для Groq Whisper (расшифровка аудио).
        tool_executor: Исполнитель инструментов модели.
    """

    @log_calls
    def __init__(self, db: Database) -> None:
        """Инициализирует клиент LLM.

        Args:
            db: Экземпляр базы данных для доступа к правилам, глоссарию и истории.
        """
        self.db = db
        http_client = _build_http_client()
        self.llm = AsyncOpenAI(
            api_key=Config.OPENROUTER_API_KEY,
            base_url=Config.OPENROUTER_BASE_URL,
            http_client=http_client,
        )
        self.groq = AsyncOpenAI(
            api_key=Config.GROQ_API_KEY,
            base_url=Config.GROQ_BASE_URL,
            http_client=http_client,
        )
        self.tool_executor = ToolExecutor(db)

    # ---------- системный промпт ----------

    @log_calls
    async def build_system_prompt(self) -> str:
        """Собирает системный промпт с текущими правилами и глоссарием из БД.

        Все активные правила и все термины глоссария всегда подставляются
        в системный промпт при каждом запросе.

        Returns:
            Готовый текст системного промпта.
        """
        rules = await self.db.get_rules()
        glossary = await self.db.get_glossary()

        rules_block = "\n".join(f"- {r['rule_text']}" for r in rules) or "(нет правил)"
        glossary_block = "\n".join(f"- {g['term']}: {g['translation']}" for g in glossary) or "(нет терминов)"

        return SYSTEM_PROMPT_BASE.format(rules_block=rules_block, glossary_block=glossary_block)

    # ---------- OpenAI tools ----------

    @log_calls
    async def get_openai_tools(self) -> list[dict]:
        """Возвращает описание всех доступных инструментов в формате OpenAI function calling.

        Returns:
            Список словарей с описанием функций: save_rule, save_glossary_term,
            save_note, search_notes, delete_note.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": "save_rule",
                    "description": "Сохранить новое правило поведения или формата ответов бота.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "rule_text": {"type": "string", "description": "Текст правила"}
                        },
                        "required": ["rule_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "save_glossary_term",
                    "description": "Сохранить перевод термина в словарь.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "term": {"type": "string", "description": "Термин на исходном языке"},
                            "translation": {"type": "string", "description": "Перевод термина"},
                        },
                        "required": ["term", "translation"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "save_note",
                    "description": "Сохранить заметку (D&D, быт, работа, идеи и т.д.).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string", "description": "Категория заметки"},
                            "title": {"type": "string", "description": "Заголовок"},
                            "content": {"type": "string", "description": "Содержание"},
                            "tags": {"type": "string", "description": "Теги через запятую"},
                        },
                        "required": ["category", "title", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_notes",
                    "description": "Найти заметки по ключевым словам или категории.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Поисковый запрос"},
                            "category": {"type": "string", "description": "Категория (опционально)"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_note",
                    "description": "Удалить заметку по ID.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "note_id": {"type": "integer", "description": "ID заметки"}
                        },
                        "required": ["note_id"],
                    },
                },
            },
        ]

    @log_calls
    async def execute_tool_calls(self, tool_calls: list) -> list[dict]:
        """Выполняет список вызовов инструментов, запрошенных моделью.

        Args:
            tool_calls: Список объектов вызовов инструментов от OpenAI API.

        Returns:
            Список сообщений с ролью "tool" и результатами выполнения.
        """
        results: list[dict] = []
        for call in tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            try:
                result = await self.tool_executor.execute(name, args)
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            except Exception as exc:
                logger.exception("Ошибка выполнения инструмента %s", name)
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps({"error": str(exc)}, ensure_ascii=False),
                    }
                )
        return results

    # ---------- Groq Whisper ----------

    @log_calls
    async def transcribe_audio(self, file_bytes: bytes, filename: str = "audio.ogg") -> str:
        """Расшифровывает аудио в текст с помощью Groq Whisper.

        Args:
            file_bytes: Байты аудиофайла.
            filename: Имя файла (для определения формата).

        Returns:
            Расшифрованный текст на русском языке.
        """
        resp = await self.groq.audio.transcriptions.create(
            file=(filename, file_bytes),
            model="whisper-large-v3-turbo",
            language="ru",
        )
        return resp.text or ""

    # ---------- Основной запрос к LLM ----------

    @log_calls
    async def chat_completion(
        self,
        user_text: str,
        image_base64: Optional[str] = None,
        image_mime: str = "image/jpeg",
        use_tools: bool = True,
        save_to_history: bool = True,
        max_tool_rounds: int = 5,
    ) -> str:
        """Отправляет текстовый запрос к LLM с поддержкой tool calling.

        Составляет системный промпт с правилами и глоссарием, подключает
        историю чата (последние 15 сообщений) и выполняет запрос. Если модель
        вызывает инструменты, выполняет их и продолжает диалог до получения
        финального ответа (максимум max_tool_rounds итераций).

        Args:
            user_text: Текст сообщения пользователя.
            image_base64: Base64-кодировка изображения (опционально, для зрения).
            image_mime: MIME-тип изображения (по умолчанию image/jpeg).
            use_tools: Использовать ли tool calling (по умолчанию True).
            save_to_history: Сохранять ли сообщения в историю чата (по умолчанию True).
            max_tool_rounds: Максимальное количество итераций вызова инструментов (по умолчанию 5).

        Returns:
            Финальный текст ответа модели.
        """
        system_prompt = await self.build_system_prompt()
        history = await self.db.get_chat_history(limit=15)

        messages: list[dict] = [{"role": "system", "content": system_prompt}]

        for entry in history:
            messages.append({"role": entry["role"], "content": entry["content"]})

        user_content: list[dict] = [{"type": "text", "text": user_text}]
        if image_base64:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_mime};base64,{image_base64}"},
                }
            )
        messages.append({"role": "user", "content": user_content})

        kwargs: dict = {
            "model": Config.TEXT_MODEL,
            "messages": messages,
            "temperature": 0.7,
        }
        if use_tools:
            kwargs["tools"] = await self.get_openai_tools()
            kwargs["tool_choice"] = "auto"

        final_text = ""

        for _ in range(max_tool_rounds):
            response = await self.llm.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            if not msg.tool_calls:
                final_text = msg.content or ""
                break

            # Есть вызовы инструментов — выполняем и продолжаем цикл
            messages.append(msg)
            tool_results = await self.execute_tool_calls(msg.tool_calls)
            messages.extend(tool_results)

            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            kwargs["messages"] = messages

        if not final_text:
            # Последний ответ модели (может быть пустым, если закончились итерации)
            response = await self.llm.chat.completions.create(**kwargs)
            final_text = response.choices[0].message.content or ""

        if save_to_history:
            await self.db.add_chat_message("user", user_text)
            await self.db.add_chat_message("assistant", final_text)

        return final_text

    @log_calls
    async def translate_text(self, text: str) -> str:
        """Переводит текст на русский язык без сохранения в историю чата.

        Используется для письменных текстов. Длинные тексты перевода не
        сохраняются в chat_history. Учитывает правила и глоссарий.

        Args:
            text: Текст для перевода.

        Returns:
            Переведённый текст без вступлений.
        """
        system_prompt = await self.build_system_prompt()
        translation_instruction = (
            "\n\nЗадача: переведи следующий текст на русский язык точно и естественно, "
            "учитывая правила и словарь терминов. Без лишних вступлений, только перевод."
        )
        messages = [
            {"role": "system", "content": system_prompt + translation_instruction},
            {"role": "user", "content": text},
        ]
        response = await self.llm.chat.completions.create(
            model=Config.TEXT_MODEL,
            messages=messages,
            temperature=0.3,
        )
        return response.choices[0].message.content or ""

    @log_calls
    async def vision_completion(self, user_text: str, image_base64: str, image_mime: str = "image/jpeg") -> str:
        """Анализирует изображение через VISION_MODEL.

        Отправляет текстовый вопрос и изображение в формате base64.
        В chat_history сохраняется только текстовый вопрос и ответ, без картинки.

        Args:
            user_text: Текстовый вопрос к изображению.
            image_base64: Base64-кодировка изображения.
            image_mime: MIME-тип изображения (по умолчанию image/jpeg).

        Returns:
            Текстовый ответ модели об изображении.
        """
        system_prompt = await self.build_system_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image_mime};base64,{image_base64}"},
                    },
                ],
            },
        ]
        response = await self.llm.chat.completions.create(
            model=Config.VISION_MODEL,
            messages=messages,
            temperature=0.7,
        )
        final_text = response.choices[0].message.content or ""
        await self.db.add_chat_message("user", user_text + " [фото]")
        await self.db.add_chat_message("assistant", final_text)
        return final_text
