import json
import logging
from datetime import datetime, timezone
from typing import Optional

import asyncpg

from config import Config

logger = logging.getLogger(__name__)


class Database:
    """Асинхронная обёртка над PostgreSQL через asyncpg.

    Управляет пулом соединений к базе данных Neon, создаёт таблицы
    и предоставляет методы для работы с правилами, глоссарием, заметками
    и историей чата.

    Attributes:
        database_url: Строка подключения к PostgreSQL.
        _pool: Внутренний пул соединений asyncpg (создаётся в connect()).
    """

    def __init__(self, database_url: Optional[str] = None) -> None:
        """Инициализирует объект базы данных.

        Args:
            database_url: Строка подключения к PostgreSQL (берётся из Config.DATABASE_URL по умолчанию).
        """
        self.database_url = database_url or Config.DATABASE_URL
        self._pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        """Устанавливает пул соединений с базой данных и инициализирует таблицы."""
        self._pool = await asyncpg.create_pool(self.database_url)
        async with self._pool.acquire() as conn:
            await self._init_tables(conn)

    async def close(self) -> None:
        """Закрывает пул соединений с базой данных, если он открыт."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        """Возвращает активный пул соединений с базой данных.

        Raises:
            RuntimeError: Если connect() не был вызван beforehand.
        """
        if self._pool is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._pool

    async def _init_tables(self, conn: asyncpg.Connection) -> None:
        """Создаёт все таблицы базы данных, если они ещё не существуют.

        Таблицы: rules, glossary, notes, chat_history.
        """
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rules (
                id SERIAL PRIMARY KEY,
                rule_text TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS glossary (
                term TEXT PRIMARY KEY,
                translation TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notes (
                id SERIAL PRIMARY KEY,
                category TEXT,
                tags TEXT,
                title TEXT,
                content TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id SERIAL PRIMARY KEY,
                role TEXT,
                content TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    @staticmethod
    def _row_to_dict(row) -> dict:
        """Преобразует запись asyncpg в словарь, превращая datetime в ISO-строку."""
        data = dict(row)
        for key, value in data.items():
            if isinstance(value, datetime):
                data[key] = value.isoformat()
        return data

    @staticmethod
    def _now() -> datetime:
        """Возвращает текущее UTC-время без временной зоны (для колонок TIMESTAMP)."""
        return datetime.now(timezone.utc).replace(tzinfo=None)

    # ---------- rules ----------

    async def add_rule(self, rule_text: str) -> int:
        """Добавляет новое правило поведения в таблицу rules.

        Args:
            rule_text: Текст правила.

        Returns:
            ID вставленного правила.
        """
        return await self.pool.fetchval(
            "INSERT INTO rules (rule_text, created_at) VALUES ($1, $2) RETURNING id",
            rule_text,
            self._now(),
        )

    async def get_rules(self) -> list[dict]:
        """Возвращает все правила поведения, отсортированные по ID.

        Returns:
            Список словарей с ключами id, rule_text, created_at.
        """
        rows = await self.pool.fetch(
            "SELECT id, rule_text, created_at FROM rules ORDER BY id"
        )
        return [self._row_to_dict(r) for r in rows]

    async def delete_rule(self, rule_id: int) -> bool:
        """Удаляет правило по его ID.

        Args:
            rule_id: ID правила для удаления.

        Returns:
            True, если правило было найдено и удалено, иначе False.
        """
        status = await self.pool.execute("DELETE FROM rules WHERE id = $1", rule_id)
        return status == "DELETE 1"

    # ---------- glossary ----------

    async def add_glossary_term(self, term: str, translation: str) -> None:
        """Добавляет или обновляет термин в глоссарии перевода.

        Если термин с таким именем уже существует, его перевод перезаписывается.

        Args:
            term: Термин на исходном языке (первичный ключ).
            translation: Перевод термина.
        """
        await self.pool.execute(
            """
            INSERT INTO glossary (term, translation) VALUES ($1, $2)
            ON CONFLICT (term) DO UPDATE SET translation = EXCLUDED.translation
            """,
            term,
            translation,
        )

    async def get_glossary(self) -> list[dict]:
        """Возвращает все термины глоссария, отсортированные по термину.

        Returns:
            Список словарей с ключами term, translation.
        """
        rows = await self.pool.fetch(
            "SELECT term, translation FROM glossary ORDER BY term"
        )
        return [self._row_to_dict(r) for r in rows]

    async def delete_glossary_term(self, term: str) -> bool:
        """Удаляет термин из глоссария.

        Args:
            term: Термин для удаления.

        Returns:
            True, если термин был найден и удалён, иначе False.
        """
        status = await self.pool.execute("DELETE FROM glossary WHERE term = $1", term)
        return status == "DELETE 1"

    # ---------- notes ----------

    async def add_note(
        self, category: str, title: str, content: str, tags: str = ""
    ) -> int:
        """Создаёт новую заметку в таблице notes.

        Args:
            category: Категория заметки (D&D, Быт, Работа/Код, Идеи, Покупки, Личное, Прочее).
            title: Заголовок заметки.
            content: Содержание заметки.
            tags: Теги через запятую (опционально).

        Returns:
            ID вставленной заметки.
        """
        return await self.pool.fetchval(
            "INSERT INTO notes (category, tags, title, content, created_at) VALUES ($1, $2, $3, $4, $5) RETURNING id",
            category,
            tags,
            title,
            content,
            self._now(),
        )

    async def search_notes(
        self, query: str, category: Optional[str] = None
    ) -> list[dict]:
        """Ищет заметки по ключевым словам в заголовке, содержании или тегах.

        Поиск регистронезависимый (ILIKE).

        Args:
            query: Поисковый запрос.
            category: Фильтр по категории (опционально).

        Returns:
            Список словарей с данными заметок, отсортированных по дате создания (сначала новые).
        """
        like = f"%{query}%"
        if category:
            rows = await self.pool.fetch(
                """
                SELECT id, category, tags, title, content, created_at
                FROM notes
                WHERE category = $1 AND (title ILIKE $2 OR content ILIKE $2 OR tags ILIKE $2)
                ORDER BY created_at DESC
                """,
                category,
                like,
            )
        else:
            rows = await self.pool.fetch(
                """
                SELECT id, category, tags, title, content, created_at
                FROM notes
                WHERE title ILIKE $1 OR content ILIKE $1 OR tags ILIKE $1
                ORDER BY created_at DESC
                """,
                like,
            )
        return [self._row_to_dict(r) for r in rows]

    async def get_all_notes(self) -> list[dict]:
        """Возвращает все заметки, отсортированные по дате создания (сначала новые).

        Returns:
            Список словарей с данными всех заметок.
        """
        rows = await self.pool.fetch(
            "SELECT id, category, tags, title, content, created_at FROM notes ORDER BY created_at DESC"
        )
        return [self._row_to_dict(r) for r in rows]

    async def delete_note(self, note_id: int) -> bool:
        """Удаляет заметку по её ID.

        Args:
            note_id: ID заметки для удаления.

        Returns:
            True, если заметка была найдена и удалена, иначе False.
        """
        status = await self.pool.execute("DELETE FROM notes WHERE id = $1", note_id)
        return status == "DELETE 1"

    # ---------- chat_history ----------

    async def add_chat_message(self, role: str, content: str) -> None:
        """Добавляет сообщение в историю чата и обрезает историю до последних 15 записей.

        Args:
            role: Роль автора сообщения ("user" или "assistant").
            content: Текст сообщения.
        """
        await self.pool.execute(
            "INSERT INTO chat_history (role, content, created_at) VALUES ($1, $2, $3)",
            role,
            content,
            self._now(),
        )
        await self._trim_history()

    async def get_chat_history(self, limit: int = 15) -> list[dict]:
        """Возвращает последние сообщения из истории чата в хронологическом порядке.

        Args:
            limit: Максимальное количество сообщений для возврата (по умолчанию 15).

        Returns:
            Список словарей с ключами id, role, content, created_at.
        """
        rows = await self.pool.fetch(
            "SELECT id, role, content, created_at FROM chat_history ORDER BY id DESC LIMIT $1",
            limit,
        )
        # Возвращаем в хронологическом порядке (старые сначала)
        return [self._row_to_dict(r) for r in reversed(rows)]

    async def clear_chat_history(self) -> int:
        """Полностью очищает историю чата.

        Returns:
            Количество удалённых записей.
        """
        status = await self.pool.execute("DELETE FROM chat_history")
        return int(status.split()[-1])

    async def _trim_history(self, keep: int = 15) -> None:
        """Удаляет старые записи из истории чата, оставляя только последние keep сообщений.

        Args:
            keep: Количество последних записей, которые необходимо оставить.
        """
        await self.pool.execute(
            """
            DELETE FROM chat_history
            WHERE id NOT IN (
                SELECT id FROM chat_history ORDER BY id DESC LIMIT $1
            )
            """,
            keep,
        )

    # ---------- backup ----------

    async def export_backup(self) -> str:
        """Выгружает таблицы rules, glossary и notes в JSON-строку.

        Returns:
            JSON-строку с данными таблиц rules, glossary, notes.
        """
        rules = await self.get_rules()
        glossary = await self.get_glossary()
        notes = await self.get_all_notes()
        data = {
            "rules": rules,
            "glossary": glossary,
            "notes": notes,
        }
        return json.dumps(data, ensure_ascii=False, indent=2)
