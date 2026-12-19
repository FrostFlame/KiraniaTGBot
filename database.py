import aiosqlite
from datetime import datetime, timezone
from typing import Optional

from config import Config


class Database:
    """Асинхронная обёртка над SQLite через aiosqlite.

    Управляет подключением к базе данных assistant.db, создаёт таблицы
    и предоставляет методы для работы с правилами, глоссарием, заметками
    и историей чата.

    Attributes:
        db_path: Путь к файлу базы данных.
        _conn: Внутреннее соединение aiosqlite (создаётся в connect()).
    """

    def __init__(self, db_path: str = Config.DB_PATH) -> None:
        """Инициализирует объект базы данных.

        Args:
            db_path: Путь к файлу SQLite базы данных.
        """
        self.db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def connect(self) -> None:
        """Устанавливает соединение с базой данных и инициализирует таблицы.

        Включает режим WAL для лучшей производительности при параллельном доступе.
        """
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self.conn.execute("PRAGMA journal_mode=WAL")
        await self.conn.execute("PRAGMA synchronous=NORMAL")
        await self._init_tables()

    async def close(self) -> None:
        """Закрывает соединение с базой данных, если оно открыто."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        """Возвращает активное соединение с базой данных.

        Raises:
            RuntimeError: Если connect() не был вызван beforehand.
        """
        if self._conn is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._conn

    async def _init_tables(self) -> None:
        """Создаёт все таблицы базы данных, если они ещё не существуют.

        Таблицы: rules, glossary, notes, chat_history.
        """
        await self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS glossary (
                term TEXT PRIMARY KEY,
                translation TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                tags TEXT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        await self.conn.commit()

    # ---------- rules ----------

    async def add_rule(self, rule_text: str) -> int:
        """Добавляет новое правило поведения в таблицу rules.

        Args:
            rule_text: Текст правила.

        Returns:
            ID вставленного правила.
        """
        cur = await self.conn.execute(
            "INSERT INTO rules (rule_text, created_at) VALUES (?, ?)",
            (rule_text, datetime.now(timezone.utc).isoformat()),
        )
        await self.conn.commit()
        return cur.lastrowid

    async def get_rules(self) -> list[dict]:
        """Возвращает все правила поведения, отсортированные по ID.

        Returns:
            Список словарей с ключами id, rule_text, created_at.
        """
        cur = await self.conn.execute(
            "SELECT id, rule_text, created_at FROM rules ORDER BY id"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def delete_rule(self, rule_id: int) -> bool:
        """Удаляет правило по его ID.

        Args:
            rule_id: ID правила для удаления.

        Returns:
            True, если правило было найдено и удалено, иначе False.
        """
        cur = await self.conn.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ---------- glossary ----------

    async def add_glossary_term(self, term: str, translation: str) -> None:
        """Добавляет или обновляет термин в глоссарии перевода.

        Если термин с таким именем уже существует, его перевод перезаписывается.

        Args:
            term: Термин на исходном языке (первичный ключ).
            translation: Перевод термина.
        """
        await self.conn.execute(
            "INSERT OR REPLACE INTO glossary (term, translation) VALUES (?, ?)",
            (term, translation),
        )
        await self.conn.commit()

    async def get_glossary(self) -> list[dict]:
        """Возвращает все термины глоссария, отсортированные по термину.

        Returns:
            Список словарей с ключами term, translation.
        """
        cur = await self.conn.execute(
            "SELECT term, translation FROM glossary ORDER BY term"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def delete_glossary_term(self, term: str) -> bool:
        """Удаляет термин из глоссария.

        Args:
            term: Термин для удаления.

        Returns:
            True, если термин был найден и удалён, иначе False.
        """
        cur = await self.conn.execute("DELETE FROM glossary WHERE term = ?", (term,))
        await self.conn.commit()
        return cur.rowcount > 0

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
        cur = await self.conn.execute(
            "INSERT INTO notes (category, tags, title, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (category, tags, title, content, datetime.now(timezone.utc).isoformat()),
        )
        await self.conn.commit()
        return cur.lastrowid

    async def search_notes(
        self, query: str, category: Optional[str] = None
    ) -> list[dict]:
        """Ищет заметки по ключевым словам в заголовке, содержании или тегах.

        Args:
            query: Поисковый запрос.
            category: Фильтр по категории (опционально).

        Returns:
            Список словарей с данными заметок, отсортированных по дате создания (сначала новые).
        """
        like = f"%{query}%"
        if category:
            cur = await self.conn.execute(
                """
                SELECT id, category, tags, title, content, created_at
                FROM notes
                WHERE category = ? AND (title LIKE ? OR content LIKE ? OR tags LIKE ?)
                ORDER BY created_at DESC
                """,
                (category, like, like, like),
            )
        else:
            cur = await self.conn.execute(
                """
                SELECT id, category, tags, title, content, created_at
                FROM notes
                WHERE title LIKE ? OR content LIKE ? OR tags LIKE ?
                ORDER BY created_at DESC
                """,
                (like, like, like),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_all_notes(self) -> list[dict]:
        """Возвращает все заметки, отсортированные по дате создания (сначала новые).

        Returns:
            Список словарей с данными всех заметок.
        """
        cur = await self.conn.execute(
            "SELECT id, category, tags, title, content, created_at FROM notes ORDER BY created_at DESC"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def delete_note(self, note_id: int) -> bool:
        """Удаляет заметку по её ID.

        Args:
            note_id: ID заметки для удаления.

        Returns:
            True, если заметка была найдена и удалена, иначе False.
        """
        cur = await self.conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ---------- chat_history ----------

    async def add_chat_message(self, role: str, content: str) -> None:
        """Добавляет сообщение в историю чата и обрезает историю до последних 15 записей.

        Args:
            role: Роль автора сообщения ("user" или "assistant").
            content: Текст сообщения.
        """
        await self.conn.execute(
            "INSERT INTO chat_history (role, content, created_at) VALUES (?, ?, ?)",
            (role, content, datetime.now(timezone.utc).isoformat()),
        )
        await self.conn.commit()
        await self._trim_history()

    async def get_chat_history(self, limit: int = 15) -> list[dict]:
        """Возвращает последние сообщения из истории чата в хронологическом порядке.

        Args:
            limit: Максимальное количество сообщений для возврата (по умолчанию 15).

        Returns:
            Список словарей с ключами id, role, content, created_at.
        """
        cur = await self.conn.execute(
            "SELECT id, role, content, created_at FROM chat_history ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = await cur.fetchall()
        # Возвращаем в хронологическом порядке (старые сначала)
        return [dict(r) for r in reversed(rows)]

    async def clear_chat_history(self) -> int:
        """Полностью очищает историю чата.

        Returns:
            Количество удалённых записей.
        """
        cur = await self.conn.execute("DELETE FROM chat_history")
        await self.conn.commit()
        return cur.rowcount

    async def _trim_history(self, keep: int = 15) -> None:
        """Удаляет старые записи из истории чата, оставляя только последние keep сообщений.

        Args:
            keep: Количество последних записей, которые необходимо оставить.
        """
        await self.conn.execute(
            """
            DELETE FROM chat_history
            WHERE id NOT IN (
                SELECT id FROM chat_history ORDER BY id DESC LIMIT ?
            )
            """,
            (keep,),
        )
        await self.conn.commit()
