from typing import Any

from database import Database
from utils import log_calls


class ToolExecutor:
    """Выполняет вызовы инструментов (функций), которые запрашивает LLM.

    Поддерживает следующие инструменты:
    - save_rule — сохранить правило поведения.
    - save_glossary_term — сохранить термин перевода.
    - save_note — сохранить заметку.
    - search_notes — найти заметки.
    - delete_note — удалить заметку.

    Attributes:
        db: Экземпляр базы данных для выполнения операций.
    """

    @log_calls
    def __init__(self, db: Database) -> None:
        """Инициализирует исполнитель инструментов.

        Args:
            db: Объект базы данных для доступа к таблицам rules, glossary, notes.
        """
        self.db = db

    @log_calls
    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Выполняет инструмент по имени с переданными аргументами.

        Args:
            name: Название инструмента (save_rule, save_glossary_term, save_note, search_notes, delete_note).
            args: Аргументы инструмента в виде словаря.

        Returns:
            Результат выполнения инструмента в виде словаря. При ошибке содержит ключ "error".
        """
        if name == "save_rule":
            rule_text = args.get("rule_text", "")
            if not rule_text:
                return {"error": "rule_text не может быть пустым"}
            rule_id = await self.db.add_rule(rule_text)
            return {"status": "ok", "rule_id": rule_id, "message": "Правило сохранено"}

        if name == "save_glossary_term":
            term = args.get("term", "").strip()
            translation = args.get("translation", "").strip()
            if not term or not translation:
                return {"error": "term и translation не могут быть пустыми"}
            await self.db.add_glossary_term(term, translation)
            return {"status": "ok", "term": term, "translation": translation, "message": "Термин сохранён"}

        if name == "save_note":
            category = args.get("category", "Прочее")
            title = args.get("title", "").strip()
            content = args.get("content", "").strip()
            tags = args.get("tags", "")
            if not title or not content:
                return {"error": "title и content не могут быть пустыми"}
            note_id = await self.db.add_note(category, title, content, tags)
            return {"status": "ok", "note_id": note_id, "message": "Заметка сохранена"}

        if name == "search_notes":
            query = args.get("query", "").strip()
            category = args.get("category")
            if not query:
                return {"error": "query не может быть пустым"}
            results = await self.db.search_notes(query, category)
            return {"status": "ok", "results": results, "count": len(results)}

        if name == "delete_note":
            note_id = args.get("note_id")
            if note_id is None:
                return {"error": "note_id не указан"}
            ok = await self.db.delete_note(int(note_id))
            return {"status": "ok" if ok else "not_found", "deleted": ok}

        return {"error": f"Неизвестный инструмент: {name}"}
