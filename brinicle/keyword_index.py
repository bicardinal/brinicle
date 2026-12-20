"""Search by words: which passages hold the words of a query, best first.

The index knows words, ids and groups, and nothing about languages. Whoever
fills it decides what counts as the same word, by giving it text in which the
same word is always written the same way, and queries treated alike.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

_VERSION = 1
_FILENAME = "keywords.sqlite3"
_MIN_SQLITE = (3, 43, 0)  # the first that can delete without the original text
_BUSY_TIMEOUT_MS = 5_000
_CACHE_KIB = 8 * 1024
_SQL_PARAMETER_CHUNK_SIZE = 500

# BM25 as SQLite computes it, so that scores of both kinds mean the same.
_K1, _B = 1.2, 0.75
_MIN_IDF = 1e-6

_DEFAULT_RESCORE = 0.10
# On 790,000 passages a tenth without a ceiling took longer than ranking by
# every word at once, and beyond 300 the first results hardly changed.
_RESCORE_FLOOR, _RESCORE_CEILING = 100, 300
_SMALL = 20_000  # passages few enough to rank by every word at once
_COUNTED_FROM = 0.01  # the share of passages above which a word's count is kept
_RECOUNT_GROWTH = 1.25

# Marks that Python does not count as part of a word, though Indic and other
# scripts spell words with them.
_MARKS = "".join(
    chr(c)
    for span in (range(0x300, 0x2000), range(0x20D0, 0x2100), range(0x3099, 0x309B), range(0xA600, 0xAC00))
    for c in span
    if unicodedata.category(chr(c)).startswith("M")
)
_WORD = re.compile(rf"\w[\w{_MARKS}]*")

TextOf = Callable[[list[str]], Sequence["str | None"]]


def split_words(text: str) -> list[str]:
    """The words of ``text`` as the index sees them, in order."""
    return _WORD.findall(text.lower())


class KeywordIndex:
    """Passages by the words they hold, ranked with BM25.

    Every passage has an id and belongs to a group, such as the document it
    comes from: a search can be kept to some groups, and a group is deleted
    as one. The text itself is not kept. One process may write while others
    read; every write is complete or did not happen.
    """

    def __init__(self) -> None:
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._path: Path | None = None

    def init(self, path: str | Path) -> "KeywordIndex":
        """Open the index in the directory ``path``, creating it if needed."""
        if self._connection is not None:
            raise RuntimeError("Keyword index is already initialized")
        if sqlite3.sqlite_version_info < _MIN_SQLITE:
            raise RuntimeError(
                f"KeywordIndex needs SQLite {'.'.join(map(str, _MIN_SQLITE))} or later; "
                f"this Python has {sqlite3.sqlite_version}"
            )
        self._path = Path(path).expanduser().absolute()
        self._path.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self._path / _FILENAME,
            timeout=_BUSY_TIMEOUT_MS / 1_000,
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute(f"PRAGMA cache_size = -{_CACHE_KIB}")
            self._create(connection)
        except BaseException:
            connection.close()
            raise
        self._connection = connection
        return self

    @staticmethod
    def _create(connection: sqlite3.Connection) -> None:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version == _VERSION:
            return
        if version != 0:
            raise RuntimeError(f"Unsupported keyword index version: {version}")
        connection.execute("BEGIN IMMEDIATE")
        try:
            # Another process may have created it while this one waited.
            if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                # What is stored is already split: words between spaces.
                connection.execute(
                    "CREATE VIRTUAL TABLE words USING fts5(text, content='', contentless_delete=1, "
                    "tokenize=\"unicode61 remove_diacritics 0 categories 'L* M* N* P* S* Co'\")"
                )
                connection.execute("CREATE VIRTUAL TABLE counts USING fts5vocab(words, row)")
                connection.execute("CREATE TABLE passages (number INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE)")
                # The passages of one group added together are numbered in a row.
                connection.execute(
                    "CREATE TABLE groups (name TEXT NOT NULL, first INTEGER NOT NULL, last INTEGER NOT NULL, "
                    "n_words INTEGER NOT NULL)"
                )
                connection.execute("CREATE INDEX groups_by_name ON groups (name)")
                connection.execute("CREATE TABLE common (word TEXT PRIMARY KEY NOT NULL, n INTEGER NOT NULL) WITHOUT ROWID")
                connection.execute(
                    "CREATE TABLE state (next_number INTEGER NOT NULL, counted_at INTEGER NOT NULL)"
                )
                connection.execute("INSERT INTO state VALUES (1, 0)")
                connection.execute(f"PRAGMA user_version = {_VERSION}")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise

    # --- writing --------------------------------------------------------------

    def add(self, ids: Sequence[str], texts: Sequence[str], *, group: str) -> None:
        """Add passages to ``group``. An id that is already in the index is
        an error, and then none of them is added."""
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        if not ids:
            return
        rows, n_words = [], 0
        for text in texts:
            words = split_words(text)
            n_words += len(words)
            rows.append(" ".join(words))
        with self._writing() as db:
            first = db.execute("SELECT next_number FROM state").fetchone()[0]
            last = first + len(rows) - 1
            try:
                db.executemany("INSERT INTO passages VALUES (?, ?)", zip(range(first, last + 1), ids))
            except sqlite3.IntegrityError:
                raise ValueError("an id is already in the index, or is given twice") from None
            db.executemany("INSERT INTO words (rowid, text) VALUES (?, ?)", zip(range(first, last + 1), rows))
            db.execute("INSERT INTO groups VALUES (?, ?, ?, ?)", (group, first, last, n_words))
            db.execute("UPDATE state SET next_number = ?", (last + 1,))
            n, _ = self._size(db)
            if n > _SMALL and n > _RECOUNT_GROWTH * db.execute("SELECT counted_at FROM state").fetchone()[0]:
                self._recount(db)

    def delete(self, group: str) -> int:
        """Delete a group and return how many passages it had."""
        with self._writing() as db:
            spans = db.execute("SELECT first, last FROM groups WHERE name = ?", (group,)).fetchall()
            for span in spans:
                db.execute("DELETE FROM words WHERE rowid BETWEEN ? AND ?", span)
                db.execute("DELETE FROM passages WHERE number BETWEEN ? AND ?", span)
            db.execute("DELETE FROM groups WHERE name = ?", (group,))
        return sum(last - first + 1 for first, last in spans)

    def optimize(self) -> None:
        """Merge what many writes left in parts, after a bulk load. Never
        needed for a correct result."""
        with self._writing() as db:
            db.execute("INSERT INTO words (words) VALUES ('optimize')")
            self._recount(db)
        with self._lock:
            self._open().execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @staticmethod
    def _size(db: sqlite3.Connection) -> tuple[int, int]:
        """How many passages and words there are."""
        return db.execute(
            "SELECT COALESCE(SUM(last - first + 1), 0), COALESCE(SUM(n_words), 0) FROM groups"
        ).fetchone()

    def _recount(self, db: sqlite3.Connection) -> None:
        """Keep how many passages hold each common word: counting them takes
        SQLite as long as searching for them."""
        n, _ = self._size(db)
        db.execute("DELETE FROM common")
        db.execute("INSERT INTO common SELECT term, doc FROM counts WHERE doc > ?", (n * _COUNTED_FROM,))
        db.execute("UPDATE state SET counted_at = ?", (n,))

    # --- searching ------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        groups: Sequence[str] | None = None,
        text_of: TextOf | None = None,
        rescore: int | float | None = None,
        common: float = 0.05,
    ) -> list[tuple[str, float]]:
        """The ``k`` best passages that hold any word of ``query``, as (id,
        score), best first; a higher score is better. ``groups`` keeps the
        search to those groups.

        Words that a share of more than ``common`` of all passages hold say
        little and cost most of the time. When more than 20,000 passages are
        searched, they do not choose passages, as long as the other words find
        enough. They still count in the order: the best passages the other
        words found are scored again by every word of the query. That needs
        their text, as it was added, which ``text_of`` returns for a list of
        ids, with None for one it does not have; without it there is no second
        scoring.

        ``rescore`` is how many are scored again: a whole number is that many,
        a fraction is that share of the passages found. By default it is a
        tenth of them, but at least 100 and at most 300; a value given here has
        no such bounds. 0 turns it off."""
        if k <= 0:
            return []
        _check_rescore(rescore)
        words = list(dict.fromkeys(split_words(query)))
        with self._lock:
            db = self._open()
            # One transaction, so that another process's write cannot fall
            # between two of these reads.
            db.execute("BEGIN")
            try:
                n, n_words = self._size(db)
                spans = None if groups is None else self._spans(db, groups)
                if not words or not n or spans == []:
                    return []
                searched = n if spans is None else sum(last - first + 1 for first, last in spans)
                if searched <= _SMALL:
                    choosing, found = words, 0
                else:
                    counts = self._counts(db, words)
                    words = [w for w in words if counts[w]]
                    choosing, found = _choosing(words, counts, n, searched / n, common, k)
                if not choosing:
                    return []
                again = 0
                if text_of is not None and len(choosing) < len(words):
                    again = _how_many(rescore, found, k)
                hits = self._match(db, choosing, spans, max(k, again))
            finally:
                db.execute("COMMIT")
        if not again:
            return [(id_, -rank) for id_, rank in hits[:k]]
        ids = [id_ for id_, _ in hits]
        scored = _score(ids[:again], text_of, words, counts, n, n_words / n)
        return scored[:k]

    @staticmethod
    def _spans(db: sqlite3.Connection, groups: Sequence[str]) -> list[tuple[int, int]]:
        if isinstance(groups, str):
            raise TypeError("groups must be a list of group names")
        spans = []
        for name in dict.fromkeys(groups):
            spans += db.execute("SELECT first, last FROM groups WHERE name = ?", (name,)).fetchall()
        return sorted(spans)

    @staticmethod
    def _counts(db: sqlite3.Connection, words: list[str]) -> dict[str, int]:
        """How many passages hold each word: kept for a common one, which may
        be a little out of date, and counted for the others."""
        out = {}
        for word in words:
            row = db.execute("SELECT n FROM common WHERE word = ?", (word,)).fetchone()
            row = row or db.execute("SELECT doc FROM counts WHERE term = ?", (word,)).fetchone()
            out[word] = row[0] if row else 0
        return out

    @staticmethod
    def _match(
        db: sqlite3.Connection, words: list[str], spans: list[tuple[int, int]] | None, limit: int
    ) -> list[tuple[str, float]]:
        match = " OR ".join('"' + w.replace('"', '""') + '"' for w in words)
        found: list[tuple[int, float]] = []
        for span in [None] if spans is None else spans:
            inside = "" if span is None else "AND rowid BETWEEN ? AND ?"
            found += db.execute(
                f"SELECT rowid, rank FROM words WHERE words MATCH ? {inside} ORDER BY rank, rowid LIMIT ?",
                (match, *(span or ()), limit),
            )
        found = sorted(found, key=lambda hit: (hit[1], hit[0]))[:limit]
        ids: dict[int, str] = {}
        for at in range(0, len(found), _SQL_PARAMETER_CHUNK_SIZE):
            part = [number for number, _ in found[at : at + _SQL_PARAMETER_CHUNK_SIZE]]
            marks = ", ".join("?" for _ in part)
            ids.update(db.execute(f"SELECT number, id FROM passages WHERE number IN ({marks})", part))
        return [(ids[number], rank) for number, rank in found]

    # --- the rest -------------------------------------------------------------

    def count(self, group: str | None = None) -> int:
        """How many passages there are, in all or in one group."""
        with self._lock:
            db = self._open()
            if group is None:
                return self._size(db)[0]
            return db.execute(
                "SELECT COALESCE(SUM(last - first + 1), 0) FROM groups WHERE name = ?", (group,)
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def destroy(self) -> None:
        """Close the index and delete its files."""
        with self._lock:
            self._open()
            self.close()
            for suffix in ("", "-wal", "-shm"):
                (self._path / (_FILENAME + suffix)).unlink(missing_ok=True)
            try:
                self._path.rmdir()
            except OSError:  # it holds something else
                pass

    def __enter__(self) -> "KeywordIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _open(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("Keyword index is not open")
        return self._connection

    @contextmanager
    def _writing(self):
        with self._lock:
            db = self._open()
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise


def _check_rescore(rescore: int | float | None) -> None:
    if rescore is None:
        return
    if isinstance(rescore, bool) or not isinstance(rescore, (int, float)):
        raise TypeError("rescore must be a whole number, a fraction, or None")
    if rescore < 0 or (isinstance(rescore, float) and not rescore <= 1):
        raise ValueError("rescore must be a whole number from 0, or a fraction up to 1.0")


def _how_many(rescore: int | float | None, found: int, k: int) -> int:
    if rescore is None:
        return max(k, min(_RESCORE_CEILING, max(_RESCORE_FLOOR, math.ceil(_DEFAULT_RESCORE * found))))
    if not rescore:
        return 0
    return max(k, math.ceil(rescore * found) if isinstance(rescore, float) else rescore)


def _choosing(
    words: list[str], counts: dict[str, int], n: int, share: float, common: float, k: int
) -> tuple[list[str], int]:
    """The words that choose passages, and about how many they find in the
    ``share`` of the index that is searched: the rarest, up to the common
    ones, and of those only as many as it takes."""
    chosen, found = [], 0.0
    for word in sorted(words, key=lambda w: counts[w]):
        if counts[word] > common * n and found >= max(k, _RESCORE_FLOOR):
            break
        chosen.append(word)
        found += counts[word] * share
    return chosen, min(math.ceil(found), n)


def _score(
    ids: list[str], text_of: TextOf, words: list[str], counts: dict[str, int], n: int, average: float
) -> list[tuple[str, float]]:
    weights = {w: max(_MIN_IDF, math.log((n - counts[w] + 0.5) / (counts[w] + 0.5))) for w in words}
    out = []
    for id_, text in zip(ids, text_of(ids), strict=True):
        if text is None:
            continue
        held = split_words(text)
        times = Counter(held)
        damping = _K1 * (1 - _B + _B * len(held) / average)
        score = sum(weights[w] * times[w] * (_K1 + 1) / (times[w] + damping) for w in words if w in times)
        out.append((id_, score))
    return sorted(out, key=lambda hit: -hit[1])
