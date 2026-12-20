from __future__ import annotations

import multiprocessing
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import traceback
from pathlib import Path

from brinicle import KeywordIndex
from brinicle import split_words
from brinicle import keyword_index as module


def raises(kind, call):
    try:
        call()
    except kind as e:
        return str(e)
    raise AssertionError(f"{kind.__name__} was not raised")


def ids(hits):
    return [id_ for id_, _ in hits]


def filled(path, n=3000, seed=1):
    """An index where a few words are in most passages, with every text."""
    rng = random.Random(seed)
    rare = [f"rare{i}" for i in range(400)]
    texts = {}
    index = KeywordIndex().init(path / "big")
    for g in range(n // 100):
        part = {}
        for i in range(100):
            words = [w for w in ("the", "of", "and") if rng.random() < 0.3]
            words += rng.choices(rare, k=rng.randint(3, 12))
            rng.shuffle(words)
            part[f"{g}:{i}"] = " ".join(words)
        index.add(list(part), list(part.values()), group=str(g))
        texts.update(part)
    return index, texts


def test_finds_any_word_best_first(path):
    with KeywordIndex().init(path / "i") as index:
        index.add(["a", "b", "c"], ["salt and bread", "Bread, bread!", "knives"], group="g")
        hits = index.search("bread SALT")
        assert ids(hits) == ["a", "b"] and hits[0][1] > hits[1][1] > 0
        assert ids(index.search("bread", k=1)) == ["b"]
        assert index.search("zebra") == [] and index.search("?!") == [] and index.search("bread", k=0) == []


def test_empty_index(path):
    with KeywordIndex().init(path / "i") as index:
        index.add([], [], group="g")
        assert index.search("x") == [] and index.count() == 0 and index.delete("g") == 0
        index.optimize()


def test_query_syntax_is_only_words(path):
    with KeywordIndex().init(path / "i") as index:
        index.add(["a"], ["near and not or text"], group="g")
        for query in ('"', "a OR", "NEAR(", "text:", "* text", "-text", "text NOT near", "'; DROP TABLE words"):
            index.search(query)
        assert ids(index.search("NOT")) == ["a"]


def test_words_of_any_script(path):
    assert split_words("हिन्दी में, 2nd_ed. خُبْز") == ["हिन्दी", "में", "2nd_ed", "خُبْز"]
    with KeywordIndex().init(path / "i") as index:
        index.add(["h", "a", "c"], ["हिन्दी व्यंजन", "خُبْز الشعير", "Crème brûlée"], group="g")
        assert ids(index.search("व्यंजन")) == ["h"]
        assert ids(index.search("خُبْز")) == ["a"]
        assert ids(index.search("CRÈME")) == ["c"]


def test_groups_limit_a_search_and_go_as_one(path):
    with KeywordIndex().init(path / "i") as index:
        index.add(["a1"], ["bread"], group="a")
        index.add(["b1"], ["bread bread"], group="b")
        index.add(["a2", "a3"], ["bread and salt", "salt"], group="a")  # a second time
        assert set(ids(index.search("bread"))) == {"a1", "a2", "b1"}
        assert set(ids(index.search("bread", groups=["a"]))) == {"a1", "a2"}
        assert len(index.search("bread", groups=["a", "b", "a"])) == 3
        assert index.search("bread", groups=[]) == [] == index.search("bread", groups=["missing"])
        raises(TypeError, lambda: index.search("bread", groups="a"))
        assert (index.count(), index.count("a"), index.count("missing")) == (4, 3, 0)
        assert index.delete("a") == 3 and index.delete("a") == 0
        assert ids(index.search("bread salt")) == ["b1"] and index.count() == 1
        index.add(["a1"], ["new bread"], group="a")  # the id is free again
        assert set(ids(index.search("bread"))) == {"a1", "b1"}


def test_a_failed_add_changes_nothing(path):
    with KeywordIndex().init(path / "i") as index:
        index.add(["a"], ["bread"], group="g")
        assert "already" in raises(ValueError, lambda: index.add(["b", "a"], ["bread", "x"], group="g"))
        raises(ValueError, lambda: index.add(["c", "c"], ["bread", "x"], group="h"))
        raises(ValueError, lambda: index.add(["c"], [], group="h"))
        raises(AttributeError, lambda: index.add(["c", "d"], ["bread", None], group="h"))
        assert index.count() == 1 and ids(index.search("bread")) == ["a"]


def test_scores_are_those_of_sqlite(path):
    """Scoring again must rank as SQLite does, or the two could not be mixed."""
    index, texts = filled(path)
    for small in (module._SMALL, 0):
        module._SMALL, kept = small, module._SMALL
        try:
            every = index.search("the of rare1 rare2 rare3", 3000, common=1.0)
            again = index.search("the of rare1 rare2 rare3", 3000, text_of=lambda i: [texts[x] for x in i], rescore=1.0)
        finally:
            module._SMALL = kept
        expected = dict(every)
        assert again and all(abs(score - expected[id_]) < 1e-9 for id_, score in again)
    index.close()


def with_small(value, call):
    kept, module._SMALL = module._SMALL, value
    try:
        return call()
    finally:
        module._SMALL = kept


def test_common_words_do_not_choose_but_count_in_the_order(path):
    index, texts = filled(path)
    asked = []

    def text_of(wanted):
        asked.append(len(wanted))
        return [texts[i] for i in wanted]

    query = "the of and rare7 rare8 rare9"
    best = ids(index.search(query, 10, common=1.0))
    again = with_small(0, lambda: ids(index.search(query, 10, text_of=text_of, rescore=1.0)))
    without = with_small(0, lambda: ids(index.search(query, 10)))
    assert again == best and without != best
    assert all("rare7" in texts[i] or "rare8" in texts[i] or "rare9" in texts[i] for i in again)
    index.close()


def test_rescore_is_a_number_a_share_or_off(path):
    index, texts = filled(path)
    asked = []

    def text_of(wanted):
        asked.append(len(wanted))
        return [texts[i] for i in wanted]

    def asks(k=10, **options):
        asked.clear()
        hits = with_small(0, lambda: index.search("the rare1 rare2 rare3 rare4", k, text_of=text_of, **options))
        assert len(hits) == k
        return sum(asked)

    found = len(index.search("rare1 rare2 rare3 rare4", 3000))
    assert asks(rescore=25) == 25 and asks(rescore=0) == 0
    assert asks(rescore=3) == 10  # never fewer than it must return
    assert found * 0.45 < asks(rescore=0.5) < found * 0.65  # words that share a passage count twice
    assert asks() == 100  # the floor of the default
    assert asks(k=150) == 150
    assert module._how_many(None, 2_000, 10) == 200 and module._how_many(None, 10**6, 10) == 300
    assert module._how_many(0.1, 10**6, 10) == 100_000 and module._how_many(5_000, 10, 10) == 5_000
    for bad in (-1, 1.5, -0.1, float("nan")):
        raises(ValueError, lambda: index.search("x", rescore=bad))
    for bad in (True, "10%"):
        raises(TypeError, lambda: index.search("x", rescore=bad))
    index.close()


def test_a_query_of_common_words_still_finds(path):
    index, texts = filled(path)
    hits = with_small(0, lambda: index.search("the of and", 10, text_of=lambda i: [texts[x] for x in i]))
    assert len(hits) == 10
    index.close()


def test_a_small_group_is_ranked_by_every_word(path):
    index, texts = filled(path)
    query = "the of and rare1"
    every = index.search(query, 50, groups=["3"], common=1.0)
    assert with_small(100, lambda: index.search(query, 50, groups=["3"])) == every and len(every) == 50
    index.close()


def test_a_passage_whose_text_is_gone_is_left_out(path):
    index, texts = filled(path)
    query = "the rare1 rare2 rare3 rare4"
    first = with_small(0, lambda: index.search(query, 1, text_of=lambda i: [texts[x] for x in i]))[0][0]
    hits = with_small(0, lambda: index.search(query, 5, text_of=lambda i: [None if x == first else texts[x] for x in i]))
    assert hits and first not in ids(hits)
    index.close()


def test_optimize_and_reopening_change_no_result(path):
    index, _ = filled(path)
    before = index.search("the rare1 rare2", 20)
    index.optimize()
    assert index.search("the rare1 rare2", 20) == before
    index.close()
    index.close()
    raises(RuntimeError, lambda: index.search("x"))
    with KeywordIndex().init(path / "big") as index:
        assert index.search("the rare1 rare2", 20) == before
        raises(RuntimeError, lambda: index.init(path / "big"))


def test_destroy_removes_only_its_files(path):
    index = KeywordIndex().init(path / "i")
    index.add(["a"], ["x"], group="g")
    index.destroy()
    assert not (path / "i").exists()
    index = KeywordIndex().init(path / "i")
    (path / "i" / "mine.txt").write_text("x")
    index.destroy()
    assert [p.name for p in (path / "i").iterdir()] == ["mine.txt"]


def test_refuses_a_newer_file_and_an_old_sqlite(path):
    KeywordIndex().init(path / "i").close()
    db = sqlite3.connect(path / "i" / module._FILENAME)
    db.execute("PRAGMA user_version = 99")
    db.close()
    assert "99" in raises(RuntimeError, lambda: KeywordIndex().init(path / "i"))
    kept, module._MIN_SQLITE = module._MIN_SQLITE, (99, 0, 0)
    try:
        assert "SQLite" in raises(RuntimeError, lambda: KeywordIndex().init(path / "j"))
    finally:
        module._MIN_SQLITE = kept


def _write(path, name):
    with KeywordIndex().init(path) as index:
        for i in range(30):
            index.add([f"{name}{i}a", f"{name}{i}b"], ["bread salt", "bread"], group=f"{name}{i}")


def test_processes_write_and_read_at_once(path):
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_write, args=(path / "i", name)) for name in "xyz"]
    for w in workers:
        w.start()
    with KeywordIndex().init(path / "i") as index:
        while any(w.is_alive() for w in workers):
            assert index.count() % 2 == 0  # never half of an add
            index.search("bread")
        for w in workers:
            w.join()
            assert w.exitcode == 0
        assert index.count() == 180 and len(index.search("bread", 500)) == 180


def test_threads_share_one_index(path):
    index, _ = filled(path)
    expected, failures = index.search("the rare1", 10), []

    def read():
        try:
            for _ in range(30):
                assert index.search("the rare1", 10) == expected
        except BaseException as e:
            failures.append(e)

    threads = [threading.Thread(target=read) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures
    index.close()


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            folder = Path(tempfile.mkdtemp(prefix="keyword_index_test_"))
            try:
                test(folder)
                print(f"[OK] {name}")
            except Exception:
                failed += 1
                print(f"[NOT OK] {name}")
                traceback.print_exc()
            finally:
                shutil.rmtree(folder, ignore_errors=True)
    sys.exit(1 if failed else 0)
