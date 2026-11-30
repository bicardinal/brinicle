"""Library-level isolation tests.

- Indexes with different lexical configs in one process each keep their own
  scoring (the configs used to be process-wide: the last engine created won).
- Temp files left by a crashed writer are removed, while another writer's
  in-progress ingest file is kept.

    PYTHONPATH=. python tests/engine_isolation_test.py
"""

import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

import brinicle

WORDS = (
    "red blue green black white small large steel wooden cotton leather "
    "chair table lamp shirt shoe phone case cable bottle bag desk sofa"
).split()


def make_items(n, rng):
    items = []
    for i in range(n):
        title = " ".join(rng.choice(WORDS, size=rng.integers(2, 6)))
        items.append((f"item-{i}", title, f"cat{rng.integers(0, 5)}"))
    return items


def search_all(engine, queries):
    return [engine.search_with_distance(q, k=10, category=c) for q, c in queries]


class IsolationTests:
    def setup(self):
        self.tmp = tempfile.mkdtemp(prefix="brinicle_isolation_")

    def teardown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lexical_configs_are_per_index(self):
        rng = np.random.default_rng(3)
        items = make_items(800, rng)
        queries = [(" ".join(rng.choice(WORDS, size=3)), f"cat{i % 5}") for i in range(40)]

        def build(name, alpha):
            e = brinicle.ItemSearchEngine(
                os.path.join(self.tmp, name), dim=64, alpha=alpha, seed=0
            )
            e.init("build")
            for eid, title, cat in items:
                e.ingest(eid, title, category=cat)
            e.finalize()
            return e

        a = build("a", alpha=0.95)
        before = search_all(a, queries)

        # A second index with very different weights in the same process.
        b = build("b", alpha=0.05)
        b_results = search_all(b, queries)

        after = search_all(a, queries)
        assert after == before, "index a's scoring changed when index b was created"
        assert b_results != before, "the two configs should score differently"

        # and an index opened from disk later uses its own manifest's config
        a2 = brinicle.ItemSearchEngine(os.path.join(self.tmp, "a"), dim=64, alpha=0.95)
        assert search_all(a2, queries) == before
        for e in (a, b, a2):
            e.close()

    def test_orphan_temp_files_are_removed(self):
        base = os.path.join(self.tmp, "p")
        rng = np.random.default_rng(5)
        X = rng.standard_normal((300, 16)).astype(np.float32)

        e1 = brinicle.VectorEngine(base, 16)
        e1.init("build")
        for i in range(200):
            e1.ingest(f"v{i}", X[i])
        e1.finalize()

        shard = base + ".shard.0"
        orphans = [
            shard + ".tmp.111.222.l0deg",
            shard + ".tmp.111.222.upnbr",
            shard + ".main.new",
            shard + ".delta.new.111.222",
            shard + ".merged.tmp.111.222",
            shard + ".ingest.tmp.111.222",  # nobody holds its lock
        ]
        for p in orphans:
            with open(p, "wb") as f:
                f.write(b"x" * 64)

        # Another writer has an ingest in progress: its file must survive.
        e2 = brinicle.VectorEngine(base)
        e2.init("insert")
        e2.ingest("from-e2", X[250])
        live = [
            os.path.join(self.tmp, f)
            for f in os.listdir(self.tmp)
            if ".ingest.tmp." in f and not f.endswith("111.222")
        ]
        assert len(live) == 1, live

        # Any finalize cleans up.
        e1.init("insert")
        e1.ingest("from-e1", X[251])
        e1.finalize()

        left = [p for p in orphans if os.path.exists(p)]
        assert left == [], left
        assert os.path.exists(live[0]), "the live ingest file was removed"

        e2.finalize()
        assert e2.search(X[250], k=1) == ["from-e2"]
        assert e1.search(X[251], k=1) == ["from-e1"]
        e1.close()
        e2.close()


def main():
    suite = IsolationTests()
    names = [n for n in dir(suite) if n.startswith("test_")]
    passed = 0
    for name in names:
        suite.setup()
        try:
            getattr(suite, name)()
            print(f"[OK] {name} PASSED")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
        finally:
            suite.teardown()
    print(f"Results: {passed}/{len(names)} tests passed")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
