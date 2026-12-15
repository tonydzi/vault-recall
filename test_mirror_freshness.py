"""test_mirror_freshness.py: a backend mirror never answers from another index build.

Run: python test_mirror_freshness.py
No models, no network, no engines: a fake engine records what it is asked to hold.

The bug (#1): `index` without `--backend` rewrites the numpy index and leaves the
mirror alone, so `Index.search` mapped the mirror's ids into the new chunk list.
These checks pin the sidecar that records which build a mirror came from, and the
refill that runs when the sidecar does not match the index just loaded.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vault_recall as vr  # noqa: E402

FAILS = []


def chk(label, cond):
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        FAILS.append(label)


class FakeEngine:
    """Stands in for a backend: remembers the meta it was handed."""

    name = "fake"

    def __init__(self):
        self.held = None
        self.refills = 0

    def replace_all(self, meta, vecs):
        self.held = list(meta)
        self.refills += 1


def load(dir_, meta, indexed_at, backend="fake", build_id=None):
    """An Index with a hand-built meta, the way _maybe_reload would leave one."""
    idx = vr.Index(dir_)
    idx.backend_name = backend
    idx.meta = meta
    idx.vecs = None
    idx.indexed_at = indexed_at
    idx.build_id = build_id
    return idx


def main():
    print("mirror freshness (#1)")
    with tempfile.TemporaryDirectory() as tmp:
        meta = [{"path": "a/one.md", "text": "one"}]
        idx = load(tmp, meta, "2026-12-14T00:00:00")
        engine = FakeEngine()

        chk("a mirror with no sidecar is refilled", idx._ensure_mirror_fresh(engine) is True and engine.refills == 1)
        chk("the refill hands over the loaded meta", engine.held == meta)
        chk("the sidecar records the build it came from",
            json.loads(vr.mirror_stamp_path(idx.dir, "fake").read_text())["indexed_at"] == "2026-12-14T00:00:00")
        chk("a fresh sidecar counts as fresh", vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T00:00:00") is True)
        chk("another build's sidecar is not fresh", vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T01:00:00") is False)

        chk("a second call does not refill again",
            idx._ensure_mirror_fresh(engine) is True and engine.refills == 1)

        # The bug: index runs again without --backend, so the chunk list changes but
        # the mirror still holds the old ids.
        next_meta = [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}]
        idx2 = load(tmp, next_meta, "2026-12-14T01:00:00")
        engine2 = FakeEngine()
        idx2._ensure_mirror_fresh(engine2)
        chk("a stale mirror is refilled from the new index", engine2.refills == 1 and engine2.held == next_meta)
        chk("the sidecar follows the new build",
            json.loads(vr.mirror_stamp_path(idx.dir, "fake").read_text())["chunks"] == 2)

        chk("a broken sidecar counts as stale", (vr.mirror_stamp_path(idx.dir, "fake").write_text("{not json"),
                                                  vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T01:00:00"))[1] is False)

        # Backends keep their own sidecar name, so one engine's refill does not
        # excuse another's stale mirror.
        other = idx2.backend_name
        idx2.backend_name = "sqlite-vec"
        engine3 = FakeEngine()
        idx2._ensure_mirror_fresh(engine3)
        chk("each backend has its own stamp", engine3.refills == 1 and other == "fake")

    # A rebuild inside the same second is still a different build: the display timestamp
    # cannot tell the two apart, so the sidecar records the build id as well.
    print("same-second rebuild")
    with tempfile.TemporaryDirectory() as tmp2:
        same = "2026-12-14T02:00:00"
        first = load(tmp2, [{"path": "a/one.md", "text": "one"}], same, build_id="build-a")
        first._ensure_mirror_fresh(FakeEngine())
        second = load(tmp2, [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}],
                      same, build_id="build-b")
        engine = FakeEngine()
        second._ensure_mirror_fresh(engine)
        chk("a rebuild in the same second refills the mirror",
            engine.refills == 1 and engine.held == second.meta)
        chk("the sidecar names the build it holds",
            json.loads(vr.mirror_stamp_path(second.dir, "fake").read_text()).get("build_id") == "build-b")

    # A cached handle holds the previous build's ids, so a reload must drop it.
    print("cached handle")
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp3:
        import numpy as np
        d = Path(tmp3)

        def write_index(chunks, tag):
            sub = d / ".vault-recall"          # Index(vault) keeps the index beside the vault
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        write_index([{"path": "a/one.md", "text": "one"}], "build-1")
        live = vr.Index(d)
        live.backend_name = "fake"
        live._maybe_reload()
        live._backend = FakeEngine()
        write_index([{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}], "build-2")
        live._maybe_reload()
        chk("a reload drops the cached handle", live._backend is None and live.build_id == "build-2")

    # A refill that fails leaves no handle for the next call to trust.
    print("failed refill")
    with tempfile.TemporaryDirectory() as tmp4:
        import vault_recall_backends as vrb

        class Exploding(FakeEngine):
            def replace_all(self, meta, vecs):
                raise RuntimeError("partial refill")

        broken = load(tmp4, [{"path": "a/one.md", "text": "one"}], "build-x", build_id="build-x")
        original = vrb.open_backend
        vrb.open_backend = lambda name, dir_, dim: Exploding()
        try:
            raised = False
            try:
                broken._engine()
            except RuntimeError:
                raised = True
            chk("a failed refill does not cache a handle", raised and broken._backend is None)
        finally:
            vrb.open_backend = original

    # A reader that loaded an older build must not publish its mirror over a newer one.
    print("stale reader")
    with tempfile.TemporaryDirectory() as tmp5:
        import numpy as np
        d5 = Path(tmp5)
        sub5 = d5 / ".vault-recall"
        sub5.mkdir(parents=True, exist_ok=True)
        newer = [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}]

        def write_build(chunks, tag):
            (sub5 / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub5 / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        write_build(newer, "build-new")
        vr.write_mirror_stamp(sub5, "fake", "build-new", 2, "build-new")
        stale = load(d5, [{"path": "a/one.md", "text": "one"}], "build-old", build_id="build-old")
        stale_engine = FakeEngine()
        published = stale._ensure_mirror_fresh(stale_engine)
        chk("an older reader refuses to publish its mirror", published is False and stale_engine.refills == 0)
        chk("the newer mirror stamp survives the older reader",
            json.loads(vr.mirror_stamp_path(sub5, "fake").read_text()).get("build_id") == "build-new")

        # _engine retries on the build that is on disk, instead of trusting the old handle.
        import vault_recall_backends as vrb
        write_build([{"path": "a/one.md", "text": "one"}], "build-old")
        vr.write_mirror_stamp(sub5, "fake", "build-old", 1, "build-old")
        live5 = vr.Index(d5)
        live5.backend_name = "fake"
        live5._maybe_reload()                          # this reader loaded build-old
        write_build(newer, "build-new")                # another process indexes meanwhile
        vr.write_mirror_stamp(sub5, "fake", "build-new", 2, "build-new")
        original_open = vrb.open_backend
        fresh_engine = FakeEngine()
        vrb.open_backend = lambda name, dir_, dim: fresh_engine
        try:
            got = live5._engine()
            chk("a reader that fell behind reopens on the disk build",
                got is fresh_engine and live5.build_id == "build-new" and live5._backend is fresh_engine)
        finally:
            vrb.open_backend = original_open

    # A rebuild during embed must not leave the ids of one build mapped into the meta of another.
    print("rebuild during embed")
    with tempfile.TemporaryDirectory() as tmp6:
        import numpy as np
        import vault_recall_backends as vrb
        d6 = Path(tmp6)
        sub6 = d6 / ".vault-recall"
        sub6.mkdir(parents=True, exist_ok=True)
        one = [{"path": "a/one.md", "title": "one", "type": "a", "date": "", "hash": "h", "text": "one"}]
        two = [{"path": "a/aaa.md", "title": "aaa", "type": "a", "date": "", "hash": "h", "text": "aaa"},
               dict(one[0])]

        def write_build6(chunks, tag):
            (sub6 / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub6 / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        class IdEngine(FakeEngine):
            def search(self, q, k, scope=None):
                return [(0, 0.9)]

        write_build6(one, "build-1")
        vr.write_mirror_stamp(sub6, "fake", "build-1", 1, "build-1")
        live6 = vr.Index(d6)
        live6.backend_name = "fake"
        live6._maybe_reload()
        engine6 = IdEngine()
        engine6.held = list(live6.meta)
        original_open, original_embed = vrb.open_backend, vr.embed

        def open_note(name, dir_, dim):
            engine6.held = list(live6.meta)
            return engine6

        def embed_then_rebuild(texts, kind):
            if kind == "query":
                write_build6(two, "build-2")             # another request, or `index`, lands
                vr.write_mirror_stamp(sub6, "fake", "build-2", 2, "build-2")
                live6._maybe_reload()
            return np.zeros(4, "float32")

        vrb.open_backend, vr.embed = open_note, embed_then_rebuild
        try:
            hits = live6.search("anything", n=1, rerank=False)
        finally:
            vrb.open_backend, vr.embed = original_open, original_embed
        chk("a rebuild during embed answers from the new build",
            len(hits) == 1 and hits[0]["path"] == "a/aaa.md")

    # Another process can refill the shared mirror while this one is in a query, so the
    # ids that come back belong to a chunk list this reader never loaded.
    print("refill during a query")
    with tempfile.TemporaryDirectory() as tmp7:
        import numpy as np
        import vault_recall_backends as vrb
        d7 = Path(tmp7)
        sub7 = d7 / ".vault-recall"
        sub7.mkdir(parents=True, exist_ok=True)
        one = [{"path": "a/one.md", "title": "one", "type": "a", "date": "", "hash": "h", "text": "one"}]
        two = [{"path": "a/aaa.md", "title": "aaa", "type": "a", "date": "", "hash": "h", "text": "aaa"},
               dict(one[0])]

        def write_build7(chunks, tag):
            (sub7 / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub7 / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        class SilentEngine(FakeEngine):
            def search(self, q, k, scope=None):
                return [(0, 0.9)]

        class RefillingEngine(SilentEngine):
            """Another process publishes a new build and fills the mirror mid-query."""

            def search(self, q, k, scope=None):
                write_build7(two, "build-2")
                vr.write_mirror_stamp(sub7, "fake", "build-2", 2, "build-2")
                return [(0, 0.9)]

        write_build7(one, "build-1")
        vr.write_mirror_stamp(sub7, "fake", "build-1", 1, "build-1")
        live7 = vr.Index(d7)
        live7.backend_name = "fake"
        live7._maybe_reload()
        opened = []
        original_open, original_embed = vrb.open_backend, vr.embed

        def open_engine(name, dir_, dim):
            engine = RefillingEngine() if not opened else SilentEngine()
            opened.append(engine)
            engine.held = list(live7.meta)
            return engine

        vrb.open_backend = open_engine
        vr.embed = lambda texts, kind: np.zeros(4, "float32")
        try:
            hits = live7.search("anything", n=1, rerank=False)
        finally:
            vrb.open_backend, vr.embed = original_open, original_embed
        chk("a refill during a query does not map its ids into the old meta",
            len(hits) == 1 and hits[0]["path"] == "a/aaa.md")
        chk("the reader answered from the build on disk", live7.build_id == "build-2")

    # A handle opened before its table existed must rebind once another process fills it.
    print("late binding")
    import vault_recall_backends as vrb2

    class NoRebind:
        def search(self, q, k, scope=None):
            return []

    chk("a backend without a rebind is left alone", vrb2.refresh_backend(NoRebind()) is True)

    class LateTable:
        """Shaped like LanceDBBackend: no table at open, filled by another process later."""

        def __init__(self):
            self.tbl = None
            self.filled = False

        def refresh(self):
            if self.tbl is None and self.filled:
                self.tbl = "chunks"
            return self.tbl is not None

        def search(self, q, k, scope=None):
            return [] if self.tbl is None else [(0, 0.9)]

    late = LateTable()
    chk("a handle with no table cannot serve yet",
        late.search(None, 1) == [] and vrb2.refresh_backend(late) is False)
    late.filled = True
    chk("the handle rebinds once the table exists",
        vrb2.refresh_backend(late) is True and late.tbl == "chunks")

    # An existing LanceDB handle must rebind after a peer refill drops and recreates
    # the chunks table; keeping the old table serves ids from the previous build.
    print("lancedb rebind")

    class FakeLanceDB:
        def __init__(self):
            self.tables = {"chunks": object()}
            self.opened = []

        def table_names(self):
            return list(self.tables)

        def open_table(self, name):
            self.opened.append(name)
            return self.tables[name]

    existing = object.__new__(vrb2.LanceDBBackend)
    existing.db = FakeLanceDB()
    existing.tbl = existing.db.tables["chunks"]       # table A, opened before the refill
    old_table = existing.tbl
    existing.db.tables["chunks"] = object()           # peer replace_all recreates chunks
    chk("an existing LanceDB table is rebound after a peer refill",
        vrb2.refresh_backend(existing) is True
        and existing.tbl is existing.db.tables["chunks"]
        and existing.tbl is not old_table)
    existing.db.tables.clear()                        # peer dropped chunks; nothing to bind
    chk("a LanceDB handle loses a table that is gone",
        vrb2.refresh_backend(existing) is False and existing.tbl is None)

    # A handle that cannot rebind must not be cached, or every query answers nothing.
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp8:
        d8 = Path(tmp8)
        sub8 = d8 / ".vault-recall"
        sub8.mkdir(parents=True, exist_ok=True)
        (sub8 / "meta.json").write_text(json.dumps(
            {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": "build-1",
             "build_id": "build-1", "chunks": [{"path": "a/one.md", "text": "one"}]}),
            encoding="utf-8")
        np.save(sub8 / "vectors.npy", np.zeros((1, 4), "float32"))
        vr.write_mirror_stamp(sub8, "fake", "build-1", 1, "build-1")

        class Unbound(LateTable):
            def refresh(self):
                return False

        live8 = vr.Index(d8)
        live8.backend_name = "fake"
        live8._maybe_reload()
        original_open8 = vrb2.open_backend
        vrb2.open_backend = lambda name, dir_, dim: Unbound()
        try:
            got = live8._engine()
        finally:
            vrb2.open_backend = original_open8
        chk("a handle that cannot rebind is not cached", got is None and live8._backend is None)

    # `index --backend` fills the mirror too. A serving reader can refill it from a
    # query at the same moment, so the eager write must take the same lock.
    print("eager index")
    with tempfile.TemporaryDirectory() as tmp9:
        import contextlib
        import numpy as np
        import vault_recall_backends as vrb3

        vault9 = Path(tmp9) / "vault"
        (vault9 / "a").mkdir(parents=True)
        (vault9 / "a" / "one.md").write_text("one\n", encoding="utf-8")
        seen = {"depth": 0, "inside": None, "names": []}

        class CountEngine(FakeEngine):
            def replace_all(self, meta, vecs):
                seen["inside"] = seen["depth"] > 0
                super().replace_all(meta, vecs)

            def count(self):
                return len(self.held or [])

            def close(self):
                pass

        @contextlib.contextmanager
        def recording_lock(index_dir, name):
            seen["depth"] += 1
            seen["names"].append(name)
            try:
                yield
            finally:
                seen["depth"] -= 1

        original_open3, original_embed3, original_lock3 = vrb3.open_backend, vr.embed, vr.mirror_refill_lock
        vrb3.open_backend = lambda name, dir_, dim: CountEngine()
        vr.embed = lambda texts, kind="passage": [np.zeros(4, "float32") for _ in texts]
        vr.mirror_refill_lock = recording_lock
        try:
            vr.build_index(vault9, quiet=True, backend="fake")
        finally:
            vrb3.open_backend, vr.embed, vr.mirror_refill_lock = original_open3, original_embed3, original_lock3
        chk("a build writes its mirror under the refill lock", seen["inside"] is True)
        chk("the lock names the backend it guards", seen["names"] == ["fake"])

    print(f"\nmirror freshness: {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
