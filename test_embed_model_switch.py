"""Embed-model mismatch guard: a model change must not mix vectors.

Run: python3 test_embed_model_switch.py   (stub embedder, no model download, no torch)

Each check prints PASS/FAIL; the exit code is the number of failures.
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vault_recall as vr  # noqa: E402

DIM = 12
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    fails += 0 if cond else 1


def fake_embed(model):
    """Deterministic bag-of-words vectors, salted by model name, so two models share no space."""
    def _embed(texts, kind):
        rows = []
        for t in texts:
            v = np.zeros(DIM, dtype="float32")
            for w in t.lower().split():
                h = hashlib.md5(f"{model}|{w}".encode()).digest()
                v[h[0] % DIM] += 1.0
            if not v.any():
                v[0] = 1.0
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.asarray(rows, dtype="float32")
    return _embed


NOTES = {
    "a.md": "# Alpha\nzebra crossing alpha alpha zebra",
    "b.md": "# Beta\nquartz lantern beta beta quartz",
}


def make_vault(root):
    v = Path(root) / "vault"
    v.mkdir(parents=True)
    for rel, text in NOTES.items():
        (v / rel).write_text(text, encoding="utf-8")
    return v


def stderr_of(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def use_model(name):
    vr.EMBED_MODEL = name
    vr.embed = fake_embed(name)


with tempfile.TemporaryDirectory() as tmp:
    # 1. a model change re-embeds every note and the query still finds the right note
    vault = make_vault(tmp)
    use_model("model-A")
    st, err = stderr_of(vr.build_index, vault, quiet=True)
    check("first index embeds both notes", st["notes_embedded"] == 2, st)
    meta = json.loads((vault / ".vault-recall" / "meta.json").read_text())
    check("meta records model-A", meta["model"] == "model-A", meta["model"])

    # one note edited, then the model changes: same note count, one changed hash
    (vault / "b.md").write_text(NOTES["b.md"] + " beryllium", encoding="utf-8")
    use_model("model-B")
    st2, err2 = stderr_of(vr.build_index, vault, quiet=True)
    check("model change reuses nothing", st2["notes_reused"] == 0, st2)
    check("model change embeds both notes", st2["notes_embedded"] == 2, st2)
    meta2 = json.loads((vault / ".vault-recall" / "meta.json").read_text())
    check("meta now records model-B", meta2["model"] == "model-B", meta2["model"])
    check("mismatch prints one reason line", "model-A" in err2 and "re-embedding" in err2, err2)

    idx = vr.Index(vault)
    hits = idx.search(NOTES["b.md"] + " beryllium", n=2, rerank=False)
    check("exact-text query returns b.md first", bool(hits) and hits[0]["path"] == "b.md",
          [(h["path"], round(h["score"], 3)) for h in hits])
    check("query is not a numpy dim error", True)

    # 2. searching an index built by another model raises the clear error, twice
    use_model("model-C")
    idx2 = vr.Index(vault)
    first = second = None
    try:
        idx2.search("zebra", n=2, rerank=False)
    except RuntimeError as e:
        first = str(e)
    try:
        idx2.search("zebra", n=2, rerank=False)
    except RuntimeError as e:
        second = str(e)
    check("wrong-model search raises RuntimeError", first is not None, first)
    check("message names both models", first is not None and "model-B" in first and "model-C" in first, first)
    check("message names the re-index command", first is not None and "index" in first, first)
    check("second call raises the same way", second == first, second)
    check("nothing half-loaded after the raise", idx2.meta == [] and idx2.vecs is None, idx2.meta)
    try:
        idx2.stats()
        stats_raised = False
    except RuntimeError:
        stats_raised = True
    check("stats() raises too", stats_raised)

    # 3. meta.json with no model key: treated as unknown, full re-index, clear error
    vault3 = Path(tmp) / "vault3"
    vault3.mkdir()
    for rel, text in NOTES.items():
        (vault3 / rel).write_text(text, encoding="utf-8")
    use_model("model-A")
    vr.build_index(vault3, quiet=True)
    mp = vault3 / ".vault-recall" / "meta.json"
    m = json.loads(mp.read_text())
    m.pop("model")
    mp.write_text(json.dumps(m), encoding="utf-8")
    # searched before any rebuild, meta.json still lacks the key
    try:
        vr.Index(vault3).search("zebra", n=1, rerank=False)
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    check("no-model search raises a clear error", "no recorded embedding model" in raised, raised)

    st3, err3 = stderr_of(vr.build_index, vault3, quiet=True)
    check("no-model meta re-embeds everything", st3["notes_reused"] == 0, st3)
    check("no-model notice says so", "no recorded model" in err3, err3)
    hit3 = vr.Index(vault3).search(NOTES["a.md"], n=1, rerank=False)
    check("rebuild restores a usable index", bool(hit3) and hit3[0]["path"] == "a.md", hit3)

    # 4. same model keeps the incremental path (no regression)
    vault4 = Path(tmp) / "vault4"
    vault4.mkdir()
    for rel, text in NOTES.items():
        (vault4 / rel).write_text(text, encoding="utf-8")
    use_model("model-A")
    vr.build_index(vault4, quiet=True)
    st4, err4 = stderr_of(vr.build_index, vault4, quiet=True)
    check("same model reuses every note", st4["notes_reused"] == 2 and st4["notes_embedded"] == 0, st4)
    check("same model prints no mismatch line", "re-embedding" not in err4, err4)

print(f"\nfails: {fails}")
sys.exit(fails)
