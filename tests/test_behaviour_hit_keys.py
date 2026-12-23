# pylint: disable=missing-docstring, import-outside-toplevel, protected-access, redefined-outer-name
# SPDX-FileCopyrightText: 2026 Ashlesha T
# SPDX-License-Identifier: MIT
#
# This file is part of CogniRepo — https://github.com/ashlesh-t/cognirepo
# Licensed under MIT. See LICENSE file in repository root.

"""
#577 — `lookup_symbol` and `context_pack` hits were recorded under keys the scorer never looks
up (a file path, or nothing), and retrieval labels recorded before #568 (`ast`, `memory`, ...)
were still listed as hot symbols. Hits are now recorded as `file::name`, once per call, and
hot-symbol lists contain only code symbols.
"""
from __future__ import annotations

import textwrap
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def tracker(tmp_path, monkeypatch):
    from core.vector_db import local_vector_db
    from data.graph import behaviour_tracker
    from interface.server import mcp_server

    monkeypatch.setattr(behaviour_tracker, "_behaviour_file", lambda: str(tmp_path / "behaviour.json"))
    bt = behaviour_tracker.BehaviourTracker(graph=MagicMock())
    monkeypatch.setattr(mcp_server, "_behaviour_enabled", lambda: True)
    monkeypatch.setattr(mcp_server, "_get_graph", lambda: MagicMock())
    monkeypatch.setattr(behaviour_tracker, "BehaviourTracker", lambda *a, **k: bt)
    monkeypatch.setattr(local_vector_db, "LocalVectorDB", lambda *a, **k: None)
    return bt


def _hits(bt) -> dict[str, float]:
    return {k: v["hit_count"] for k, v in bt.get_all_scores_with_recency().items()}


# ── lookup_symbol ─────────────────────────────────────────────────────────────


@pytest.fixture()
def indexer(isolated_cognirepo, tmp_path, monkeypatch):  # pylint: disable=unused-argument
    from data.graph.knowledge_graph import KnowledgeGraph
    from intelligence.indexer.ast_indexer import ASTIndexer
    from intelligence.indexer.language_registry import clear_cache

    clear_cache()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.py").write_text(textwrap.dedent("""\
        class Flask:
            def make_response(self, rv):
                return rv


        def make_response(*args):
            return args
    """), encoding="utf-8")
    idx = ASTIndexer(graph=KnowledgeGraph())
    idx.index_file("app.py", str(tmp_path / "app.py"))
    idx._build_reverse_index()
    return idx


def _lookup(indexer, tmp_path, name):
    from interface.server import mcp_server

    @contextmanager
    def fake_ctx(_repo_path=None):
        yield str(tmp_path), MagicMock(), indexer

    with patch.object(mcp_server, "_repo_ctx", fake_ctx):
        return mcp_server.lookup_symbol(name, repo_path=str(tmp_path))


def test_lookup_symbol_records_file_and_name(indexer, tracker, tmp_path):
    _lookup(indexer, tmp_path, "Flask.make_response")
    assert _hits(tracker) == {"app.py::make_response": 1.0}


def test_lookup_symbol_counts_one_hit_per_call(indexer, tracker, tmp_path):
    # two definitions in the same file share the scorer's key: still one hit for the call
    result = _lookup(indexer, tmp_path, "make_response")
    assert len(result) == 2
    _lookup(indexer, tmp_path, "make_response")
    assert _hits(tracker) == {"app.py::make_response": 2.0}


def test_lookup_symbol_miss_records_no_hit(indexer, tracker, tmp_path):
    _lookup(indexer, tmp_path, "no_such_thing")
    assert _hits(tracker) == {}


# ── context_pack ──────────────────────────────────────────────────────────────


def _pack(candidates):
    from interface.tools.context_pack import context_pack
    with patch("interface.tools.context_pack.hybrid_retrieve", return_value=candidates), \
            patch("interface.tools.context_pack.episodic_bm25_filter", return_value=[]):
        return context_pack("where is the retriever")


CANDIDATES = [
    {"text": "FUNCTION hybrid_retrieve in retrieval/hybrid.py:249 — Single entry",
     "final_score": 0.9, "source": "ast"},
    {"text": "CLASS HybridRetriever in retrieval/hybrid.py:40", "final_score": 0.6, "source": "ast"},
    {"text": "notes about retrieval", "final_score": 0.8, "source": "semantic"},
]


def test_context_pack_code_sections_name_their_symbol():
    pytest.importorskip("tiktoken")
    sections = _pack(CANDIDATES)["sections"]
    code = [s for s in sections if s["bucket"] == "code"]
    assert [(s["symbol_name"], s["source"]) for s in code] == [
        ("hybrid_retrieve", "retrieval/hybrid.py:249"),
        ("HybridRetriever", "retrieval/hybrid.py:40"),
    ]
    assert all("symbol_name" not in s for s in sections if s["bucket"] != "code")


def test_context_pack_hits_use_the_scorer_key_once(tracker):
    pytest.importorskip("tiktoken")
    from interface.server import mcp_server
    result = _pack(CANDIDATES + [dict(CANDIDATES[0])])  # the same symbol twice in one pack
    mcp_server._behaviour_record_query("where is the retriever", result)
    assert _hits(tracker) == {"retrieval/hybrid.py::hybrid_retrieve": 1.0,
                              "retrieval/hybrid.py::HybridRetriever": 1.0}


def test_section_key_matches_retrieval():
    from data.graph.graph_utils import behaviour_key
    from interface.server.mcp_server import _section_behaviour_key
    sec = {"bucket": "code", "symbol_name": "hot", "source": "pkg/a.py:12"}
    assert _section_behaviour_key(sec) == behaviour_key("hot", "pkg/a.py")
    assert _section_behaviour_key({"bucket": "doc", "source": "memory"}) == ""
    assert _section_behaviour_key({"bucket": "episodic", "source": "2026-01-01"}) == ""


# ── hot symbol lists ──────────────────────────────────────────────────────────

LEGACY = {
    "ast": {"hit_count": 40, "last_hit": None, "relevance_feedback": 0.0},
    "memory": {"hit_count": 30, "last_hit": None, "relevance_feedback": 0.0},
    "init_doc": {"hit_count": 20, "last_hit": None, "relevance_feedback": 0.0},
    "src/app.py": {"hit_count": 15, "last_hit": None, "relevance_feedback": 0.0},
    "src/app.py::create_app": {"hit_count": 3, "last_hit": None, "relevance_feedback": 0.0},
}


def test_is_symbol_key():
    from data.graph.graph_utils import is_symbol_key
    assert is_symbol_key("src/app.py::create_app")
    for key in ("ast", "memory", "src/app.py", "::x", "a.py::", "", None):
        assert not is_symbol_key(key)


def test_hot_symbols_skip_old_labels_in_an_existing_file(tracker):
    tracker.data["symbol_weights"] = dict(LEGACY)
    assert [h["symbol_id"] for h in tracker.get_hot_symbols(top_k=10)] == ["src/app.py::create_app"]


def test_query_enhancer_and_session_brief_skip_old_labels(tracker, monkeypatch):
    from intelligence.retrieval.query_enhancer import _get_hot_symbols
    assert [node for _name, node in _get_hot_symbols(dict(LEGACY))] == ["src/app.py::create_app"]

    from data.graph import behaviour_tracker
    from interface.tools import prime_session
    tracker.data["symbol_weights"] = dict(LEGACY)
    monkeypatch.setattr(behaviour_tracker, "BehaviourTracker", lambda *a, **k: tracker)
    brief = prime_session.prime_session()
    assert [s["path"] for s in brief.get("queried_symbols", [])] == ["src/app.py::create_app"]
