import pytest
from kb.chunker import chunk_note
from kb.vault import parse_note, resolve_note_path


def test_parse_properties_and_links(vault):
    note = parse_note(vault, vault / "Токенізація та евристики/BPE-токенізація.md")
    assert "bpe" in note.tags and "токенізація" in note.tags
    assert "Byte Pair Encoding" in note.aliases
    assert "Web Worker" in note.links
    assert "source" in note.properties


def test_resolve_rejects_path_outside_vault(vault):
    with pytest.raises(ValueError):
        resolve_note_path(vault, "../../etc/passwd")
    with pytest.raises(ValueError):
        resolve_note_path(vault, "/etc/hosts")


def test_chunk_note_splits_by_headings(vault):
    note = parse_note(vault, vault / "Токенізація та евристики/BPE-токенізація.md")
    chunks = chunk_note(note, max_chars=1200)
    assert len(chunks) >= 3
    headings = [c.heading for c in chunks]
    assert any("Принцип роботи та словники моделей" in h for h in headings)
    assert all(c.id.startswith(f"{note.path}::") for c in chunks)
