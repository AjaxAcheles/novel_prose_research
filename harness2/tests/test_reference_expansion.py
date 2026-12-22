import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import reference_expansion as expansion
from scripts import stylometrics


def book_text(prefix, n=20000):
    """Unique book-length fixture, intentionally synthetic and never a real reference."""
    return "\n\n".join(
        " ".join(f"{prefix}{i}" for i in range(start, min(start + 100, n))) + "."
        for start in range(0, n, 100)
    )


def metadata(book, author=None, role="reference_pool", remote=True, genre="romance"):
    return {
        "book_id": book, "title": f"Title {book}", "author": author or book,
        "split": role, "genre": genre, "publication_year": 2022, "language": "en", "edition": "first",
        "rights": "Synthetic fixture", "source": "test fixture", "provenance": "test",
        "quality_review": "synthetic fixture reviewed for boundaries only",
        "permissions": {**dict.fromkeys(expansion.PERMISSIONS, True), "remote_prompt": remote},
    }


class ReferenceExpansionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = Path(self.tmp.name) / "registry.json"
        self.patch = patch.object(expansion, "_frozen_books", return_value=[])
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_registration_roles_permissions_and_identity(self):
        first = expansion.reference_identity(registry_path=self.registry)
        book = expansion.register_book(metadata("local", remote=False), book_text("local"), self.registry)
        self.assertNotEqual(first, expansion.reference_identity(registry_path=self.registry))
        self.assertEqual(book, expansion.register_book(metadata("local", remote=False),
                                                       book_text("local"), self.registry))
        expansion.register_book(metadata("remote"), book_text("remote"), self.registry)
        expansion.register_book(metadata("verify", role="verification"), book_text("verify"), self.registry)
        expansion.register_book(metadata("test", role="test"), book_text("test"), self.registry)
        sources, profiles = expansion.reference_material(registry_path=self.registry)
        self.assertEqual(set(sources), {"remote"})
        self.assertEqual([row["book"] for row in profiles], ["remote"])
        self.assertEqual(len(expansion.reference_books(registry_path=self.registry)), 2)
        passages = expansion.verification_passages(self.registry)
        self.assertEqual({row["author_id"] for row in passages}, {"verify"})
        self.assertEqual(len(passages), 7)
        for row in passages:
            self.assertGreaterEqual(len(expansion.words(row["context_before"])), 1000)
            self.assertGreaterEqual(len(expansion.words(row["context_after"])), 1000)
            self.assertGreaterEqual(len(expansion.words(row["original"])), 750)
        info = expansion.coverage(self.registry)
        self.assertEqual(info["added_books"], 4)
        self.assertEqual(info["expanded_proposer_books"], 1)
        self.assertEqual(info["added_by_role"]["test"], 1)
        self.assertEqual(info["research_collection_books"], 4)
        self.assertEqual(info["learning_books"], 2)
        self.assertEqual(info["local_only_learning_books"], 1)
        self.assertEqual(info["verification_authors"], 1)
        statistics = stylometrics.reference_statistics(self.registry)
        self.assertEqual(statistics["romance"]["book_count"], 2)
        self.assertIn("sentence_burstiness", statistics["romance"]["observed_intervals"])
        self.assertNotIn("exemplar", statistics["romance"])

    def test_disjoint_aliases_titles_and_near_duplicate_text(self):
        text = book_text("original")
        expansion.register_book(metadata("first", author="J. Original"), text, self.registry)
        alias = metadata("second", role="verification")
        alias["name_variants"] = ["J Original"]
        with self.assertRaisesRegex(ValueError, "author crosses splits"):
            expansion.register_book(alias, book_text("new"), self.registry)
        same_title = metadata("second")
        same_title["alternate_titles"] = ["The Title First"]
        with self.assertRaisesRegex(ValueError, "alternate edition"):
            expansion.register_book(same_title, book_text("new"), self.registry)
        with self.assertRaisesRegex(ValueError, "overlapping passages"):
            expansion.register_book(metadata("shifted", role="verification"),
                                    book_text("prefix", 500) + "\n\n" + text, self.registry)
        self.assertEqual(len(expansion.read_registry(self.registry)["books"]), 1)

    def test_detects_mutated_text_and_requires_explicit_permissions(self):
        incomplete = metadata("bad", role="verification", remote=False)
        with self.assertRaisesRegex(ValueError, "Missing permissions"):
            expansion.register_book(incomplete, book_text("bad"), self.registry)
        book = expansion.register_book(metadata("good"), book_text("good"), self.registry)
        path = self.registry.parent / book["clean_txt_path"]
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            expansion.reference_material(registry_path=self.registry)

    def test_private_reserved_authors_are_never_learning_or_reader_data(self):
        for role in ("verification", "development", "test"):
            entry = metadata(role, role=role, remote=False)
            entry["permissions"].update(train=False, reader_review=False)
            expansion.register_book(entry, book_text(role), self.registry)
        self.assertEqual(expansion.reference_books(registry_path=self.registry), ())
        self.assertEqual(expansion.verification_passages(self.registry), [])
        info = expansion.coverage(self.registry)
        self.assertEqual(info["private_reserved_books"], 3)
        self.assertEqual(info["verification_authors"], 0)
        with self.assertRaisesRegex(ValueError, "author crosses splits"):
            expansion.register_book(metadata("cross-role", author="test"), book_text("new"), self.registry)

    def test_rotating_profiles_bounded_and_style_explicit(self):
        for i, genre in enumerate(expansion.GENRES):
            book_id = f"book-{i}"
            expansion.register_book(metadata(book_id, genre=genre), book_text(f"genre{i}"), self.registry)
        seen = set()
        for round_index in range(7):
            _, profiles = expansion.reference_material(round_index, registry_path=self.registry)
            self.assertEqual(len(profiles), 6)
            self.assertEqual(len({p["author"] for p in profiles}), 6)
            seen.update(p["book"] for p in profiles)
        self.assertEqual(len(seen), 7)
        result = stylometrics.style_score("A short example.", {"genre": "romance", "era": "modern"},
                                          profile="expanded", registry_path=self.registry)
        self.assertEqual(result["reference_profile"], "expanded")
        self.assertEqual(len(result["reference_book_ids"]), 1)
        self.assertEqual(result["reference_identity"], expansion.reference_identity(registry_path=self.registry))
