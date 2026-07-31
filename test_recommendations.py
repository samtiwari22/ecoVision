"""
test_recommendations.py
========================
EcoVision AI - Smart Waste Classification & Recycling Assistant

Lightweight sanity checks for the recycling knowledge base and PDF report
generator in `recommendations.py`. These tests intentionally avoid importing
TensorFlow (see `utils.py`), so they can run quickly in any environment —
including CI pipelines — without needing the full deep learning stack or a
trained model.

Run with:
    python -m pytest test_recommendations.py -v
    (or simply: python test_recommendations.py)
"""

from __future__ import annotations

import os
import unittest

from PIL import Image

from recommendations import (
    RECYCLING_KNOWLEDGE_BASE,
    get_recommendation,
    generate_pdf_report,
)


class TestRecyclingKnowledgeBase(unittest.TestCase):
    """Validates the structure and completeness of the recycling knowledge base."""

    EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    REQUIRED_KEYS = [
        "display_name",
        "recyclable",
        "bin",
        "decomposition_time",
        "preparation",
        "recycling_process",
        "recycled_products",
        "environmental_impact",
        "sustainability_tips",
    ]

    def test_all_expected_classes_present(self) -> None:
        for class_name in self.EXPECTED_CLASSES:
            self.assertIn(class_name, RECYCLING_KNOWLEDGE_BASE)

    def test_every_entry_has_required_keys(self) -> None:
        for class_name, entry in RECYCLING_KNOWLEDGE_BASE.items():
            for key in self.REQUIRED_KEYS:
                self.assertIn(key, entry, f"Missing key '{key}' for class '{class_name}'")

    def test_preparation_and_products_are_non_empty_lists(self) -> None:
        for class_name, entry in RECYCLING_KNOWLEDGE_BASE.items():
            self.assertIsInstance(entry["preparation"], list)
            self.assertGreater(len(entry["preparation"]), 0)
            self.assertIsInstance(entry["recycled_products"], list)
            self.assertGreater(len(entry["recycled_products"]), 0)

    def test_get_recommendation_case_insensitive(self) -> None:
        lower = get_recommendation("plastic")
        upper = get_recommendation("PLASTIC")
        mixed = get_recommendation("PlAsTiC")
        self.assertEqual(lower, upper)
        self.assertEqual(lower, mixed)

    def test_get_recommendation_unknown_class_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_recommendation("banana_peel")

    def test_trash_is_marked_non_recyclable(self) -> None:
        self.assertFalse(RECYCLING_KNOWLEDGE_BASE["trash"]["recyclable"])

    def test_all_other_classes_marked_recyclable(self) -> None:
        for class_name in ["cardboard", "glass", "metal", "paper", "plastic"]:
            self.assertTrue(RECYCLING_KNOWLEDGE_BASE[class_name]["recyclable"])


class TestPdfReportGeneration(unittest.TestCase):
    """Validates that PDF reports are generated correctly end-to-end."""

    def setUp(self) -> None:
        self.dummy_image = Image.new("RGB", (224, 224), color=(100, 160, 100))
        self.generated_paths: list[str] = []

    def tearDown(self) -> None:
        for path in self.generated_paths:
            if os.path.exists(path):
                os.remove(path)

    def test_pdf_is_created_and_non_empty(self) -> None:
        path = generate_pdf_report(self.dummy_image, "plastic", 87.65)
        self.generated_paths.append(path)
        self.assertTrue(os.path.exists(path))
        self.assertGreater(os.path.getsize(path), 0)

    def test_pdf_generation_for_every_class(self) -> None:
        for class_name in RECYCLING_KNOWLEDGE_BASE:
            path = generate_pdf_report(self.dummy_image, class_name, 75.0)
            self.generated_paths.append(path)
            self.assertTrue(os.path.exists(path))

    def test_invalid_class_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_pdf_report(self.dummy_image, "not_a_real_class", 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
