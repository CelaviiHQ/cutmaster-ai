"""Real-model checks of the visual index (EmbeddingGemma 2 and SigLIP 2), gated.

Run with ``CUTMASTER_REAL_MODELS=1``. The first run downloads about 1.5 GB for EmbeddingGemma 2 (and
0.75 GB for SigLIP 2 base) into the Hugging Face cache (or ``CUTMASTER_MODEL_CACHE``); never in CI.
Only synthetic pictures made here (shapes and a page of text), no third-party media.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from cutmaster_ai.utils import visual_index as vi

pytestmark = pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1", reason="set CUTMASTER_REAL_MODELS=1"
)

QUERIES = ["a red circle", "a blue square", "a green triangle", "a page of black text"]


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    from PIL import Image, ImageDraw

    d = tmp_path_factory.mktemp("shapes")

    def make(name, draw):
        im = Image.new("RGB", (320, 240), "white")
        draw(ImageDraw.Draw(im))
        path = d / name
        im.save(path)
        return str(path)

    return [
        make("circle.jpg", lambda dr: dr.ellipse((80, 40, 240, 200), fill="red")),
        make("square.jpg", lambda dr: dr.rectangle((80, 40, 240, 200), fill="blue")),
        make(
            "triangle.jpg", lambda dr: dr.polygon([(160, 30), (60, 210), (260, 210)], fill="green")
        ),
        make(
            "text.jpg",
            lambda dr: [
                dr.text(
                    (20, 20 + 14 * i), "The quick brown fox jumps over the lazy dog", fill="black"
                )
                for i in range(12)
            ],
        ),
    ]


def _device():
    return vi.pick_device("auto")


@pytest.mark.parametrize("model", ["base", "gemma"])
def test_each_query_ranks_its_own_picture_first(model, pictures):
    emb = vi.load_embedder(model, _device())
    try:
        t0 = time.monotonic()
        images = emb.embed_images(pictures)
        ms = 1000 * (time.monotonic() - t0) / len(pictures)
        sims = emb.embed_text(QUERIES) @ images.T
    finally:
        emb.close()
    print(f"\n{model}: {ms:.0f} ms per picture on {_device()} (first call, includes warm-up)")
    assert sims.argmax(axis=1).tolist() == [0, 1, 2, 3]
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-4)


def test_batched_gemma_embeddings_equal_unbatched(pictures):
    emb = vi.load_embedder("gemma", _device())
    try:
        batched = emb.embed_images(pictures)
        single = np.concatenate([emb.embed_images([p]) for p in pictures])
    finally:
        emb.close()
    assert np.all((batched * single).sum(axis=1) > 1 - 1e-3)


def test_a_text_only_gemma_gives_the_same_query_vectors_as_the_full_model():
    full = vi.load_embedder("gemma", _device())
    text = vi.load_embedder("gemma", _device(), text_only=True)
    try:
        a, b = full.embed_text(QUERIES), text.embed_text(QUERIES)
    finally:
        full.close()
        text.close()
    assert np.all((a * b).sum(axis=1) > 0.9999)


def test_the_pinned_revisions_load():
    """The registry pins resolve to real commits: a load with ``revision=`` would fail otherwise."""
    for repo in ("google/siglip2-base-patch16-224", "google/embeddinggemma-2"):
        emb = vi.load_embedder(repo, "cpu")
        emb.close()
