# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Gabriel Galán Pelayo
"""``name``, Ollama's older spelling of ``model``, in show, pull, push,
create and delete.

Measured on 2026-11-07: Continue's VS Code extension asks ``/api/show`` with
``{"name": ...}`` only, and HFL answered 422 ("model: Field required"), so
Continue never read the model's parameters or template. Ollama still reads
``name`` in those five requests (``api/types.go``: "Deprecated: set the model
name with Model instead"); generate, chat and embed never had it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hfl.api.routes_create import CreateRequest
from hfl.api.routes_delete import DeleteRequest
from hfl.api.routes_pull import PullRequest
from hfl.api.routes_push import PushRequest, _resolve_destination
from hfl.api.routes_show import ShowRequest
from hfl.api.server import app

REQUESTS = [ShowRequest, PullRequest, PushRequest, CreateRequest, DeleteRequest]


@pytest.mark.parametrize("request_class", REQUESTS)
def test_name_alone_names_the_model(request_class):
    assert request_class(name="qwen3-coder").model == "qwen3-coder"


@pytest.mark.parametrize("request_class", REQUESTS)
def test_model_wins_when_both_come(request_class):
    assert request_class(model="phi", name="qwen3-coder").model == "phi"


@pytest.mark.parametrize("request_class", REQUESTS)
def test_neither_is_still_refused(request_class):
    with pytest.raises(ValidationError, match="model is required"):
        request_class()


def test_push_with_name_alone_pushes_that_model_to_that_repo():
    """Ollama's one name is both the local model and where it goes."""
    req = PushRequest(name="ggalancs/coder")
    assert req.model == "ggalancs/coder"
    assert _resolve_destination(req) == "ggalancs/coder"


def test_push_keeps_name_as_the_destination_beside_a_model():
    req = PushRequest(model="coder", name="ggalancs/coder")
    assert (req.model, _resolve_destination(req)) == ("coder", "ggalancs/coder")


def test_show_answers_continue(temp_config, sample_manifest):
    """The request Continue sends, end to end."""
    from hfl.models.registry import ModelRegistry

    ModelRegistry().add(sample_manifest)
    client = TestClient(app)
    by_name = client.post("/api/show", json={"name": sample_manifest.name})
    by_model = client.post("/api/show", json={"model": sample_manifest.name})
    assert by_name.status_code == 200, by_name.text
    assert by_name.json() == by_model.json()
