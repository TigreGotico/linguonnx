"""Session options of the translation-model sessions: thread count and
graph optimisation level."""

from unittest.mock import patch

import re
import onnxruntime as ort
import pytest

from linguonnx.translate import models
from linguonnx.translate.models import THREADS_ENV_VAR, resolve_threads


def _options(threads=None):
    with patch.object(models, "make_session") as make:
        models._session("model.onnx", threads=threads)
    return make.call_args.kwargs["sess_options"]


def test_keyword_sets_intra_op_threads(monkeypatch):
    monkeypatch.delenv("LINGUONNX_THREADS", raising=False)
    assert _options(threads=3).intra_op_num_threads == 3


def test_env_var_is_the_default(monkeypatch):
    monkeypatch.setenv("LINGUONNX_THREADS", "2")
    assert _options().intra_op_num_threads == 2


def test_keyword_beats_env_var(monkeypatch):
    monkeypatch.setenv("LINGUONNX_THREADS", "2")
    assert _options(threads=1).intra_op_num_threads == 1


def test_unset_keeps_onnxruntime_default(monkeypatch):
    monkeypatch.delenv("LINGUONNX_THREADS", raising=False)
    assert _options().intra_op_num_threads == 0


def test_graph_optimisation_is_enable_all(monkeypatch):
    monkeypatch.delenv("LINGUONNX_THREADS", raising=False)
    assert _options().graph_optimization_level == \
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def test_negative_threads_rejected():
    with pytest.raises(ValueError):
        models.resolve_threads(-1)


def test_load_translator_passes_threads_to_model(monkeypatch):
    from linguonnx import load_translator
    tr = load_translator(model="opus-mt-pt-en-int8", threads=2)
    with patch("linguonnx.translate.TranslationModel") as model_cls:
        tr.model("opus-mt-pt-en-int8")
    assert model_cls.call_args.kwargs["threads"] == 2


@pytest.mark.parametrize("raw, expected", [("", None), ("   ", None), ("0", 0), (" 3 ", 3)])
def test_env_var_values(monkeypatch, raw, expected):
    monkeypatch.setenv(THREADS_ENV_VAR, raw)
    assert resolve_threads() == expected


@pytest.mark.parametrize("raw", ["abc", "1.5", "-1", "+2", "²", "١٢"])
def test_invalid_env_var_names_the_variable(monkeypatch, raw):
    monkeypatch.setenv(THREADS_ENV_VAR, raw)
    with pytest.raises(ValueError, match=f"{THREADS_ENV_VAR}.*{re.escape(raw)}"):
        resolve_threads()
