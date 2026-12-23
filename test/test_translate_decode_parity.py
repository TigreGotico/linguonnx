"""Token-for-token outputs of the decode loop on a deterministic numpy model.

The fake decoder has a self-attention and a cross-attention cache entry and an
``encoder_hidden_states`` input on the with-past graph. Its logits depend on
every one of them, so a cache row that goes to the wrong beam, or a hidden
state of the wrong batch size, changes the tokens or raises.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from linguonnx.limits import DecodeError, OutputTruncatedError
from linguonnx.translate.decode import GenerationConfig, Seq2SeqDecoder

VOCAB, PAD, EOS, START = 12, 0, 1, 2
TABLE = np.random.default_rng(7).normal(0.0, 2.0, (997, VOCAB)).astype(np.float32)
TABLE[:, EOS] += 0.8


def _io(*names):
    return [SimpleNamespace(name=name) for name in names]


def _logits(self_key, cross_key, hidden):
    weights = 31.0 ** np.arange(self_key.shape[2])
    state = (self_key[:, 0, :] * weights).sum(axis=1) + 7 * cross_key[:, 0, 0] \
        + 3 * hidden[:, :, 0].sum(axis=1)
    return TABLE[(state.astype(np.int64) % len(TABLE))][:, None, :]


class _Encoder:
    get_inputs = staticmethod(lambda: _io("input_ids", "attention_mask"))
    get_outputs = staticmethod(lambda: _io("last_hidden_state"))

    def run(self, names, feeds):
        return [feeds["input_ids"].astype(np.float32)[:, :, None]]


class _Decoder:
    get_inputs = staticmethod(lambda: _io(
        "input_ids", "encoder_hidden_states", "encoder_attention_mask"))
    get_outputs = staticmethod(lambda: _io(
        "logits", "present.0.decoder.key", "present.0.decoder.value",
        "present.0.encoder.key", "present.0.encoder.value"))

    def run(self, names, feeds):
        hidden = feeds["encoder_hidden_states"]
        self_key = feeds["input_ids"].astype(np.float32)[:, None, :]
        cross = hidden.sum(axis=(1, 2)).reshape(-1, 1, 1) % 13
        return [_logits(self_key, cross, hidden), self_key, self_key, cross, cross]


class _DecoderPast:
    get_inputs = staticmethod(lambda: _io(
        "input_ids", "encoder_attention_mask", "encoder_hidden_states",
        "past_key_values.0.decoder.key", "past_key_values.0.decoder.value",
        "past_key_values.0.encoder.key", "past_key_values.0.encoder.value"))
    get_outputs = staticmethod(lambda: _io(
        "logits", "present.0.decoder.key", "present.0.decoder.value"))

    def run(self, names, feeds):
        ids, hidden = feeds["input_ids"], feeds["encoder_hidden_states"]
        assert hidden.shape[0] == ids.shape[0] == feeds["encoder_attention_mask"].shape[0]
        cur = ids.astype(np.float32)[:, None, :]
        self_key = np.concatenate([feeds["past_key_values.0.decoder.key"], cur], axis=2)
        return [_logits(self_key, feeds["past_key_values.0.encoder.key"], hidden),
                self_key, self_key]


def _decode(input_ids, **config):
    decoder = Seq2SeqDecoder(_Encoder(), _Decoder(), _DecoderPast(),
                             eos_id=EOS, pad_id=PAD, decoder_start_id=START)
    try:
        return decoder.generate(input_ids, config=GenerationConfig(**config))
    except OutputTruncatedError as err:
        return ["truncated"] + err.tokens
    except DecodeError:
        return "failed"


INPUTS = [np.random.default_rng(seed).integers(3, VOCAB, 3 + seed % 5).tolist()
          for seed in range(20)]

#: Recorded from the decode loop; keyed by (num_beams, no_repeat_ngram_size).
EXPECTED = {(1, 0): [['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 2, 11, 11, 5, 2, 4, 7, 2, 5, 11],
          ['truncated', 10, 2, 11, 5, 0, 0, 0, 0, 0, 0], [9, 3, 3, 5, 6], [11, 7, 4, 4],
          [10, 11], ['truncated', 6, 0, 0, 0, 0, 0, 0, 0, 0, 0], [4, 7, 9, 3, 2, 4, 10],
          'failed', ['truncated', 6, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0], 'failed', 'failed',
          [10, 6, 5, 2, 3, 7], ['truncated', 10, 2, 11, 5, 0, 0, 0, 0, 0, 0],
          ['truncated', 11, 5, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 3, 6, 5, 9, 8, 7, 9, 11, 8, 2],
          ['truncated', 10, 4, 3, 5, 5, 6, 7, 7, 11, 7], [4]],
 (1, 2): [[9, 0, 0, 8, 7, 2], ['truncated', 2, 11, 11, 5, 2, 4, 7, 2, 5, 11],
          ['truncated', 10, 2, 11, 5, 0, 0, 5, 5, 9, 10], [9, 3, 3, 5, 6],
          [11, 7, 4, 4], [10, 11], ['truncated', 6, 0, 0, 7, 11, 10, 2, 3, 7, 7],
          [4, 7, 9, 3, 2, 4, 10], 'failed', [6, 0, 0, 6], [9, 0, 0, 8, 7, 2],
          [9, 0, 0, 8, 7, 2], 'failed', 'failed', [10, 6, 5, 2, 3, 7],
          ['truncated', 10, 2, 11, 5, 0, 0, 5, 5, 9, 10], [11, 5, 0, 0, 11],
          ['truncated', 3, 6, 5, 9, 8, 7, 9, 11, 8, 2],
          ['truncated', 10, 4, 3, 5, 5, 6, 7, 7, 11, 7], [4]],
 (4, 0): [['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 11, 11, 2, 10],
          ['truncated', 10, 2, 11, 10, 3, 10, 8, 6, 11, 7], [9, 3, 3, 5, 6], [11, 9],
          [3, 7, 6], ['truncated', 6, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          [4, 7, 9, 3, 2, 4, 10], [3, 9, 11], [6, 0, 6, 4, 6, 0, 3],
          ['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 9, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          ['truncated', 8, 8, 2, 2, 2, 2, 7, 7, 11, 4], [3, 3, 6, 10, 5, 8, 4, 6],
          [10, 6, 5, 2, 3, 7], ['truncated', 10, 2, 11, 10, 3, 10, 8, 6, 11, 7],
          [11, 5, 11, 8, 10, 3, 3], [3, 6, 5, 9, 11, 11], [6, 5, 3],
          ['truncated', 4, 3, 8, 10, 11, 2, 0, 0, 0, 0]],
 (4, 2): [[9, 0, 0, 8, 7, 2], [2, 11, 11, 2, 10],
          ['truncated', 10, 2, 11, 10, 3, 10, 8, 6, 11, 7], [9, 3, 3, 5, 6], [11, 9],
          [3, 7, 6], [6, 0, 0, 7, 11, 10, 2, 8, 6], [4, 7, 9, 3, 2, 4, 10], [3, 9, 11],
          [6, 0, 6, 4, 6, 3, 8, 9, 10], [9, 0, 0, 8, 7, 2], [9, 0, 0, 8, 7, 2],
          [8, 8, 2, 10, 11, 11, 5], [3, 3, 6, 10, 5, 8, 4, 6], [10, 6, 5, 2, 3, 7],
          ['truncated', 10, 2, 11, 10, 3, 10, 8, 6, 11, 7], [11, 5, 11, 8, 10, 3, 3],
          [3, 6, 5, 9, 11, 11], [6, 5, 3], [4]]}


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_decode_matches_the_recorded_tokens(case):
    beams, ngram = case
    got = [_decode(ids, num_beams=beams, max_new_tokens=10,
                   no_repeat_ngram_size=ngram) for ids in INPUTS]
    assert got == EXPECTED[case]
