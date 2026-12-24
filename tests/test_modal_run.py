"""Payload of the timed Modal runs (CPU, no Modal calls)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from modal_run import speed_payload  # noqa: E402

from whopays.config import RunConfig  # noqa: E402
from whopays.grids import speed_session  # noqa: E402


def test_each_weight_level_stays_whole_with_draft_on_and_off_adjacent():
    levels = speed_payload(2)
    assert [{j["weight"] for j in level} for level in levels] == [{"fp16"}, {"w4_gptq"}]
    for level in levels:
        assert len(level) == 22
        for a, b in zip(level[::2], level[1::2], strict=True):
            assert (a["lang"], a["kv"]) == (b["lang"], b["kv"]) and a["spec"] != b["spec"]


def test_payload_keeps_run_ids():
    sent = {RunConfig(**j).run_id for level in speed_payload(2) for j in level}
    assert sent == {j.run_id for j in speed_session(2)}
