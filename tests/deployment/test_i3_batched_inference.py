"""Unit tests for batched inference in icetray (I3BatchedInferenceModule)."""

from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch

icecube = pytest.importorskip("icecube")

from icecube import dataclasses, icetray  # noqa: E402

from graphnet.data.extractors.icecube import (  # noqa: E402
    I3FeatureExtractorIceCube86,
)
from graphnet.deployment.icecube import (  # noqa: E402
    I3BatchedInferenceModule,
    I3InferenceModule,
    I3MultipleModelInferenceModule,
)

from .test_i3_multitask_deployment import (  # noqa: E402
    GCD_FILE,
    I3_FILE,
    MULTITASK_COLUMNS,
    _model,
    _save,
)


class _NoPulsesInThirdEvent(I3FeatureExtractorIceCube86):
    """Extractor returning no pulses for the third physics frame."""

    def __init__(self) -> None:
        super().__init__("SRTInIcePulses")
        self._n_physics = 0

    def __call__(self, frame: Any) -> Dict[str, List[Any]]:
        output = super().__call__(frame)
        self._n_physics += 1
        if self._n_physics == 3:
            return {key: [] for key in output}
        return output


def _run(
    module: Any,
    prefixes: tuple,
    batch_kwargs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Run `module` on the test file, batched if `batch_kwargs` is given.

    Returns, for every frame in the order it leaves the module, its stream
    and the objects whose keys start with one of `prefixes`.
    """
    from icecube.icetray import I3Tray

    frames: List[Dict[str, Any]] = []
    tray = I3Tray()
    tray.AddModule("I3Reader", "reader", FilenameList=[GCD_FILE, I3_FILE])
    if batch_kwargs is None:
        tray.AddModule(module)
    else:
        tray.AddModule(
            I3BatchedInferenceModule, InferenceModule=module, **batch_kwargs
        )

    def record(frame: Any) -> None:
        event = (
            dataclasses.I3EventHeader.from_frame(frame).event_id
            if "I3EventHeader" in frame
            else None
        )
        frames.append(
            {
                "stream": frame.Stop.id,
                "event": event,
                **{
                    k: frame[k] for k in frame.keys() if k.startswith(prefixes)
                },
            }
        )

    tray.Add(
        record,
        Streams=[
            icetray.I3Frame.TrayInfo,
            icetray.I3Frame.Geometry,
            icetray.I3Frame.Calibration,
            icetray.I3Frame.DetectorStatus,
            icetray.I3Frame.DAQ,
            icetray.I3Frame.Physics,
        ],
    )
    tray.Execute()
    tray.Finish()
    return frames


def _values(frame: Dict[str, Any], keys: List[str]) -> np.ndarray:
    return np.array([frame[key].value for key in keys], dtype=float)


@pytest.mark.parametrize("batch_size", [1, 2, 7])
def test_batched_matches_per_event(tmp_path: Any, batch_size: int) -> None:
    """Same frames, in the same order, with the same predictions."""
    torch.manual_seed(0)
    saved = _save(_model(), tmp_path, "nemt")
    kwargs = dict(gcd_file=GCD_FILE, model_name="nemt", **saved)
    keys = [f"nemt_{c}" for c in MULTITASK_COLUMNS + ["reference_time"]]

    plain = _run(
        I3InferenceModule(
            pulsemap_extractor=_NoPulsesInThirdEvent(), **kwargs
        ),
        ("nemt",),
    )
    batched = _run(
        I3InferenceModule(
            pulsemap_extractor=_NoPulsesInThirdEvent(),
            record_runtimes=True,
            **kwargs,
        ),
        ("nemt",),
        {"BatchSize": batch_size},
    )
    assert [(f["stream"], f["event"]) for f in batched] == [
        (f["stream"], f["event"]) for f in plain
    ]
    physics = [
        (p, b)
        for p, b in zip(plain, batched)
        if p["stream"] == icetray.I3Frame.Physics.id
    ]
    assert len(physics) == 5
    for n, (p_frame, b_frame) in enumerate(physics):
        p_values = _values(p_frame, keys)
        b_values = _values(b_frame, keys)
        if n == 2:  # no pulses
            assert np.isnan(p_values).all() and np.isnan(b_values).all()
            continue
        np.testing.assert_allclose(b_values, p_values, rtol=1e-5, atol=1e-5)
        speed = b_frame["nemt_Speed"]
        assert 1 <= speed["batch_size"] <= batch_size
        assert speed["batch_pulses"] > 0


def test_max_pulses(tmp_path: Any) -> None:
    """Batches close before exceeding MaxPulses; oversized events run alone."""
    torch.manual_seed(1)
    saved = _save(_model(single_output=True), tmp_path, "score")
    kwargs = dict(
        key_name="Scores",
        first_column_only=True,
        gcd_file=GCD_FILE,
        model_name=["score"],
        model_config=[saved["model_config"]],
        state_dict=[saved["state_dict"]],
        record_runtimes=True,
    )
    extractor = I3FeatureExtractorIceCube86("SRTInIcePulses")
    unlimited = _run(
        I3MultipleModelInferenceModule(pulsemap_extractor=extractor, **kwargs),
        ("Scores",),
        {"BatchSize": 5},
    )
    events = [
        f for f in unlimited if f["stream"] == icetray.I3Frame.Physics.id
    ]
    assert {f["Scores_Speed"]["batch_size"] for f in events} == {5.0}
    padded = events[0]["Scores_Speed"]["batch_pulses"]

    # one pulse too few for the five events: smaller batches, all in limit
    limited = _run(
        I3MultipleModelInferenceModule(
            pulsemap_extractor=I3FeatureExtractorIceCube86("SRTInIcePulses"),
            **kwargs,
        ),
        ("Scores",),
        {"BatchSize": 5, "MaxPulses": int(padded) - 1},
    )
    limited_events = [
        f for f in limited if f["stream"] == icetray.I3Frame.Physics.id
    ]
    speeds = [f["Scores_Speed"] for f in limited_events]
    assert all(s["batch_size"] < 5 for s in speeds)
    assert all(s["batch_pulses"] <= padded - 1 for s in speeds)

    # a limit below every event: each event runs alone
    alone = _run(
        I3MultipleModelInferenceModule(
            pulsemap_extractor=I3FeatureExtractorIceCube86("SRTInIcePulses"),
            **kwargs,
        ),
        ("Scores",),
        {"BatchSize": 5, "MaxPulses": 1},
    )
    alone_events = [
        f for f in alone if f["stream"] == icetray.I3Frame.Physics.id
    ]
    assert {f["Scores_Speed"]["batch_size"] for f in alone_events} == {1.0}

    for runs in (limited_events, alone_events):
        for frame, reference in zip(runs, events):
            assert np.isclose(
                frame["Scores"]["score"],
                reference["Scores"]["score"],
                rtol=1e-5,
                atol=1e-5,
            )


def test_if_skips_events_in_order(tmp_path: Any) -> None:
    """Events rejected by `If` pass through unchanged, in order."""
    torch.manual_seed(2)
    saved = _save(_model(), tmp_path, "nemt")
    module = I3InferenceModule(
        pulsemap_extractor=I3FeatureExtractorIceCube86("SRTInIcePulses"),
        gcd_file=GCD_FILE,
        model_name="nemt",
        **saved,
    )
    plain = _run(module, ("nemt",))
    event_ids = sorted({f["event"] for f in plain} - {None})
    skip = event_ids[1]
    batched = _run(
        module,
        ("nemt",),
        {
            "BatchSize": 3,
            "If": lambda frame: dataclasses.I3EventHeader.from_frame(
                frame
            ).event_id
            != skip,
        },
    )
    assert [(f["stream"], f["event"]) for f in batched] == [
        (f["stream"], f["event"]) for f in plain
    ]
    for frame in batched:
        if frame["stream"] != icetray.I3Frame.Physics.id:
            continue
        assert ("nemt_PosX" in frame) == (frame["event"] != skip)
