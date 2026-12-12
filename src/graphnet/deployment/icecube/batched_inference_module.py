"""IceCube I3BatchedInferenceModule.

Runs an `I3InferenceModule` on batches of events instead of one event at a
time.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, List, Optional

from torch_geometric.data import Data

from graphnet.deployment.icecube.inference_module import I3InferenceModule
from graphnet.utilities.imports import has_icecube_package

if has_icecube_package() or TYPE_CHECKING:
    from icecube import (
        dataclasses,
        icetray,
    )  # pyright: reportMissingImports=false

    _I3Module: Any = icetray.I3Module
else:
    _I3Module = object


@dataclass
class _BufferedFrame:
    """A frame held back until its batch is written, in arrival order."""

    frame: Any  # I3Frame
    graphs: Optional[List[Optional[Data]]] = None  # None: no inference
    data_repr_time: float = 0.0

    @property
    def n_pulses(self) -> int:
        """Return the largest number of nodes of the event's graphs."""
        assert self.graphs is not None
        return max(
            (data.num_nodes for data in self.graphs if data is not None),
            default=0,
        )


class I3BatchedInferenceModule(_I3Module):
    """I3Module running an `I3InferenceModule` on batches of events.

    Physics frames are held back until a batch is full; the batch is then
    run through each model in one pass, the predictions are written to the
    frames as `InferenceModule` writes them, and all held-back frames are
    pushed in the order they arrived. Frames between the events of a batch
    (e.g. DAQ frames) are held back too, so the frame order is unchanged.

    A batch is full when it has `BatchSize` events, or when the next event
    would make its padded size, n_events * (largest number of pulses + 1),
    exceed `MaxPulses`. Pulses are the nodes of the models' graphs (the
    largest count over the models). No pulses are removed: an event larger
    than `MaxPulses` is run on its own.

    With `record_runtimes` on `InferenceModule`, the runtime map of each
    event also holds `batch_size` and `batch_pulses` (the batch's padded
    size), and `inference_time` is the batch's inference time divided by
    its number of events.
    """

    def __init__(self, context: Any) -> None:
        """Construct `I3BatchedInferenceModule`."""
        if not has_icecube_package():
            raise ImportError(
                "I3BatchedInferenceModule requires the icecube package."
            )
        icetray.I3Module.__init__(self, context)
        self.AddParameter(
            "InferenceModule",
            "The configured I3InferenceModule (or subclass) to run.",
            None,
        )
        self.AddParameter(
            "BatchSize", "Maximum number of events per batch.", 64
        )
        self.AddParameter(
            "MaxPulses",
            "Maximum padded size of a batch, n_events * (largest number of "
            "pulses + 1); None for no limit.",
            None,
        )
        self.AddParameter(
            "SubEventStream",
            "If given, only events of this sub event stream are run.",
            None,
        )
        self.AddParameter(
            "If",
            "Optional function of the frame; only events for which it "
            "returns True are run. Other frames are passed on unchanged, in "
            "order.",
            None,
        )

    def Configure(self) -> None:
        """Configure the module."""
        self._module = self.GetParameter("InferenceModule")
        self._batch_size = self.GetParameter("BatchSize")
        self._max_pulses = self.GetParameter("MaxPulses")
        self._sub_event_stream = self.GetParameter("SubEventStream")
        self._if = self.GetParameter("If")
        assert isinstance(
            self._module, I3InferenceModule
        ), "InferenceModule must be an I3InferenceModule."
        assert self._batch_size >= 1, "BatchSize must be at least 1."
        assert (
            self._max_pulses is None or self._max_pulses > 0
        ), "MaxPulses must be positive."
        assert self._if is None or callable(self._if), "If must be callable."
        self._buffer: List[_BufferedFrame] = []
        self._events: List[_BufferedFrame] = []
        self._longest = 0

    def Process(self) -> None:
        """Hold back the frame, and run the batch once it is full."""
        frame = self.PopFrame()
        if not self._is_event(frame):
            if self._events:
                self._buffer.append(_BufferedFrame(frame))
            else:
                self.PushFrame(frame)
            return

        start = perf_counter()
        event = _BufferedFrame(
            frame=frame, graphs=self._module._prepare(frame)
        )
        event.data_repr_time = perf_counter() - start

        n_pulses = event.n_pulses
        if self._events and not self._fits(
            len(self._events) + 1, max(self._longest, n_pulses)
        ):
            self._run_batch()
        self._buffer.append(event)
        self._events.append(event)
        self._longest = max(self._longest, n_pulses)

        # Full if not even another event of the same size fits
        if len(self._events) >= self._batch_size or not self._fits(
            len(self._events) + 1, self._longest
        ):
            self._run_batch()

    def Finish(self) -> None:
        """Run the last, incomplete batch."""
        self._run_batch()

    def _is_event(self, frame: Any) -> bool:
        """Return True if inference is run on `frame`."""
        if frame.Stop != icetray.I3Frame.Physics:
            return False
        if (
            self._sub_event_stream is not None
            and dataclasses.I3EventHeader.from_frame(frame).sub_event_stream
            != self._sub_event_stream
        ):
            return False
        if self._if is not None and not self._if(frame):
            return False
        return self._module._accepts(frame)

    def _fits(self, n_events: int, longest: int) -> bool:
        """Return True if a batch of this size is within `MaxPulses`."""
        return (
            self._max_pulses is None
            or n_events * (longest + 1) <= self._max_pulses
        )

    def _run_batch(self) -> None:
        """Run the batch, write its predictions and push all held frames."""
        if self._events:
            self._module._set_num_threads()
            start = perf_counter()
            outputs = self._module._infer(
                [event.graphs for event in self._events]  # type: ignore
            )
            inference_time = (perf_counter() - start) / len(self._events)
            batch_pulses = len(self._events) * (self._longest + 1)
            for event, event_outputs in zip(self._events, outputs):
                self._module._write_outputs(
                    event.frame,
                    event_outputs,
                    {
                        "data_repr_time": event.data_repr_time,
                        "inference_time": inference_time,
                        "batch_size": float(len(self._events)),
                        "batch_pulses": float(batch_pulses),
                    },
                )
        for buffered in self._buffer:
            self.PushFrame(buffered.frame)
        self._buffer = []
        self._events = []
        self._longest = 0
