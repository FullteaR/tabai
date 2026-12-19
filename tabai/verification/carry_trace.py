import fake_cupy
from stream_trace import Footprints
from tlc import tla_value

CHAIN_KERNELS = {"addsub", "columns_to_limbs", "cyclic_columns_to_limbs", "schoolbook_mul"}


class WriterHistory:
    def __init__(self, events):
        self._events = events

    def last_writer(self, footprint, before):
        for event in reversed(self._events[:before]):
            for written in event.get("w", []):
                if written[0] == footprint[0] and written[1] < footprint[2] and footprint[1] < written[2]:
                    return event["op"], written == footprint
        return None, False


def launch_trace():
    history = WriterHistory(fake_cupy.recorder.events)
    trace = []
    for launch in fake_cupy.recorder.launches:
        if launch["kernel"] not in CHAIN_KERNELS:
            continue
        state = {}
        for name in ("status", "ticket"):
            writer, whole = history.last_writer(fake_cupy.footprint(launch["args"][name]), launch["event"])
            state[name] = ("kept" if writer in CHAIN_KERNELS and whole
                           else "cleared" if writer == "zeros" and whole else "other")
        trace.append(dict(epoch=launch["scalars"]["epoch"], blocks=launch["grid"][0],
                          slots=len(launch["args"]["status"]), **state))
    return trace


def launch_module(trace):
    return (f"---- MODULE MC ----\nEXTENDS CarryLaunches\nTraceDef == {tla_value(trace)}\n====\n")


def launch_config(length):
    return (f"CONSTANTS\n G = 2\n R = 2\n L = {length}\n UseTicket = TRUE\n BumpEpoch = TRUE\n"
            f" FixOnlyPropagate = TRUE\n Trace <- TraceDef\n"
            f"INIT TraceInit\nNEXT TraceNext\nINVARIANTS TypeOK CarryCorrect TraceUnfinished\n")
