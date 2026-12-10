from tlc import tla_value


class Footprints:
    def __init__(self, events):
        bounds = {}
        for event in events:
            for space, lo, hi in event.get("r", []) + event.get("w", []):
                bounds.setdefault(space, set()).update((lo, hi))
        self._index = {space: {v: i for i, v in enumerate(sorted(values))}
                       for space, values in bounds.items()}

    def compact(self, footprint):
        space, lo, hi = footprint
        return space, self._index[space][lo], self._index[space][hi]


def coalesce(events):
    # Not one TLA+ step per call: host-adjacent calls on one stream overlap another stream exactly when
    # their merged run does, and separate steps multiply the states.
    merged = []
    for event in events:
        last = merged[-1] if merged else None
        if last and event["k"] == last["k"] == "enq" and event["s"] == last["s"]:
            merged[-1] = dict(last, op=f"{last['op']}+{event['op']}",
                              r=last["r"] + event["r"], w=last["w"] + event["w"])
        else:
            merged.append(event)
    return merged


def program_module(name, events):
    events = coalesce(events)
    footprints = Footprints(events)
    program = []
    for event in events:
        program.append(dict(
            k=event["k"], s=event.get("s", ""), e=event.get("e", ""), op=event.get("op", ""),
            r={footprints.compact(f) for f in event.get("r", [])},
            w={footprints.compact(f) for f in event.get("w", [])}))
    streams = {event["s"] for event in events if "s" in event}
    return (f"---- MODULE {name} ----\nEXTENDS Sequences\nVARIABLES pc, q, running, fired\n"
            f"ProgDef == {tla_value(program)}\nStreamsDef == {tla_value(streams)}\n"
            f"INSTANCE GpuStreams WITH Prog <- ProgDef, StreamSet <- StreamsDef\n"
            f"Alias == [busy |-> Busy]\n====\n")


CONFIG = "INIT Init\nNEXT Next\nINVARIANT NoRace\nALIAS Alias\n"
