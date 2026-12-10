---- MODULE CarryLaunches ----
EXTENDS CarryChain

CONSTANT Trace

VARIABLE ti

TraceInit == Init /\ ti = 1

TraceLaunch ==
    /\ ti <= Len(Trace)
    /\ Trace[ti].blocks <= Trace[ti].slots
    /\ LaunchAt(Trace[ti].epoch)
    /\ Trace[ti].status \in {"kept", "cleared"}
    /\ Trace[ti].ticket \in {"kept", "cleared"}
    /\ Trace[ti].status = "kept" => status' = status
    /\ Trace[ti].status = "cleared" => status' = Cleared
    /\ ti' = ti + 1

TraceNext == TraceLaunch \/ ((\E b \in Blocks : Block(b)) /\ UNCHANGED ti)

TraceUnfinished == ~(ti > Len(Trace) /\ \A b \in Blocks : pc[b] = "done")
====
