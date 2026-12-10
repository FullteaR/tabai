---- MODULE GpuStreams ----
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS Prog, StreamSet

None == [k |-> "none", s |-> "", e |-> "", op |-> "", r |-> {}, w |-> {}]

VARIABLES pc, q, running, fired
vars == <<pc, q, running, fired>>

Init ==
    /\ pc = 1
    /\ q = [s \in StreamSet |-> <<>>]
    /\ running = [s \in StreamSet |-> None]
    /\ fired = {}

Idle(s) == q[s] = <<>> /\ running[s] = None

Host ==
    /\ pc <= Len(Prog)
    /\ LET i == Prog[pc] IN
         CASE i.k \in {"enq", "record"} -> q' = [q EXCEPT ![i.s] = Append(@, i)] /\ UNCHANGED fired
           [] i.k = "sync" -> Idle(i.s) /\ UNCHANGED <<q, fired>>
           [] i.k = "wait" -> i.e \in fired /\ UNCHANGED <<q, fired>>
    /\ pc' = pc + 1
    /\ UNCHANGED running

Begin(s) ==
    /\ running[s] = None
    /\ q[s] # <<>>
    /\ LET h == Head(q[s]) IN
         IF h.k = "record"
         THEN fired' = fired \cup {h.e} /\ UNCHANGED running
         ELSE running' = [running EXCEPT ![s] = h] /\ UNCHANGED fired
    /\ q' = [q EXCEPT ![s] = Tail(@)]
    /\ UNCHANGED pc

Finish(s) ==
    /\ running[s] # None
    /\ running' = [running EXCEPT ![s] = None]
    /\ UNCHANGED <<pc, q, fired>>

Done == pc > Len(Prog) /\ \A s \in StreamSet : Idle(s)

Next == Host \/ (\E s \in StreamSet : Begin(s) \/ Finish(s)) \/ (Done /\ UNCHANGED vars)

Overlap(x, y) == x[1] = y[1] /\ x[2] < y[3] /\ y[2] < x[3]

Conflict(x, y) ==
    \/ \E a \in x.w, b \in y.r \cup y.w : Overlap(a, b)
    \/ \E a \in y.w, b \in x.r : Overlap(a, b)

NoRace == \A s1, s2 \in StreamSet : s1 # s2 => ~Conflict(running[s1], running[s2])

Busy == {<<s, running[s].op>> : s \in {t \in StreamSet : running[t] # None}}
====
