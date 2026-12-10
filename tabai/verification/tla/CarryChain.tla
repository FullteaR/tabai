---- MODULE CarryChain ----
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS G, R, L, UseTicket, BumpEpoch, FixOnlyPropagate

Blocks == 0..G-1
States == {0, 1, 2}

VARIABLES ticket, status, epoch, input, pc, id, look, acc, launched
vars == <<ticket, status, epoch, input, pc, id, look, acc, launched>>

Running == {"ticket", "reset", "publish", "look", "fix"}
Resident == {b \in Blocks : pc[b] \in Running}

SeqCarry(in, k) ==
    LET gen == {j \in 0..k-1 : in[j] # 1}
    IN IF gen = {} THEN 0 ELSE in[CHOOSE j \in gen : \A i \in gen : i <= j]

Cleared == [k \in Blocks |-> [epoch |-> 0, st |-> 0]]

Init ==
    /\ ticket = 0
    /\ status = Cleared
    /\ epoch = 0
    /\ input = [k \in Blocks |-> 0]
    /\ pc = [b \in Blocks |-> "done"]
    /\ id = [b \in Blocks |-> 0]
    /\ look = [b \in Blocks |-> 0]
    /\ acc = [b \in Blocks |-> 0]
    /\ launched = 0

LaunchAt(e) ==
    /\ launched < L
    /\ \A b \in Blocks : pc[b] = "done"
    /\ epoch' = e
    /\ launched' = launched + 1
    /\ input' \in [Blocks -> States]
    /\ status' \in {status, Cleared}
    /\ pc' = [b \in Blocks |-> "waiting"]
    /\ UNCHANGED <<ticket, id, look, acc>>

Launch == LaunchAt(IF BumpEpoch THEN epoch + 1 ELSE epoch)

Start(b) ==
    /\ pc[b] = "waiting"
    /\ Cardinality(Resident) < R
    /\ pc' = [pc EXCEPT ![b] = "ticket"]
    /\ UNCHANGED <<ticket, status, epoch, input, id, look, acc, launched>>

TakeBlock(b) ==
    /\ pc[b] = "ticket"
    /\ id' = [id EXCEPT ![b] = IF UseTicket THEN ticket ELSE b]
    /\ ticket' = IF UseTicket THEN ticket + 1 ELSE ticket
    /\ pc' = [pc EXCEPT ![b] = IF UseTicket /\ ticket = G - 1 THEN "reset" ELSE "publish"]
    /\ UNCHANGED <<status, epoch, input, look, acc, launched>>

ResetTicket(b) ==
    /\ pc[b] = "reset"
    /\ ticket' = 0
    /\ pc' = [pc EXCEPT ![b] = "publish"]
    /\ UNCHANGED <<status, epoch, input, id, look, acc, launched>>

Publish(b) ==
    /\ pc[b] = "publish"
    /\ status' = [status EXCEPT ![id[b]] = [epoch |-> epoch, st |-> input[id[b]]]]
    /\ look' = [look EXCEPT ![b] = id[b] - 1]
    /\ acc' = [acc EXCEPT ![b] = 1]
    /\ pc' = [pc EXCEPT ![b] = "look"]
    /\ UNCHANGED <<ticket, epoch, input, id, launched>>

LookBack(b) ==
    /\ pc[b] = "look"
    /\ IF acc[b] = 1 /\ look[b] >= 0
       THEN /\ status[look[b]].epoch = epoch
            /\ acc' = [acc EXCEPT ![b] = status[look[b]].st]
            /\ look' = [look EXCEPT ![b] = look[b] - 1]
            /\ UNCHANGED pc
       ELSE /\ acc' = [acc EXCEPT ![b] = IF acc[b] = 1 THEN 0 ELSE acc[b]]
            /\ pc' = [pc EXCEPT ![b] = "fix"]
            /\ UNCHANGED look
    /\ UNCHANGED <<ticket, status, epoch, input, id, launched>>

Fix(b) ==
    /\ pc[b] = "fix"
    /\ status' = IF input[id[b]] = 1 \/ ~FixOnlyPropagate
                 THEN [status EXCEPT ![id[b]] = [epoch |-> epoch, st |-> acc[b]]]
                 ELSE status
    /\ pc' = [pc EXCEPT ![b] = "done"]
    /\ UNCHANGED <<ticket, epoch, input, id, look, acc, launched>>

Block(b) == Start(b) \/ TakeBlock(b) \/ ResetTicket(b) \/ Publish(b) \/ LookBack(b) \/ Fix(b)

Finished == launched = L /\ \A b \in Blocks : pc[b] = "done"

Next == Launch \/ (\E b \in Blocks : Block(b)) \/ (Finished /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars /\ WF_vars(Launch) /\ \A b \in Blocks : WF_vars(Block(b))

TypeOK ==
    /\ ticket \in 0..G
    /\ \A b \in Blocks : pc[b] \in Running \cup {"waiting", "done"}
    /\ \A b \in Blocks : pc[b] \in {"publish", "look", "fix"} => id[b] \in Blocks

CarryCorrect ==
    \A b \in Blocks : launched > 0 /\ pc[b] = "done" => acc[b] = SeqCarry(input, id[b])

TicketsDistinct ==
    \A b1, b2 \in Blocks :
        b1 # b2 /\ launched > 0 /\ pc[b1] \notin {"waiting", "ticket"}
                /\ pc[b2] \notin {"waiting", "ticket"} => id[b1] # id[b2]

TicketReturnsToZero == (\A b \in Blocks : pc[b] = "done") => ticket = 0

Termination == <>Finished
====
