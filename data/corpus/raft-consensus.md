# Raft Consensus

Raft is a consensus algorithm for managing a replicated log across a cluster of servers. It was designed to be easier to understand than Paxos while offering the same safety guarantees. A Raft cluster typically has an odd number of members, such as three or five, so that a majority can always be formed after a minority of failures.

## Leader Election

Every server is in one of three states: follower, candidate, or leader. Followers expect periodic heartbeats from a leader. If a follower hears nothing before its election timeout expires, it increments its current term, becomes a candidate, votes for itself, and asks the other servers for votes. A candidate that collects votes from a majority becomes leader for that term.

Election timeouts are randomized, usually somewhere between 150 and 300 milliseconds, so that two followers rarely time out at the same instant. This randomization is the main tool Raft uses to avoid split votes that would otherwise repeat forever. Each server grants at most one vote per term, which guarantees at most one leader per term.

## Log Replication

The leader accepts commands from clients and appends them to its own log. It then sends AppendEntries messages to the followers. Once an entry is stored on a majority of servers, the leader marks it committed and applies it to its state machine. Followers learn the commit index from later AppendEntries calls and apply the same entries in the same order.

AppendEntries carries the index and term of the entry immediately before the new ones. A follower rejects the request if its own log does not contain a matching entry. The leader then walks backwards until the logs agree and overwrites the conflicting suffix on the follower. This consistency check enforces the Log Matching Property.

## Safety and Membership Changes

A candidate can only win an election if its log is at least as up to date as the logs of a majority of voters. This election restriction ensures that every new leader already holds all committed entries, so committed data is never lost.

Changing the set of servers is dangerous because two different majorities could exist during the transition. Raft handles this with joint consensus, or in many implementations with single-server changes that add or remove one member at a time, so that the old and new configurations always overlap.
