# TCP Congestion Control

TCP congestion control limits how much unacknowledged data a sender may have in flight so that the network is not overwhelmed. The sender keeps a congestion window, called cwnd, and may transmit no more than the minimum of cwnd and the receiver's advertised window.

## Slow Start

A new connection does not know the available capacity, so it begins with a small congestion window, often ten segments on modern systems. During slow start, the window grows by one segment for each acknowledgement received, which doubles the window every round trip. Despite the name, this is exponential growth. Slow start ends when the window reaches the slow start threshold, ssthresh, or when loss is detected.

## Congestion Avoidance and AIMD

After slow start, the sender enters congestion avoidance and increases cwnd by roughly one segment per round trip time. When loss is detected, the window is cut, typically in half. This pattern is called additive increase, multiplicative decrease, or AIMD. AIMD is what allows many competing flows to converge toward a fair share of a bottleneck link.

Loss is detected either by a retransmission timeout or by three duplicate acknowledgements. Three duplicate ACKs trigger fast retransmit and fast recovery, which resend the missing segment without waiting for the timer and avoid collapsing the window all the way back to one segment.

## Modern Algorithms

CUBIC is the default congestion control algorithm in Linux. It grows the window as a cubic function of the time since the last loss event, which lets it probe for bandwidth quickly on high bandwidth-delay paths while staying stable near the previous maximum.

BBR, developed at Google, takes a different approach. Instead of treating packet loss as the signal of congestion, it builds a model of the path by estimating the bottleneck bandwidth and the minimum round trip time, and paces packets to match that estimate. BBR can achieve much higher throughput on lossy long-distance links where loss is not caused by congestion.
