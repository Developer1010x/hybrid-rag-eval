# Kubernetes Scheduling

The Kubernetes scheduler is the control plane component that decides which node each newly created pod should run on. It watches for pods that have no node assigned and, for each one, selects a node and writes the binding back to the API server. The kubelet on that node then starts the containers.

## Filtering and Scoring

Scheduling happens in two main phases. In the filtering phase, the scheduler removes nodes that cannot run the pod at all: for example, nodes without enough unreserved CPU or memory to satisfy the pod's resource requests, nodes whose taints the pod does not tolerate, or nodes that fail a required node affinity rule. In the scoring phase, each remaining node receives a score from a set of plugins, and the pod is bound to the highest scoring node. Ties are broken randomly.

Scheduling decisions are based on resource requests, not on actual usage. A node can be heavily loaded in practice and still be considered free if the pods on it requested little.

## Taints, Tolerations and Affinity

A taint on a node repels pods. Only pods with a matching toleration may be scheduled there, which is commonly used to reserve GPU nodes or to keep ordinary workloads off control plane nodes. Node affinity works in the opposite direction: it attracts a pod to nodes with particular labels. Pod affinity and anti-affinity express rules relative to other pods, such as spreading replicas of the same service across different availability zones.

## Priority and Preemption

Pods can be assigned a PriorityClass. When a high priority pod cannot be placed, the scheduler may preempt, meaning it evicts lower priority pods from a node to make room. Preempted pods receive a graceful termination period. Preemption ensures that critical workloads are placed even when the cluster is full, but it can cause unexpected disruption to batch jobs if priorities are not planned carefully.
