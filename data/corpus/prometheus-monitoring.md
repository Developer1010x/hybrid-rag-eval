# Prometheus Monitoring

Prometheus is an open source monitoring system and time series database. It collects numeric measurements, stores them with labels, and lets operators query and alert on them.

## Pull Model and Service Discovery

Unlike systems where applications push metrics to a central server, Prometheus pulls. It periodically scrapes an HTTP endpoint, conventionally /metrics, on every target. Targets are found through service discovery integrations, for example by asking the Kubernetes API for pods and endpoints. The pull model makes it easy to tell whether a target is down, because a failed scrape is itself recorded in the up metric. Short-lived batch jobs that finish before they can be scraped can push to an intermediary called the Pushgateway.

## Metric Types

Prometheus client libraries offer four core metric types. A counter only goes up, except when it resets to zero on restart; it is used for things like requests served. A gauge can go up and down, such as memory in use or queue length. A histogram counts observations into configurable buckets and also exposes their sum and count, which allows quantiles to be estimated at query time. A summary computes quantiles on the client side, but those quantiles cannot be meaningfully aggregated across instances.

## Cardinality

Every unique combination of metric name and label values is a separate time series. Putting unbounded values such as user IDs, email addresses or full request URLs into labels causes a cardinality explosion that can exhaust the server's memory. Labels should hold values from a small, bounded set.

## PromQL and Alerting

PromQL is the query language. The rate function computes the per-second average increase of a counter over a time window, and correctly handles counter resets. Alerting rules evaluate PromQL expressions, and firing alerts are sent to the Alertmanager, which deduplicates, groups, silences and routes them to receivers like email or chat.
