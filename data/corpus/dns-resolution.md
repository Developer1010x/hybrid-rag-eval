# DNS Resolution

The Domain Name System translates human-readable names such as example.org into IP addresses. It is a hierarchical, distributed database, and almost every network connection begins with a DNS lookup.

## The Resolution Path

An application asks a stub resolver on the local machine, which forwards the query to a recursive resolver, usually run by an internet provider, a company network or a public service. If the recursive resolver has no cached answer, it starts at the root name servers, which refer it to the servers for the top-level domain such as .org. Those servers refer it in turn to the authoritative name servers for the domain itself, which return the final answer. The recursive resolver then returns the answer to the client.

## Record Types

An A record maps a name to an IPv4 address and an AAAA record maps it to an IPv6 address. A CNAME record makes one name an alias of another; a CNAME cannot coexist with other records at the same name, which is why it cannot be placed at the zone apex. MX records name the mail servers for a domain, TXT records hold arbitrary text used for things like domain ownership verification, and NS records delegate a zone to name servers.

## Caching and TTL

Every record carries a time to live, or TTL, in seconds. Resolvers cache answers until the TTL expires, which reduces load and latency but means changes propagate slowly. Before a planned migration, operators commonly lower the TTL well in advance so that clients pick up the new address quickly. Failed lookups are cached too, which is known as negative caching.

## Security

Classic DNS has no authentication, which makes cache poisoning attacks possible, where a forged response is inserted into a resolver's cache. DNSSEC adds digital signatures to records so resolvers can verify that answers are authentic. DNS over HTTPS and DNS over TLS encrypt queries between the client and the resolver, which protects privacy but does not by itself authenticate the data.
