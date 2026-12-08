# The TLS Handshake

Transport Layer Security protects data in transit by providing confidentiality, integrity and authentication. Before application data flows, the client and server perform a handshake to agree on parameters and derive shared keys.

## TLS 1.3 Handshake Flow

In TLS 1.3 the client sends a ClientHello listing supported cipher suites and including key shares for one or more key exchange groups. The server replies with a ServerHello choosing parameters and providing its own key share. Both sides can now compute the shared secret with ephemeral Diffie-Hellman, so the rest of the handshake, including the server certificate, is encrypted. The full handshake completes in one round trip, compared with two round trips in TLS 1.2.

TLS 1.3 also removed legacy features such as static RSA key exchange, so every connection uses ephemeral keys and has forward secrecy: compromising the server's long-term private key later does not allow past recorded sessions to be decrypted.

## Certificates and the Chain of Trust

The server proves its identity with an X.509 certificate that binds a public key to a domain name. The certificate is signed by an intermediate certificate authority, which is in turn signed by a root certificate authority whose certificate is preinstalled in the client's trust store. The client validates every signature in the chain, checks expiry dates and confirms that the requested hostname matches the certificate. In mutual TLS, the client also presents a certificate, which is common for service-to-service authentication inside a service mesh.

## Session Resumption and 0-RTT

Clients that have connected before can resume a session using a pre-shared key issued in an earlier connection. TLS 1.3 additionally allows 0-RTT early data, where the client sends application data in its very first flight. Early data is vulnerable to replay attacks, so it should only be used for idempotent requests.
