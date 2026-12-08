# Bloom Filters

A Bloom filter is a compact probabilistic data structure that answers the question "is this item in the set?". It can return false positives but never false negatives. If the filter says an item is absent, the item is definitely absent; if it says present, the item is probably present.

## How It Works

A Bloom filter is a bit array of m bits, all initially zero, plus k independent hash functions. To insert an item, the item is hashed with each of the k functions and the k resulting bit positions are set to one. To query, the same k positions are checked: if any bit is zero, the item was never inserted.

Items cannot normally be removed, because clearing a bit might erase evidence of other items that share it. A counting Bloom filter replaces each bit with a small counter so that deletions become possible, at the cost of several times more memory.

## Choosing Parameters

The false positive rate depends on the number of bits m, the number of inserted items n, and the number of hash functions k. The approximate false positive probability is (1 - e^(-kn/m))^k. For a given ratio of bits per item, the best number of hash functions is (m/n) multiplied by the natural log of 2, roughly 0.7 times the bits per item.

As a rule of thumb, about 9.6 bits per element gives a false positive rate near one percent, and each additional 4.8 bits per element cuts the rate by roughly a factor of ten.

## Uses in Real Systems

Log-structured storage engines such as those based on LSM trees keep a Bloom filter per on-disk table, so a lookup can skip tables that certainly do not contain the key. This saves expensive disk reads. Web caches and content delivery networks use them to avoid caching one-hit wonders, and network routers have used them for fast packet classification.
