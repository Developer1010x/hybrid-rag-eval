# Garbage Collection

Garbage collection is automatic memory management: the runtime finds memory that the program can no longer reach and reclaims it. It removes whole classes of bugs, such as use-after-free and double free, at the cost of runtime overhead and pauses.

## Reference Counting

In reference counting, every object stores the number of references pointing to it. When the count drops to zero, the object is freed immediately. Reclamation is prompt and predictable, but every pointer update costs extra work, and simple reference counting cannot reclaim cycles, for example two objects that refer to each other. CPython uses reference counting as its primary mechanism and adds a separate cycle detector to clean up such cycles.

## Tracing Collectors

Tracing collectors start from the roots, such as global variables and the stacks of running threads, and follow pointers to mark every reachable object. In mark-sweep collection, unmarked objects are then swept onto a free list. Mark-compact collectors additionally slide live objects together to eliminate fragmentation, while copying collectors evacuate live objects into a fresh region.

## Generational Collection

The generational hypothesis observes that most objects die young. Generational collectors therefore allocate new objects in a young generation that is collected frequently and cheaply, and promote objects that survive several collections to an old generation that is collected rarely. A write barrier records pointers from old objects to young ones so that a young collection does not need to scan the entire old generation.

## Pause Times

A stop-the-world collector halts all application threads while it works. Concurrent collectors such as Go's collector or Java's ZGC perform most marking while the application keeps running, keeping pauses short, often below a millisecond, in exchange for extra CPU use and memory headroom.
