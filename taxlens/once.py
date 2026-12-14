"""``load_once``: a lazy, process-wide singleton that really loads once.

``functools.lru_cache`` alone doesn't: two threads that call the function before the first call has
returned both run it. For an embedding model that means twice the memory, which a 2 GiB replica
doesn't have, and it is the normal case at startup: the warm-up thread, the first ``/ready`` and
the first request all want the models at the same moment.
"""

import threading
from collections.abc import Callable
from functools import lru_cache, wraps


def load_once[T](load: Callable[[], T]) -> Callable[[], T]:
    """Cache ``load()``; callers that arrive while it runs wait. An exception isn't cached."""
    cached = lru_cache(load)
    lock = threading.Lock()

    @wraps(load)
    def get() -> T:
        with lock:
            return cached()

    return get
