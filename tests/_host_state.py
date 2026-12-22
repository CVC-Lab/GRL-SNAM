"""A run's state, read after the port's main() has closed its host.

Some tests run a port's main() with ``grl_snam.ariadne._host.open_host`` wrapped, keep the hosts
it opens, and read what each run left in its state once main() returns. main() closes its host
first (``_host.finish``). pycvc 4.0.22's ``Host.close()`` lets the app go, and its state with
it, so the coverage shard is written by the time close() returns (transfix/libcvc#1955). After
that, reading a closed Host's state raises "Host: closed". These tests keep the app instead, so
the state stays readable after close(), as it was before 4.0.22.
"""


def keep_state_after_close(host):
    """Wrap ``host.close`` so the host's app, and the state a test reads, outlive it. Returns
    ``host``."""
    close = host.close

    def close_keeping_state():
        app = getattr(host, "app", None)
        close()
        if app is not None and getattr(host, "app", None) is None:
            host.app = app

    host.close = close_keeping_state
    return host
