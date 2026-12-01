"""The CoPH page's native arm (coph/native/): libcvc's own crossing demo, computed in the page.

The page's ``ariadne.config.json`` runs this file in place of a document (``"src":
"coph_native.py"``) and preloads ``coph.py`` and ``coph.ari`` beside it, copied by assemble.py from
the libcvc checkout ariglx-web was built from (examples/ariadne/python/). ``coph.py`` runs the
crossing demo (the reference's crossing_demo, libcvc's golden case G12) on pycvc's
``NavCophFleet``: libcvc's C++ CoPH, compiled into the page's module with the rest of pycvc. It
needs no torch and no run file: the two learners are computed as the page runs, a few CoPH ticks a
frame, and the Packets switch turns their sharing off and on.

``coph.py`` takes its Host's mode from ``pycvc.ari.main_args``, which says ``"window"`` when no
mode flag is given (libcvc 4.0.10). Inside a scripting host only the default mode adopts the host,
so this sets the mode back to the default there. The page runs the frames after ``coph.main``
returns.

On stderr (the browser's console) it says how long the demo took to start; once the page runs its
frames, that it is running; and every 150 frames the simulated time, the packets and the agents'
status, which pages/smoke.mjs reads.
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
#: Frames between status lines on stderr.
REPORT_EVERY = 150


def main(argv) -> int:
    t0 = time.perf_counter()
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    os.chdir(HERE)
    import coph
    from pycvc.ari import current_host

    parse = coph.main_args

    def adopt_the_page(args=None):
        ns = parse(args)
        if ns.mode == "window":
            ns.mode = None  # the default: adopt the page's host
        return ns

    coph.main_args = adopt_the_page
    code = coph.main(argv)
    print(f"grl-snam: coph-native: started in {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    host = current_host() if code == 0 else None
    if host is None:
        return code or 1
    frames = [0]

    def report(dt):
        frames[0] += 1
        n = frames[0]
        if n == 3:
            print("grl-snam: coph-native: running", file=sys.stderr)
        if n % REPORT_EVERY == 0:
            print(f"grl-snam: coph-native: t = {host.get('stats.time', '?')} s, packets "
                  f"{host.get('stats.packets', '?')}; {host.get('stats.status', '?')}",
                  file=sys.stderr)  # fmt: skip

    host.on_frame(report)
    return 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    if code:
        raise SystemExit(code)
