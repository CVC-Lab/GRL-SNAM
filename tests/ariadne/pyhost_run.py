"""Run an Ariadne document's ``tests:`` block on pycvc's Python Host, with the GRL-SNAM verbs stubbed.

``ari test`` runs a document's tests on the stock hosts, which have libcvc's verbs and no others:
a document whose ``requires:`` lists a verb that only a GRL-SNAM port registers (material.ari's
``run-scenario`` and ``run-swarm``) does not load there. This runner registers a stub for each
such verb, loads the document on ``pycvc.ari.Host`` and runs each test as ``ari test`` does: a
fresh load per test, the load's warnings fail it, then the test's program runs as one of the
document's actions (its ``(sleep s)`` lets frames run), and it fails when the program raises,
when an assertion fails, or when the frames it ran warned.

    python tests/ariadne/pyhost_run.py grl_snam/ariadne/docs/material.ari

What a test can call besides the document's own verbs:

    (assert COND [MESSAGE])      fail the test when COND is false (where the host has no assert)
    (stub-reply VERB VALUE)      what VERB's stub returns from now on (default "done")
    (stub-raise VERB MESSAGE)    VERB's stub raises RuntimeError(MESSAGE) from now on; "" stops it
    (stub-count VERB)            how many times VERB's stub ran
    (press LABEL [N])            run the on: of the document's Nth (from 0) ``button: LABEL``, as a
                                 click on it does; its program runs on the next frame

A stub is an async function when the port registers one (``ASYNC``), so a program calling it
parks while it runs, as with the port. With ``CVC_ARI_COVERAGE`` set, libcvc's runtime records
coverage as it does under ``ari test``.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
from pathlib import Path

#: The verbs GRL-SNAM's ports register as async functions (grl_snam/ariadne/material.py).
ASYNC = {"run-scenario", "run-swarm"}

#: How long one test may take, in seconds of wall time.
TIMEOUT = 60.0


class DocumentError(Exception):
    """The document's text has no tests: block, or a press names a button it doesn't have."""


def _block_scalar(lines, i, indent):
    """The block scalar starting after line ``i``: the lines indented past ``indent``,
    dedented. Returns (text, next line)."""
    body, j = [], i + 1
    while j < len(lines):
        line = lines[j]
        if line.strip() and len(line) - len(line.lstrip(" ")) <= indent:
            break
        body.append(line)
        j += 1
    while body and not body[-1].strip():
        body.pop()
    cut = min((len(s) - len(s.lstrip(" ")) for s in body if s.strip()), default=0)
    return "\n".join(s[cut:] for s in body), j


def read_document(path):
    """(tests, requires, buttons) from the document's text: its tests: block as {name: program},
    its requires: entries as [(name, optional)], and each ``button:`` as (label, on: text).
    A minimal reader of the YAML these documents use, so the runner needs no YAML library."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tests, requires, buttons = {}, [], []
    top = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^([A-Za-z_][\w-]*):", line)
        if m:
            top = m.group(1)
            i += 1
            continue
        if top == "tests":
            m = re.match(r"^  ([\w-]+):\s*\|\s*$", line)
            if m:
                tests[m.group(1)], i = _block_scalar(lines, i, 2)
                continue
        elif top == "requires":
            m = re.match(r"^\s*-\s*\{\s*name:\s*([\w.-]+)(.*)\}", line)
            if m:
                requires.append((m.group(1), "optional: true" in m.group(2)))
            elif (m := re.match(r"^\s*-\s*([\w.-]+)\s*(#.*)?$", line)) is not None:
                requires.append((m.group(1), False))
        elif top == "windows":
            m = re.match(r"^(\s*)- button:\s*(.+?)\s*$", line)
            if m:
                indent, label = len(m.group(1)), m.group(2).strip("\"'")
                on = None
                j = i + 1
                while j < len(lines):
                    s = lines[j]
                    if s.strip() and len(s) - len(s.lstrip(" ")) <= indent + 1:
                        break
                    k = re.match(r"^\s*on:\s*(.*)$", s)
                    if k:
                        indent_on = len(s) - len(s.lstrip(" "))
                        on = k.group(1).strip()
                        if on == "|":
                            on, _ = _block_scalar(lines, j, indent_on)
                        break
                    j += 1
                buttons.append((label, on))
        i += 1
    return tests, requires, buttons


class Stubs:
    """The stubs of the verbs a document requires that the host lacks."""

    def __init__(self):
        self.reply, self.error, self.count = {}, {}, {}

    def add(self, host, verb):
        self.reply[verb], self.error[verb], self.count[verb] = "done", "", 0

        def call(*_args):
            self.count[verb] += 1
            if self.error[verb]:
                raise RuntimeError(self.error[verb])
            return self.reply[verb]

        if verb in ASYNC:
            host.async_function(verb, call)
        else:
            host.function(verb, call)

    def known(self, verb):
        if verb not in self.reply:
            raise ValueError(f"{verb} is not stubbed here (stubbed: {', '.join(self.reply)})")
        return verb


def _host_class():
    try:
        from pycvc.ari import Host
    except ImportError:
        import pycvc

        Host = pycvc.ari.Host
    return Host


def run_test(doc, name, program, requires, buttons, *, mode, component_paths, timeout):
    """Run one test on a fresh host; returns "" when it passed, else why it failed."""
    Host = _host_class()
    host = Host(
        mode=mode, name=Path(doc).stem, component_paths=component_paths,
        limits={"action_max_time": 0, "action_max_steps": 0},
    )  # fmt: skip
    try:
        stubs = Stubs()
        for verb, optional in requires:
            if not optional and not host.has_function(verb):
                stubs.add(host, verb)

        def stub_reply(verb, value):
            stubs.reply[stubs.known(verb)] = value
            return value

        def stub_raise(verb, message):
            stubs.error[stubs.known(verb)] = message
            return message

        host.function("stub-reply", stub_reply)
        host.function("stub-raise", stub_raise)
        host.function("stub-count", lambda verb: stubs.count[stubs.known(verb)])

        def press(label, n=0):
            found = [on for lab, on in buttons if lab == label]
            if int(n) >= len(found) or not found[int(n)]:
                raise DocumentError(f"the document has no button {label!r} number {n} with an on:")
            host.run_program(found[int(n)])  # a failure is a warning, as a click's is
            return label

        host.function("press", press)
        if not host.has_function("assert"):

            def assert_(cond, message="assertion failed"):
                if not cond or cond == "0":
                    raise AssertionError(message)
                return True

            host.function("assert", assert_)

        warns = host.load(str(doc))
        if warns:
            return "load warning: " + "; ".join(warns)
        seen = len(host.warnings)
        done = []
        host.run_program(f"(begin\n{program}\n)", done.append)
        deadline = time.monotonic() + timeout
        while not done and time.monotonic() < deadline:
            host.step(1.0 / 60.0)
            time.sleep(0.002)
        if not done:
            return f"timed out after {timeout:g} s"
        host.step(1.0 / 60.0)  # what the program's last writes do in a frame
        if done[0]:
            return done[0]
        new = host.warnings[seen:]
        if new:
            return "warning: " + "; ".join(new)
        return ""
    finally:
        host.close()
        # The document's coverage shard (CVC_ARI_COVERAGE) is written when the host's app goes,
        # and the functions registered on the host (these closures, pycvc's wrappers) can keep
        # the host, and so the app, alive after close(): let the app go now.
        vars(host).clear()


def run_document(doc, *, mode="headless", component_paths=(), timeout=TIMEOUT, only=None,
                 out=sys.stdout):  # fmt: skip
    """Run every test of ``doc`` (or those whose names contain ``only``); returns {name: "" or
    why it failed}."""
    tests, requires, buttons = read_document(doc)
    if not tests:
        raise DocumentError(f"{doc}: no tests: block")
    if only:
        tests = {k: v for k, v in tests.items() if only in k}
    results = {}
    t0 = time.monotonic()
    for name, program in tests.items():
        results[name] = run_test(
            doc, name, program, requires, buttons, mode=mode,
            component_paths=list(component_paths), timeout=timeout,
        )  # fmt: skip
        gc.collect()
    failed = {k: v for k, v in results.items() if v}
    took = time.monotonic() - t0
    head = "FAIL" if failed else "ok  "
    print(f"{head} {doc} ({len(results)} tests, {took:.2f} s)", file=out)
    for name, why in failed.items():
        print(f"     test '{name}' failed: {why}", file=out)
    return results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("documents", nargs="+")
    p.add_argument("--mode", default=os.environ.get("ARI_PYHOST_MODE", "headless"),
                   choices=["headless", "offscreen"])  # fmt: skip
    p.add_argument("--component-path", action="append", default=[])
    p.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per test")
    p.add_argument("-k", dest="only", help="run only the tests whose names contain this")
    a = p.parse_args(argv)
    n_failed = 0
    for doc in a.documents:
        try:
            results = run_document(
                doc, mode=a.mode, component_paths=a.component_path, timeout=a.timeout,
                only=a.only,
            )  # fmt: skip
        except DocumentError as e:
            print(f"FAIL {doc}: {e}")
            n_failed += 1
            continue
        n_failed += any(results.values())
    print(f"pyhost test: {len(a.documents)} document(s), {n_failed} failed")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
