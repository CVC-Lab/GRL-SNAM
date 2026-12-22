#!/usr/bin/env bash
# tests/ariadne/run.sh: run the tests: blocks of grl_snam's Ariadne documents (grl_snam/ariadne/docs)
# on libcvc's released hosts, as CI's ariadne-documents job does.
#
#   tests/ariadne/run.sh [PREFIX]
#
# PREFIX is a cvcpkg prefix with the hosts (cvcpkg install ari arigl pycvc-gl-cp312): its bin/ari,
# bin/arigl and Python. ARI, ARIGL and PYTHON name them otherwise.
#
#   ari                      learn and the Stats and Ledger panels
#                            (tests/ariadne/stats_panels_component.ari): no scene, so the terminal
#                            host runs them
#   arigl                    coph, player, live, fleet, replay and scrub: their scenes need a GL
#                            context (a display, or Xvfb), where the ports draw them too; there
#                            the scene's nodes are realized, every world's (ari draws no scene)
#   tests/ariadne/pyhost_run.py
#                            material, which requires run-scenario and run-swarm: only the port
#                            registers them, so it runs on pycvc's Python Host with both stubbed;
#                            offscreen where there is a display (pycvc_gl), else headless
#
# live and fleet import cars_panels.ari from pycvc_gl's directory (the port's component path,
# grl_snam/ariadne/_cars.py); COMPONENTS names it otherwise. With CVC_ARI_COVERAGE set, every host
# writes the documents' coverage shards there (libcvc 4.0.22 and later). Exits non-zero when a
# document's tests fail.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
docs=grl_snam/ariadne/docs
prefix=${1:-}
exe=''
case $(uname -s) in MINGW* | MSYS* | CYGWIN*) exe=.exe ;; esac

if [ -n "$prefix" ]; then
  prefix=$(cd "$prefix" && pwd)
  ARI=${ARI:-$prefix/bin/ari$exe}
  ARIGL=${ARIGL:-$prefix/bin/arigl$exe}
  if [ -z "${PYTHON:-}" ]; then
    for p in "$prefix/python$exe" "$prefix/bin/python3.12" "$prefix/bin/python3" "$prefix/bin/python"; do
      [ -x "$p" ] && { PYTHON=$p; break; }
    done
  fi
  # The prefix's Python finds pycvc's libraries in its lib/ (CI runs it without the activate script).
  [ -d "$prefix/lib" ] && export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
ARI=${ARI:-ari}
ARIGL=${ARIGL:-arigl}
PYTHON=${PYTHON:-python3}

if [ -z "${COMPONENTS:-}" ]; then
  COMPONENTS=$("$PYTHON" -I -c 'import pycvc_gl.cars as c; print(c.COMPONENTS)' 2>/dev/null | tr -d '\r')
fi
[ -n "$COMPONENTS" ] && [ -f "$COMPONENTS/cars_panels.ari" ] || {
  echo "run.sh: no cars_panels.ari: set COMPONENTS to pycvc_gl's directory ('$COMPONENTS')" >&2
  exit 2
}

mode=headless
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || [ -n "$exe" ] || [ "$(uname -s)" = Darwin ]; then
  mode=offscreen
fi
mode=${ARI_PYHOST_MODE:-$mode}

cd "$repo" || exit 2
failed=0
run() {
  echo "== $*"
  "$@" || failed=$((failed + 1))
}
run "$ARI" test --timeout 300 "$docs/learn.ari" tests/ariadne/stats_panels_component.ari
run "$ARIGL" test --timeout 900 --component-path "$COMPONENTS" \
  "$docs/coph.ari" "$docs/player.ari" "$docs/live.ari" "$docs/fleet.ari" "$docs/replay.ari" \
  "$docs/scrub.ari"
run "$PYTHON" -I tests/ariadne/pyhost_run.py --mode "$mode" "$docs/material.ari"

if [ "$failed" -ne 0 ]; then
  echo "tests/ariadne/run.sh: $failed host run(s) failed"
  exit 1
fi
echo "tests/ariadne/run.sh: every document's tests pass"
