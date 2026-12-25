#!/bin/bash
#
# Keeps Indiana Jones and the Great Circle on the Steam build this port supports, or lets Steam update it again.
#
#   scripts/updates.sh status [--online]   what is installed, and whether it is held (--online: Valve's current build)
#   scripts/updates.sh hold                Steam leaves the game on this build (Steam must be closed). Run it again
#                                          after each game update, before you play.
#   scripts/updates.sh release             undoes hold: Steam updates the game as usual (Steam must be closed)
#
# How it works and why: tools/steam_updates.py. Idea from steam-update-freezer by mysteriousdev777 (THIRD_PARTY_NOTICES).
set -euo pipefail
exec python3 -I "$(cd "$(dirname "$0")/.." && pwd)/tools/steam_updates.py" "$@"
