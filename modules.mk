# Written by `recomp modules`: the game's DLLs that are translated with it (framework/win64/win64.mk,
# MODULES). Change the list with that command; it writes this file again.
MODULES = oo2core_9_win64 bink2w64 nrd
oo2core_9_win64_FILE = oo2core_9_win64.dll
oo2core_9_win64_OPTS = --rebase 160000000
bink2w64_FILE = bink2w64.dll
bink2w64_OPTS = --rebase 160100000
nrd_FILE = NRD.dll
nrd_OPTS = --rebase 160200000
