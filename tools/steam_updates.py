#!/usr/bin/env python3
"""Keep Indiana Jones and the Great Circle on the Steam build this port supports (scripts/updates.sh runs this).

steam_updates.py status | hold | release

The port's patches fit one build of the game's code (src/game.c steam_build), so a game update stops it. Steam decides
to update by comparing the build in steamapps/appmanifest_2677660.acf with Valve's current one; it does not look at
the files. `hold` makes the manifest name Valve's current build and its depot manifests (from Steam's public app
info, api.steamcmd.net) and sets "update only when I launch it", so Steam sees nothing to update and leaves the game's
files alone. `release` puts the manifest back as it was, so Steam updates the game normally.

The idea of rewriting the manifest is steam-update-freezer's (https://github.com/mysteriousdev777/steam-update-freezer,
MIT, THIRD_PARTY_NOTICES). Unlike it, the manifest is not locked: Steam for Mac replaces the file rather than editing
it, so read-only does not stop it, and a locked file (chflags uchg) made Steam start an update, move the game's files
into steamapps/downloading and then fail (tested on a small game), which would leave the game incomplete.

Steam must be closed: it keeps the manifest in memory and writes it back when it quits. Never use "Verify integrity
of game files" while the game is held: Steam would download the new build.
"""
import json, os, re, subprocess, sys, urllib.request

APP_ID = '2677660'
GAME_FOLDER = 'The Great Circle'
EXE = 'TheGreatCircle.exe'
SUPPORTED_BUILD = '23432849'
SUPPORTED_SHA256 = '68ef9be325743e304062728f667fdc6b3fba42243f9065a9a6b48b1b23418311'
STEAM = os.path.expanduser('~/Library/Application Support/Steam')
BACKUP_DIR = os.path.expanduser('~/Library/Application Support/indiana-jones-and-the-great-circle-recomp')
BACKUP = os.path.join(BACKUP_DIR, f'appmanifest_{APP_ID}.acf.before-hold')
APP_INFO = f'https://api.steamcmd.net/v1/info/{APP_ID}'


def die(message):
    print(f'error: {message}', file=sys.stderr)
    sys.exit(1)


def steam_running():
    return subprocess.run(['pgrep', '-x', 'steam_osx'], capture_output=True).returncode == 0


def libraries():
    """Steam's library folders (libraryfolders.vdf), the main one first."""
    found = [STEAM]
    try:
        text = open(os.path.join(STEAM, 'steamapps', 'libraryfolders.vdf'), encoding='utf-8').read()
        found += [p.replace('\\\\', '\\') for p in re.findall(r'"path"\s+"([^"]*)"', text)]
    except OSError:
        pass
    seen = []
    for path in found:
        if path not in seen:
            seen.append(path)
    return seen


def manifest_path():
    for library in libraries():
        path = os.path.join(library, 'steamapps', f'appmanifest_{APP_ID}.acf')
        if os.path.isfile(path):
            return library, path
    die(f'Indiana Jones and the Great Circle is not installed in a Steam library (no appmanifest_{APP_ID}.acf)')


def value(text, key):
    match = re.search(rf'^\s*"{key}"\s+"([^"]*)"', text, re.M)
    return match.group(1) if match else None


def set_value(text, key, new):
    pattern = re.compile(rf'^(\s*"{key}"\s+")([^"]*)(")', re.M)
    if not pattern.search(text):
        die(f'the manifest has no "{key}"')
    return pattern.sub(lambda m: m.group(1) + new + m.group(3), text, count=1)


def installed_depots(text):
    """{depot: manifest} from the InstalledDepots block."""
    block = re.search(r'"InstalledDepots"\s*\{(.*?)\n\t\}', text, re.S)
    if not block:
        return {}
    return dict(re.findall(r'"(\d+)"\s*\{[^{}]*?"manifest"\s+"(\d+)"', block.group(1)))


def set_depot_manifest(text, depot, manifest):
    pattern = re.compile(rf'("{depot}"\s*\{{[^{{}}]*?"manifest"\s+")(\d+)(")', re.S)
    return pattern.sub(lambda m: m.group(1) + manifest + m.group(3), text, count=1)


def write_atomic(path, text):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as f:
        f.write(text)
    os.chmod(temporary, os.stat(path).st_mode & 0o777)
    os.replace(temporary, path)


def exe_sha256(library):
    import hashlib
    path = os.path.join(library, 'steamapps', 'common', GAME_FOLDER, EXE)
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def public_build():
    """Valve's current public build and its depot manifests, from Steam's public app info."""
    request = urllib.request.Request(APP_INFO, headers={'User-Agent': 'steam-updates'})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            info = json.load(response)
    except Exception as error:
        die(f"could not read Steam's public app info ({APP_INFO}): {error}")
    depots = info['data'][APP_ID]['depots']
    build = depots['branches']['public']['buildid']
    manifests = {k: v['manifests']['public']['gid'] for k, v in depots.items()
                 if k.isdigit() and isinstance(v, dict) and 'public' in v.get('manifests', {})}
    return build, manifests


def status():
    library, path = manifest_path()
    text = open(path, encoding='utf-8').read()
    sha = exe_sha256(library)
    files = ('the supported build' if sha == SUPPORTED_SHA256 else
             'not found' if sha is None else 'NOT the supported build (the game was updated or changed)')
    held = os.path.isfile(BACKUP)
    print(f'Supported build:      {SUPPORTED_BUILD}')
    print(f"Steam's manifest:     build {value(text, 'buildid')}, "
          f"{'update only when launched' if value(text, 'AutoUpdateBehavior') == '1' else 'always keep updated'}")
    print(f'Game files:           {files}')
    print(f"Held:                 {'yes (scripts/updates.sh release undoes it)' if held else 'no'}")
    if '--online' in sys.argv:
        build, _ = public_build()
        print(f"Valve's current build: {build}" + ('' if build == SUPPORTED_BUILD else ' (an update is out)'))


def hold():
    if steam_running():
        die('quit Steam first (Steam > Quit Steam): it writes the manifest back when it quits')
    library, path = manifest_path()
    if exe_sha256(library) != SUPPORTED_SHA256:
        die(f'the game files are not build {SUPPORTED_BUILD}, so holding them would not help. Download that build '
            'first: README.md, "Supported game version"')
    text = open(path, encoding='utf-8').read()
    build, manifests = public_build()
    new = set_value(text, 'buildid', build)
    new = set_value(new, 'TargetBuildID', build)
    new = set_value(new, 'StateFlags', '4')
    new = set_value(new, 'AutoUpdateBehavior', '1')
    for depot in installed_depots(text):
        if depot in manifests:
            new = set_depot_manifest(new, depot, manifests[depot])
    if new == text:
        print(f"Already held: Steam's manifest names Valve's current build ({build}).")
        return
    os.makedirs(BACKUP_DIR, exist_ok=True)
    if not os.path.isfile(BACKUP):   # the manifest as Steam wrote it, before the first hold
        with open(BACKUP, 'w', encoding='utf-8') as f:
            f.write(text)
    write_atomic(path, new)
    print(f'Held: the game stays on build {SUPPORTED_BUILD}' +
          (f' (Steam now sees build {build} as installed)' if build != SUPPORTED_BUILD else '') +
          ', and Steam only updates it when asked to. Run this again after each game update, before you play; '
          'never use "Verify integrity of game files" while held. Undo: scripts/updates.sh release')


def release():
    if steam_running():
        die('quit Steam first (Steam > Quit Steam): it writes the manifest back when it quits')
    library, path = manifest_path()
    if os.path.isfile(BACKUP):
        backup = open(BACKUP, encoding='utf-8').read()
        if '"AppState"' not in backup or value(backup, 'buildid') is None:
            die(f'{BACKUP} is unreadable; not restoring it. Use Steam > Properties > Installed Files > Verify '
                'integrity of game files instead')
        write_atomic(path, backup)
        os.replace(BACKUP, BACKUP + '.restored')
        print('Released: Steam will update the game as usual (the port then needs a version for the new build).')
    else:
        text = open(path, encoding='utf-8').read()
        write_atomic(path, set_value(text, 'AutoUpdateBehavior', '0'))
        print('Not held; Steam is set to keep the game updated again.')


if __name__ == '__main__':
    commands = {'status': status, 'hold': hold, 'release': release}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print(__doc__.split('\n\n')[0] + '\n\nusage: scripts/updates.sh status [--online] | hold | release')
        sys.exit(2)
    commands[sys.argv[1]]()
