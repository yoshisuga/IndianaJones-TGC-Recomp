#!/usr/bin/env python3
"""Writes a copy of the game's executable that starts at the game's own entry point instead of Valve's SteamStub.

TheGreatCircle.exe is wrapped (as DOOMTheDarkAges.exe is, the same stub) in SteamStub (variant 3.1, x64): the PE entry point is a loader stub in the .bind
section that talks to the Steam client's Windows IPC (steamclient64.dll), which the runtime does not have, and
stops with int3 when that fails. The stub's header records the game's original entry point (OEP). With the
NoEncryption flag set, as in this release, .text is the game's plain code, so the only difference from the game's
own entry is that one header field: the copy has AddressOfEntryPoint set back to the OEP and is otherwise
byte-for-byte the user's file.

Ownership is still checked: game.c sets steam_require_ownership, which asks the Steam for Mac client whether the
signed-in account has a licence for the game before anything runs, and the game itself calls SteamAPI_Init.

Usage: steamstub.py <TheGreatCircle.exe> <output.exe>
"""
import struct
import sys

STUB_HEADER_SIZE = 0xF0   # SteamStub 3.1 x64: the header sits right before the stub's entry point
STUB_SIGNATURE = 0xC0DEC0DF
FLAG_NO_ENCRYPTION = 0x4
ADDRESS_OF_ENTRY_POINT = 16   # offset in the optional header


def sections_of(data, pe_offset):
    section_count = struct.unpack_from("<H", data, pe_offset + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe_offset + 20)[0]
    table = pe_offset + 24 + optional_size
    sections = []
    for index in range(section_count):
        name, virtual_size, rva, raw_size, raw_offset = struct.unpack_from("<8sIIII", data, table + index * 40)
        sections.append((name.rstrip(b"\0").decode("latin-1"), rva, virtual_size, raw_offset, raw_size))
    return sections


def file_offset(sections, rva):
    for name, start, virtual_size, raw_offset, raw_size in sections:
        if start <= rva < start + max(virtual_size, raw_size):
            return raw_offset + rva - start
    raise SystemExit("error: RVA 0x%x is in no section" % rva)


def decode_header(encoded):
    """SteamStub's rolling XOR: the first dword is the key, each decoded dword's encoded value keys the next."""
    header = bytearray(encoded)
    key = struct.unpack_from("<I", header, 0)[0]
    for position in range(4, len(header), 4):
        value = struct.unpack_from("<I", header, position)[0]
        struct.pack_into("<I", header, position, value ^ key)
        key = value
    return header


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, destination = sys.argv[1], sys.argv[2]
    data = bytearray(open(source, "rb").read())
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    optional = pe_offset + 24
    if struct.unpack_from("<H", data, optional)[0] != 0x20B:
        raise SystemExit("error: %s is not a 64-bit PE" % source)
    sections = sections_of(data, pe_offset)
    if not any(name == ".bind" for name, *_ in sections):
        raise SystemExit("error: %s has no SteamStub (.bind) section" % source)

    stub_entry = struct.unpack_from("<I", data, optional + ADDRESS_OF_ENTRY_POINT)[0]
    header_offset = file_offset(sections, stub_entry) - STUB_HEADER_SIZE
    header = decode_header(data[header_offset:header_offset + STUB_HEADER_SIZE])
    signature = struct.unpack_from("<I", header, 4)[0]
    if signature != STUB_SIGNATURE:
        raise SystemExit("error: unknown SteamStub variant (signature 0x%08x)" % signature)
    stub_entry_in_header = struct.unpack_from("<Q", header, 0x10)[0]
    original_entry = struct.unpack_from("<Q", header, 0x20)[0]
    flags = struct.unpack_from("<I", header, 0x3C)[0]
    if stub_entry_in_header != stub_entry:
        raise SystemExit("error: SteamStub header names entry 0x%x, the PE 0x%x" % (stub_entry_in_header, stub_entry))
    if not flags & FLAG_NO_ENCRYPTION:
        raise SystemExit("error: this SteamStub build encrypts .text (flags 0x%x); not supported" % flags)

    struct.pack_into("<I", data, optional + ADDRESS_OF_ENTRY_POINT, original_entry)
    with open(destination, "wb") as out:
        out.write(data)
    print("%s: SteamStub 3.1 entry 0x%x -> game entry 0x%x" % (destination, stub_entry, original_entry))


main()
