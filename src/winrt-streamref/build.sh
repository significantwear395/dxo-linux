#!/usr/bin/env bash
# Build dxo-winrt-streamref.dll (x86_64 PE) with clang + lld-link; no MinGW/SDK needed.
#   ./build.sh [output.dll]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
OUT="${1:-$HERE/dxo-winrt-streamref.dll}"
B="$(mktemp -d)"; trap 'rm -rf "$B"' EXIT

printf 'LIBRARY kernel32.dll\nEXPORTS\n GetProcessHeap\n HeapAlloc\n HeapFree\n LoadLibraryW\n GetProcAddress\n GetSystemDirectoryW\n' > "$B/kernel32.def"
printf 'LIBRARY combase.dll\nEXPORTS\n WindowsCreateString\n WindowsGetStringRawBuffer\n' > "$B/combase.def"
printf 'LIBRARY dxo-winrt-streamref\nEXPORTS\n DllGetActivationFactory PRIVATE\n DllCanUnloadNow PRIVATE\n' > "$B/exports.def"
llvm-dlltool -m i386:x86-64 -d "$B/kernel32.def" -l "$B/kernel32.lib"
llvm-dlltool -m i386:x86-64 -d "$B/combase.def" -l "$B/combase.lib"

clang --target=x86_64-pc-windows-msvc -O2 -ffreestanding -fno-stack-protector -fno-builtin -Wall \
    -c "$HERE/streamref.c" -o "$B/streamref.o"
lld-link /nologo /Brepro /dll /machine:x64 /nodefaultlib /entry:DllMain /def:"$B/exports.def" \
    /out:"$OUT" "$B/streamref.o" "$B/kernel32.lib" "$B/combase.lib"
rm -f "${OUT%.dll}.lib" "${OUT%.dll}.exp"
echo "built $OUT"
