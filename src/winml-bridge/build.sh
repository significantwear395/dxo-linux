#!/usr/bin/env bash
# Build the WinML bridge (Microsoft.AI.MachineLearning.dll replacement, x86_64 PE) with
# clang + lld-link; no MinGW/SDK needed.
#   ./build.sh [output.dll]      ./build.sh --test   (also builds test/winml_test.exe)
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TEST=0; [ "${1:-}" = --test ] && { TEST=1; shift; }
OUT="${1:-$HERE/Microsoft.AI.MachineLearning.dll}"
B="$(mktemp -d)"; trap 'rm -rf "$B"' EXIT

implib() {  # implib <dll> <symbol>...
    local dll="$1"; shift
    { echo "LIBRARY $dll"; echo "EXPORTS"; printf ' %s\n' "$@"; } > "$B/$dll.def"
    llvm-dlltool -m i386:x86-64 -d "$B/$dll.def" -l "$B/${dll%.dll}.lib"
}
implib kernel32.dll GetProcessHeap HeapAlloc HeapReAlloc HeapFree VirtualAlloc VirtualFree LoadLibraryW \
    GetProcAddress GetModuleFileNameW GetEnvironmentVariableW InitializeCriticalSection EnterCriticalSection \
    LeaveCriticalSection GetCurrentProcessId GetCurrentThreadId Sleep GetLocalTime QueryPerformanceCounter \
    QueryPerformanceFrequency CreateFileW WriteFile ReadFile GetFileSizeEx CloseHandle GetLastError \
    MultiByteToWideChar WideCharToMultiByte OutputDebugStringA DisableThreadLibraryCalls GetStdHandle ExitProcess \
    GetEnvironmentVariableA
implib combase.dll WindowsCreateString WindowsDeleteString WindowsDuplicateString WindowsGetStringRawBuffer \
    RoGetActivationFactory RoInitialize
implib ws2_32.dll WSAStartup socket connect send recv closesocket WSAGetLastError
implib msvcrt.dll memcpy memset memcmp strlen strcmp _vsnprintf

CFLAGS=(--target=x86_64-pc-windows-msvc -O2 -ffreestanding -fms-extensions -fno-stack-protector -fno-builtin
        -mno-stack-arg-probe -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-cast-function-type)
for f in rt client winml; do clang "${CFLAGS[@]}" -c "$HERE/$f.c" -o "$B/$f.o"; done
lld-link /nologo /Brepro /dll /machine:x64 /nodefaultlib /entry:DllMain /out:"$OUT" \
    "$B/rt.o" "$B/client.o" "$B/winml.o" "$B"/{kernel32,combase,ws2_32,msvcrt}.lib
rm -f "${OUT%.dll}.lib" "${OUT%.dll}.exp"
echo "built $OUT"
if [ "$TEST" = 1 ]; then
    implib d3d12.dll D3D12CreateDevice
    clang "${CFLAGS[@]}" -c "$HERE/test/winml_test.c" -o "$B/winml_test.o"
    lld-link /nologo /Brepro /subsystem:console /machine:x64 /nodefaultlib /entry:mainCRTStartup /out:"$HERE/test/winml_test.exe" \
        "$B/winml_test.o" "$B/rt.o" "$B"/{kernel32,combase,msvcrt,d3d12}.lib
    echo "built $HERE/test/winml_test.exe"
fi
