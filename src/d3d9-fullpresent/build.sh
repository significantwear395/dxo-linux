#!/usr/bin/env bash
# Build the d3d9.dll full-present proxy (x86_64 PE) with clang + lld-link; no MinGW/SDK needed.
#   ./build.sh [output.dll]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
OUT="${1:-$HERE/d3d9.dll}"
B="$(mktemp -d)"; trap 'rm -rf "$B"' EXIT

# Exports of DXVK's d3d9.dll (2.x/3.x). Everything except the two Direct3DCreate9* is forwarded as is.
NAMES="Direct3DCreate9 Direct3DCreate9Ex Direct3DCreate9On12 Direct3DCreate9On12Ex Direct3DShaderValidatorCreate9
PSGPError PSGPSampleTexture D3DPERF_BeginEvent D3DPERF_EndEvent D3DPERF_GetStatus D3DPERF_QueryRepeatFrame
D3DPERF_SetMarker D3DPERF_SetOptions D3DPERF_SetRegion DebugSetLevel DebugSetMute
Direct3D9EnableMaximizedWindowedModeShim"
OVERRIDES="Direct3DCreate9 Direct3DCreate9Ex"
printf '%s\n' $NAMES > "$B/names"
N=$(wc -l < "$B/names")

{
    echo "const char *const proxy_names[] = {"
    sed 's/.*/    "&",/' "$B/names"
    echo "};"
    echo "const unsigned proxy_count = $N;"
    echo "void *real_tbl[$N];"
} > "$B/tables.c"

{
    echo "    .text"
    i=0
    while read -r name; do
        off=$((i * 8))
        cat <<EOF
    .globl tramp_$i
    .p2align 4
tramp_$i:
    movq real_tbl+$off(%rip), %rax
    testq %rax, %rax
    jz 1f
    jmpq *%rax
1:  pushq %rcx
    pushq %rdx
    pushq %r8
    pushq %r9
    subq \$40, %rsp
    callq resolve_all
    addq \$40, %rsp
    popq %r9
    popq %r8
    popq %rdx
    popq %rcx
    jmpq *real_tbl+$off(%rip)
EOF
        i=$((i + 1))
    done < "$B/names"
} > "$B/tramps.S"

{
    echo "LIBRARY d3d9"
    echo "EXPORTS"
    i=0
    while read -r name; do
        if [[ " $OVERRIDES " == *" $name "* ]]; then
            echo "    $name = proxy_$name"
        else
            echo "    $name = tramp_$i"
        fi
        i=$((i + 1))
    done < "$B/names"
} > "$B/d3d9.def"

printf 'LIBRARY kernel32.dll\nEXPORTS\n GetSystemDirectoryW\n LoadLibraryW\n GetProcAddress\n VirtualProtect\n' > "$B/kernel32.def"
llvm-dlltool -m i386:x86-64 -d "$B/kernel32.def" -l "$B/kernel32.lib"

CFLAGS=(--target=x86_64-pc-windows-msvc -O2 -ffreestanding -fno-stack-protector -fno-builtin -fms-extensions
        -Wall -Wextra -Wno-unused-command-line-argument)
clang "${CFLAGS[@]}" -c "$HERE/d3d9_proxy.c" -o "$B/proxy.o"
clang "${CFLAGS[@]}" -c "$B/tables.c" -o "$B/tables.o"
clang --target=x86_64-pc-windows-msvc -c "$B/tramps.S" -o "$B/tramps.o"
lld-link /nologo /Brepro /dll /machine:x64 /nodefaultlib /entry:DllMain /def:"$B/d3d9.def" \
    /out:"$OUT" "$B/proxy.o" "$B/tables.o" "$B/tramps.o" "$B/kernel32.lib"
rm -f "${OUT%.dll}.lib" "${OUT%.dll}.exp"
echo "built $OUT ($N exports, wrapped: $OVERRIDES)"
