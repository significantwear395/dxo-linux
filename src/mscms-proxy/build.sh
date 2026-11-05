#!/usr/bin/env bash
# Build the mscms.dll proxy (x86_64 PE) with clang + lld-link; no MinGW/SDK needed.
#   ./build.sh [path/to/wine/x86_64-windows/mscms.dll] [output.dll]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WINE_MSCMS="${1:-}"
if [ -z "$WINE_MSCMS" ]; then
    for cand in /usr/lib/wine/x86_64-windows/mscms.dll \
                /usr/lib64/wine/x86_64-windows/mscms.dll \
                /usr/lib/x86_64-linux-gnu/wine/x86_64-windows/mscms.dll \
                /opt/wine-staging/lib64/wine/x86_64-windows/mscms.dll \
                /opt/wine-staging/lib/wine/x86_64-windows/mscms.dll; do
        if [ -f "$cand" ]; then WINE_MSCMS="$cand"; break; fi
    done
fi
WINE_MSCMS="${WINE_MSCMS:-/usr/lib/wine/x86_64-windows/mscms.dll}"
OUT="${2:-$HERE/mscms.dll}"
B="$(mktemp -d)"; trap 'rm -rf "$B"' EXIT

OVERRIDES="WcsGetDefaultColorProfile WcsGetDefaultColorProfileSize WcsGetUsePerUserProfiles"

# Export names of Wine's builtin mscms.dll.
winedump -j export "$WINE_MSCMS" | awk '/^  [0-9A-F]{8} +[0-9]+ +[A-Za-z_]/ {print $3}' > "$B/names"
N=$(wc -l < "$B/names")
[ "$N" -gt 50 ] || { echo "could not read exports from $WINE_MSCMS" >&2; exit 1; }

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
    echo "LIBRARY mscms"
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
} > "$B/mscms.def"

printf 'LIBRARY kernel32.dll\nEXPORTS\n GetSystemDirectoryW\n LoadLibraryW\n GetProcAddress\n GetEnvironmentVariableW\n SetLastError\n' > "$B/kernel32.def"
llvm-dlltool -m i386:x86-64 -d "$B/kernel32.def" -l "$B/kernel32.lib"

CFLAGS=(--target=x86_64-pc-windows-msvc -O2 -ffreestanding -fno-stack-protector -fno-builtin -Wall -Wno-unused-command-line-argument)
clang "${CFLAGS[@]}" -c "$HERE/mscms_proxy.c" -o "$B/proxy.o"
clang "${CFLAGS[@]}" -c "$B/tables.c" -o "$B/tables.o"
clang --target=x86_64-pc-windows-msvc -c "$B/tramps.S" -o "$B/tramps.o"
lld-link /nologo /Brepro /dll /machine:x64 /nodefaultlib /entry:DllMain /def:"$B/mscms.def" \
    /out:"$OUT" "$B/proxy.o" "$B/tables.o" "$B/tramps.o" "$B/kernel32.lib"
rm -f "${OUT%.dll}.lib" "${OUT%.dll}.exp"
echo "built $OUT ($N exports, overrides: $OVERRIDES)"
