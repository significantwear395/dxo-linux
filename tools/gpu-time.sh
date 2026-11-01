#!/usr/bin/env bash
# Print GPU engine busy time (from DRM fdinfo) for all processes matching a name.
# Usage: tools/gpu-time.sh [process-name-regex]   (default: DxO.PhotoLab)
# Works for i915/xe/amdgpu without root, for processes owned by the current user.
pat="${1:-DxO.PhotoLab}"
total=0
for pid in $(pgrep -f "$pat" | grep -vx "$$"); do
    [ -r /proc/$pid/fdinfo ] || continue
    for fi in /proc/$pid/fdinfo/*; do
        awk '/^drm-client-id:/{id=$2} /^drm-engine-[a-z0-9-]+:/{gsub(":","",$1); sub("drm-engine-","",$1); print id, $1, $2}' "$fi" 2>/dev/null
    done
done | sort -u | awk '{e[$2]+=$3} END{for(k in e) printf "%-14s %10.1f ms\n", k, e[k]/1e6}'
