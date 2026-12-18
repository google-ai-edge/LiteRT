#!/bin/sh
# Each vendor library must export only its QueryInterface symbol and must not link libLiteRt.so
# (BUILD_YOUR_OWN_BACKEND.md sections 2.3, 2.4 and 7.3), nor hard-link ROCm/MIGraphX.
fail=0
for lib in "$@"; do
  case "$lib" in
    *Dispatch*) want=LiteRtDispatchQueryInterface ;;
    *CompilerPlugin*) want=LiteRtCompilerPluginQueryInterface ;;
    *) echo "unexpected library $lib"; fail=1; continue ;;
  esac
  syms=$(nm -D --defined-only "$lib" | awk '$2 ~ /^[TDBRW]$/ {print $3}' | sed 's/@.*//' | sort -u)
  if [ "$syms" != "$want" ]; then
    echo "$lib exports [$syms], want only [$want]"; fail=1
  fi
  needed=$(readelf -d "$lib" | grep NEEDED)
  if echo "$needed" | grep -q 'libLiteRt'; then echo "$lib links libLiteRt"; fail=1; fi
  if echo "$needed" | grep -qiE 'migraphx|amdhip|rocm'; then echo "$lib hard-links ROCm"; fail=1; fi
done
[ "$fail" -eq 0 ] && echo "exports OK: $*"
exit $fail
