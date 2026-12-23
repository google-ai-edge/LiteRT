#!/bin/sh
# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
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
