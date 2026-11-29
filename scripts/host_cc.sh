#!/bin/bash
# Link and compile with the arm64 system clang. See scripts/host_cxx.sh.
exec arch -arm64 /usr/bin/clang "$@"
