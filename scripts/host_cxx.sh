#!/bin/bash
# Run the system C++ compiler as arm64.
# The x86_64 CompilerGym environment on Apple Silicon cannot load the
# arm64-only libxcrun that the default c++ shim needs. CompilerGym consults
# CXX while importing its datasets, before any benchmark is compiled.
exec arch -arm64 /usr/bin/clang++ "$@"
