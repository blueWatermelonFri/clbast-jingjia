#!/usr/bin/env bash

# Env
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_test"

# Start testing
echo "--------------------------------------------------------------------------------------------------------------------------"
echo "Testing XHPMV"
echo "--------------------------------------------------------------------------------------------------------------------------"
"$BUILD/$EXE"_xhpmv
