#!/usr/bin/env bash

# Env
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_test"

# Start testing
echo "--------------------------------------------------------------------------------------------------------------------------"
echo "Testing XTRMM"
echo "--------------------------------------------------------------------------------------------------------------------------"
"$BUILD/$EXE"_xtrmm
