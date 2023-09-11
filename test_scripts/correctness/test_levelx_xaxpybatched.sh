#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_test"

echo "----------------------------------------------Testing XAXPYBATCHED----------------------------------------------------------"

cd $BUILD
make "./$EXE"_xaxpybatched -j4

"./$EXE"_xaxpybatched

echo "---------------------------------------------------------------------------------------------------------------------"

