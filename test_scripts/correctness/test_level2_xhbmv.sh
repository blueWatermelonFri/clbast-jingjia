#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE="correctness_hbmv_`date +%Y_%m_%d_%H_%M_%S`.txt"
EXE="clblast_test"

echo "----------------------------------------------Testing XHBMV----------------------------------------------------------"

cd $BUILD
make  "./$EXE"_xhbmv -j4

"./$EXE"_xhbmv | tee -a $OUTPUT_FILE

echo "---------------------------------------------------------------------------------------------------------------------"
