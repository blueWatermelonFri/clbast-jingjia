#!/usr/bin/env bash

# Env
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE="correctness_output_`date +%Y_%m_%d_%H_%M_%S`.txt"
EXE="clblast_test"

echo "----------------------------------------------Testing XSYMV----------------------------------------------------------"

cd $BUILD

"./$EXE"_xsymv | tee -a $OUTPUT_FILE

echo "--------------------------------------------------------------------------------------------------------------------------"
