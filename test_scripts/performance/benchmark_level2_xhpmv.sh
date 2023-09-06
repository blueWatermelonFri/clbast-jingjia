#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

# Input sizes
STEP=256
BEGIN=256
NUM_STEP=10

# FLAGS
# PRECISION=32    # 16 (float16) / 32 (float32) / 3232 (float32 complex)
FLAGS=" -cblas 0 -clblas 0 -warm_up -q -no_abbrv -precision 3232"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "----------------------------------------------Benchmarking XHPMV----------------------------------------------------------"
echo "Running layout:row-major triangle:upper"
"$BUILD/$EXE"_xhpmv -n $BEGIN -layout 101 -triangle 121 -step $STEP -num_steps 20 $FLAGS
echo "Running layout:row-major triangle:lower"
"$BUILD/$EXE"_xhpmv -n $BEGIN -layout 101 -triangle 122 -step $STEP -num_steps 20 $FLAGS
echo "Running layout:col-major triangle:upper"
"$BUILD/$EXE"_xhpmv -n $BEGIN -layout 102 -triangle 121 -step $STEP -num_steps 20 $FLAGS
echo "Running layout:row-major triangle:lower"
"$BUILD/$EXE"_xhpmv -n $BEGIN -layout 102 -triangle 122 -step $STEP -num_steps 20 $FLAGS
echo "--------------------------------------------------------------------------------------------------------------------------"