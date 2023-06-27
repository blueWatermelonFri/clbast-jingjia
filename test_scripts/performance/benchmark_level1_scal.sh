#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

# Input sizes
STEP=16384
BEGIN=16384
NUM_STEP=10

# FLAGS
# PRECISION=32    # 16 (float16) / 32 (float32) / 3232 (float32 complex)
FLAGS="-clblas 0 -cblas 0 -warm_up"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "Benchmarking XAXPY"
"$BUILD/$EXE"_xaxpy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xaxpy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xaxpy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XCOPY"
"$BUILD/$EXE"_xcopy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xcopy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xcopy -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XSCAL"
"$BUILD/$EXE"_xscal -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xscal -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xscal -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XSWAP"
"$BUILD/$EXE"_xswap -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xswap -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xswap -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XHAD"
"$BUILD/$EXE"_xhad -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xhad -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xhad -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"
