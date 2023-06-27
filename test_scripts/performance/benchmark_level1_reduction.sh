#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

# Input sizes
STEP=2097152
BEGIN=2097152
NUM_STEP=10

# FLAGS
# PRECISION=32    # 16 (float16) / 32 (float32) / 3232 (float32 complex)
FLAGS="-clblas 0 -cblas 0 -warm_up"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "Benchmarking XAMAX"
"$BUILD/$EXE"_xamax -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xamax -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xamax -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XASUM"
"$BUILD/$EXE"_xasum -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xasum -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xasum -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XDOT"
"$BUILD/$EXE"_xdot -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xdot -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XDOTU"
"$BUILD/$EXE"_xdotu -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XDOTC"
"$BUILD/$EXE"_xdotc -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"

echo "Benchmarking XNRM2"
"$BUILD/$EXE"_xnrm2 -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 32
"$BUILD/$EXE"_xnrm2 -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16
"$BUILD/$EXE"_xnrm2 -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 3232
echo "--------------------------------------------------------------------------------------------------------------------------"
