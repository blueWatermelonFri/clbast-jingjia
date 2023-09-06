#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE="correctness_sbmv_`date +%Y_%m_%d_%H_%M_%S`.txt"
EXE="clblast_client"

# Start benchmarking
echo "----------------------------------------------Benchmarking XSBMV----------------------------------------------------------"

cd $BUILD
make "./$EXE"_xsbmv -j4

# Only support half and float
for PRECISION in 16 32
do
    for LAYOUT in 101  102
    do
        for DIMENSION in 16 32 64 128 256 512 1024 2048 4096 8192
        do
            for KL in $((DIMENSION/4)) $((DIMENSION/2)) $((DIMENSION/4*3))
            do
                "./$EXE"_xsbmv -layout $LAYOUT -n $DIMENSION  -kl $KL  -precision $PRECISION -warm_up -q | tee -a $OUTPUT_FILE
            done
        done
    done
done
echo "--------------------------------------------------------------------------------------------------------------------------"