#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE="correctness_tpmv_`date +%Y_%m_%d_%H_%M_%S`.txt"
EXE="clblast_client"

# Start benchmarking
echo "----------------------------------------------Benchmarking XTPMV----------------------------------------------------------"

cd $BUILD
make "./$EXE"_xtpmv -j4

# Maxmium DIMENSION for half and float is 8192
for PRECISION in 16 32
do
    for LAYOUT in 101  102
    do
        for DIMENSION in 16 32 64 128 256 512 1024 2048 4096 8192
        do
            "./$EXE"_xtpmv -layout $LAYOUT -n $DIMENSION   -precision $PRECISION -warm_up -q | tee -a $OUTPUT_FILE
        done
    done
done

# Maxmium DIMENSION for complex is 4096
for PRECISION in 3232
do
    for LAYOUT in 101  102
    do
        for DIMENSION in 16 32 64 128 256 512 1024 2048 4096
        do
            "./$EXE"_xtpmv -layout $LAYOUT -n $DIMENSION   -precision $PRECISION -warm_up -q | tee -a $OUTPUT_FILE
        done
    done
done
echo "--------------------------------------------------------------------------------------------------------------------------"