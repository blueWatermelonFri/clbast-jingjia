#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

DIMENSION_BEGIN=16384
DIMENSION_END=163840
echo "----------------------------------------------Testing XAXPYBATCHED----------------------------------------------------------"
cd $BUILD
make "./$EXE"_xaxpybatched -j4
 
for PRECISION in 16 32 3232
do
    for DIMENSION in 16384 32768 49152 65536 81920 98304 114688 131072 147456 163840
    do
        for BATCH_NUM in 1 5 10
        do
            "./$EXE"_xaxpybatched -n $DIMENSION -batch_num $BATCH_NUM -precision $PRECISION -q -warm_up
        done
    done
done
echo "---------------------------------------------------------------------------------------------------------------------"
