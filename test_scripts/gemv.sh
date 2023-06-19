#!/usr/bin/env bash

export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

BIN="../build/"
EXE="clblast_client_xgemv"

STEP=4
BEGIN=64
END=16384

# 101 (row-major) 102 (col-major)
FLAGS="-layout 101 -q -runs 10 -warm_up -cl_event_timer -precision 32"

echo "Running with $FLAGS"

for((i=$BEGIN;i<=$END;i*=$STEP));
do 
    for((j=$BEGIN;j<=$END;j*=$STEP));
    do 
        "$BIN/$EXE -m $i -n $j -lda $j $FLAGS"
        echo "--------------------------------------------------------------------------------------------------------------------------"
    done
done
