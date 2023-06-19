#!/usr/bin/env bash
set -e

export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

BIN="../build/"
EXE="clblast_client_xtrmv"

STEP=4
BEGIN=64
END=16384

# 101 (row-major) 102 (col-major)
FLAGS="-layout 102 -q -runs 10 -warm_up -cl_event_timer -precision 16"

echo "Running with $FLAGS"

for((j=$BEGIN;j<=$END;j*=$STEP));
do 
	"$BIN/$EXE -n $j $FLAGS"
    echo "--------------------------------------------------------------------------------------------------------------------------"
done
