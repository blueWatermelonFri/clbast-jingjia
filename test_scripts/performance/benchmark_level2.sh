#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

# Input sizes
STEP=4
BEGIN=64
END=16384

# FLAGS
LAYOUT=101      # 101 (row-major) 102 (col-major)
PRECISION=32    # 16 (float16) / 32 (float32) / 3232 (float32 complex)

FLAGS="-layout 101 -q -runs 10 -warm_up -cl_event_timer -precision 32"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "Benchmarking XGEMV"
for((i=$BEGIN;i<=$END;i*=$STEP));
do 
    for((j=$BEGIN;j<=$END;j*=$STEP));
    do 
        "$BUILD/$EXE"_xgemv -m $i -n $j -lda $j $FLAGS
        echo "--------------------------------------------------------------------------------------------------------------------------"
    done
done

echo "Benchmarking XGBMV"
for((i=$BEGIN;i<=$END;i*=$STEP));
do 
    for((j=$BEGIN;j<=$END;j*=$STEP));
    do 
        ((k=(i < j ? i : j)/3))
        "$BUILD/$EXE"_xgbmv -m $i -n $j -lda $i -ku $k -kl $k $FLAGS
        echo "--------------------------------------------------------------------------------------------------------------------------"
    done
done

echo "Benchmarking XTRMV"
for((j=$BEGIN;j<=$END;j*=$STEP));
do 
	"$BUILD/$EXE"_xtrmv -n $j $FLAGS
    echo "--------------------------------------------------------------------------------------------------------------------------"
done

