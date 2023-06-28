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

FLAGS="-layout $LAYOUT -q -runs 10 -warm_up -cl_event_timer -precision $PRECISION"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "Benchmarking XGEMV"
for((i=$BEGIN;i<=$END;i*=$STEP));
do 
    for((j=$BEGIN;j<=$END;j*=$STEP));
    do 
	if [[ $LAYOUT -eq 101 ]]
	then
		"$BUILD/$EXE"_xgemv -m $i -n $j -lda $j $FLAGS
	else
		"$BUILD/$EXE"_xgemv -m $i -n $j -lda $i $FLAGS
	fi
        echo "--------------------------------------------------------------------------------------------------------------------------"
    done
done

echo "Benchmarking XGBMV"
for((i=$BEGIN;i<=$END;i*=$STEP));
do 
    for((j=$BEGIN;j<=$END;j*=$STEP));
    do 
        ((k=(i < j ? i : j)/3))
	if [[ $LAYOUT -eq 101 ]]
	then
        	"$BUILD/$EXE"_xgbmv -m $i -n $j -lda $j -ku $k -kl $k $FLAGS
	else
        	"$BUILD/$EXE"_xgbmv -m $i -n $j -lda $i -ku $k -kl $k $FLAGS
	fi
        echo "--------------------------------------------------------------------------------------------------------------------------"
    done
done

echo "Benchmarking XTRMV"
for((j=$BEGIN;j<=$END;j*=$STEP));
do 
	"$BUILD/$EXE"_xtrmv -n $j $FLAGS
    echo "--------------------------------------------------------------------------------------------------------------------------"
done

