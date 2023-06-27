#!/usr/bin/env bash

# Environment
# new driver: undo;
# export LD_LIBRARY_PATH=/home/zhangyan/mws1225/mws1225-ocl-so/mws1225-ocl-so:$LD_LIBRARY_PATH #旧机器
export LD_LIBRARY_PATH=/home/jingjia/projects/mws1225-ocl-so/mws1225-ocl-so:$LD_LIBRARY_PATH #新机器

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
FLAGS=" -cblas 0 -warm_up"

echo "Running with flags: \"$FLAGS\""

# Start benchmarking
echo "Benchmarking XCONVGEMM"
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 120 -width 120 -num_kernels 1 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 1 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 488 -width 488 -num_kernels 1 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 120 -width 120 -num_kernels 1 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 1 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 488 -width 488 -num_kernels 1 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 120 -width 120 -num_kernels 1 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 1 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 488 -width 488 -num_kernels 1 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 120 -width 120 -num_kernels 1 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 1 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 488 -width 488 -num_kernels 1 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 120 -width 120 -num_kernels 1 -kernelh 11 -kernelw 11 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 1 -kernelh 11 -kernelw 11 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 488 -width 488 -num_kernels 1 -kernelh 11 -kernelw 11 $FLAGS

"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 11 -kernelw 11 $FLAGS

"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 128 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 128 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 128 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 128 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 128 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 256 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 256 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 256 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 256 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 256 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 384 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 384 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 384 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 384 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 3 -height 244 -width 244 -num_kernels 384 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 1 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 1 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 1 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 1 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 1 -kernelh 11 -kernelw 11 $FLAGS

"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 64 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 64 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 64 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 64 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 64 -kernelh 11 -kernelw 11 $FLAGS

"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 128 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 128 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 128 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 128 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 128 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 256 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 256 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 256 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 256 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 256 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 384 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 384 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 384 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 384 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 96 -height 244 -width 244 -num_kernels 384 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 128 -height 244 -width 244 -num_kernels 256 -kernelh 3 -kernelw 3 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 128 -height 244 -width 244 -num_kernels 256 -kernelh 5 -kernelw 5 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 128 -height 244 -width 244 -num_kernels 256 -kernelh 7 -kernelw 7 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 128 -height 244 -width 244 -num_kernels 256 -kernelh 9 -kernelw 9 $FLAGS
# "$BUILD/$EXE"_xconvgemm -batch_num 1 -channels 128 -height 244 -width 244 -num_kernels 256 -kernelh 11 -kernelw 11 $FLAGS

"$BUILD/$EXE"_xconvgemm -batch_num 3 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 3 -kernelw 3 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 3 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 5 -kernelw 5 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 3 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 7 -kernelw 7 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 3 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 9 -kernelw 9 $FLAGS
"$BUILD/$EXE"_xconvgemm -batch_num 3 -channels 3 -height 244 -width 244 -num_kernels 64 -kernelh 11 -kernelw 11 $FLAGS

# "$BUILD/$EXE"_xconvgemm -n $BEGIN -step $STEP -num_steps $NUM_STEP $FLAGS -precision 16   # undo;
echo "--------------------------------------------------------------------------------------------------------------------------"
