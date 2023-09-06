#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE="bench_symv_`date +%Y_%m_%d_%H_%M_%S`.txt"
EXE="clblast_client"

echo "----------------------------------------------Benchmarking XSYMV----------------------------------------------------------"

cd $BUILD

# row-major / upper
echo "Running layout:row-major triangle:upper"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 121 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE
# row-major / lower
echo "Running layout:row-major triangle:lower"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 122 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE
# col-major / upper
echo "Running layout:col-major triangle:upper"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 121 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE
# col-major / lower
echo "Running layout:row-major triangle:lower"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 122 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE

echo "--------------------------------------------------------------------------------------------------------------------------"
