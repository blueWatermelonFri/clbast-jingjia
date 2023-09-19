#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
OUTPUT_FILE_P16="bench_symv_`date +%Y_%m_%d_%H_%M_%S`_16.txt"
OUTPUT_FILE_P32="bench_symv_`date +%Y_%m_%d_%H_%M_%S`_32.txt"
EXE="clblast_client"

echo "----------------------------------------------Benchmarking XSYMV----------------------------------------------------------"

cd $BUILD

# row-major / upper
echo "Running layout:row-major triangle:upper precision:32"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 121 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P32
# row-major / lower
echo "Running layout:row-major triangle:lower precision:32"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 122 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P32
# col-major / upper
echo "Running layout:col-major triangle:upper precision:32"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 121 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P32
# col-major / lower
echo "Running layout:row-major triangle:lower precision:32"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 122 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P32

# row-major / upper
echo "Running layout:row-major triangle:upper precision:16"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 121 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P16
# row-major / lower
echo "Running layout:row-major triangle:lower precision:16"
"./$EXE"_xsymv -n 256 -layout 101 -triangle 122 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P16
# col-major / upper
echo "Running layout:col-major triangle:upper precision:16"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 121 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P16
# col-major / lower
echo "Running layout:row-major triangle:lower precision:16"
"./$EXE"_xsymv -n 256 -layout 102 -triangle 122 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 | tee -a $OUTPUT_FILE_P16

echo "--------------------------------------------------------------------------------------------------------------------------"
