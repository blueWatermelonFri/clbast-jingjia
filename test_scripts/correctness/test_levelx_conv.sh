#!/usr/bin/env bash

# Env
# export LD_LIBRARY_PATH= # new driver path: mws1225-ocl-so;
export LD_LIBRARY_PATH=/home/jingjia/projects/mws1225-ocl-so/mws1225-ocl-so:$LD_LIBRARY_PATH #新驱动

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_test"

# Start testing
echo "--------------------------------------------------------------------------------------------------------------------------"
echo "Testing XCONVGEMM"
echo "--------------------------------------------------------------------------------------------------------------------------"
"$BUILD/$EXE"_xconvgemm
