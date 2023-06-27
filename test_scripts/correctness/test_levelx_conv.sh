#!/usr/bin/env bash

# Env
# new driver: undo;
# export LD_LIBRARY_PATH=/home/zhangyan/mws1225/mws1225-ocl-so/mws1225-ocl-so:$LD_LIBRARY_PATH #旧机器
export LD_LIBRARY_PATH=/home/jingjia/projects/mws1225-ocl-so/mws1225-ocl-so:$LD_LIBRARY_PATH #新机器

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_test"

# Start testing
echo "--------------------------------------------------------------------------------------------------------------------------"
echo "Testing XCONVGEMM"
echo "--------------------------------------------------------------------------------------------------------------------------"
"$BUILD/$EXE"_xconvgemm
