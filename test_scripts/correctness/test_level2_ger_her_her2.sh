#!/bin/bash

ProjectPath=$( cd  $( cd "$( dirname "$0" )" >/dev/null 2>&1 && pwd )/../../  && pwd )
RawPath=$( pwd )
kernel_name=ger
# build_path=$build_path
build_path=build

# test raw-perfomance
for op_name in ger gerc geru her hpr syr spr her2 hpr2 syr2 spr2
do
    cd $ProjectPath

    echo "=> Testing x$op_name:"
    $ProjectPath/$build_path/clblast_test_x$op_name -full_test true
    echo "---------------------------------------------------END x$op_name-----------------------------------------------------------------------"
done