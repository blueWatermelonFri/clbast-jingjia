#!/usr/bin/env bash
set -e

RECOMPILE=false
BUILD_DIR=build

while getopts 'vr' flag;
do
    case "${flag}" in
	v)
		set -x
		;;
	r)
		RECOMPILE=true
		;;
    esac
done

if [[ "$RECOMPILE" = true ]]; then
    if [ -d "$BUILD_DIR" ]; then
        rm -rf $BUILD_DIR
    fi
    mkdir $BUILD_DIR && cd $BUILD_DIR
    cmake -DCMAKE_BUILD_TYPE=Release -DTESTS=ON -DCLIENTS=ON -DTUNERS=ON ..
else
    cd $BUILD_DIR
fi

make -j4
