#!/usr/bin/env bash
set -e

RECOMPILE=false
BUILD_DIR=../build
CMAKE_OPTIONS="-DCMAKE_BUILD_TYPE=Release -DTESTS=ON -DCLIENTS=ON -DTUNERS=ON"
NTHREADS=4

while getopts 'vr' flag;
do
    case "${flag}" in
	v)
		set -x
		;;
	r)
		RECOMPILE=true
		;;
    h)
        echo "Use -r to recompile"
        ;;
    esac
done

if [[ "$RECOMPILE" = true ]] || [ ! -d "$BUILD_DIR" ]; then
    if [ -d "$BUILD_DIR" ]; then
        rm -rf $BUILD_DIR
    fi
    mkdir $BUILD_DIR && cd $BUILD_DIR
    cmake $CMAKE_OPTIONS ..
else
    cd $BUILD_DIR
fi

make "-j$NTHREADS"
