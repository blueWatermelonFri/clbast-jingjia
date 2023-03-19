#!/usr/bin/env bash
set -e

if [ -d "build" ]; then
    rm -rf build
fi

mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCLIENTS=ON -DTUNERS=ON ..
make -j2
