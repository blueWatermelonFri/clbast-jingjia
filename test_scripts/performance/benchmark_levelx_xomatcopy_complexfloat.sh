#!/bin/sh

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH
# File Locations


echo "Benchmarking xomatcopy"

echo "--------------test transposed_fast-------------------"
#transposed_fast  test float time
../../build/clblast_client_xomatcopy -m 128 -n 128  -lda 128 -ldb 128 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 160 -n 160  -lda 160 -ldb 160 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 256 -n 256  -lda 256 -ldb 256 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 320 -n 320  -lda 320 -ldb 320 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 512  -lda 512 -ldb 512 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 640 -n 640  -lda 640 -ldb 640 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 1024  -lda 1024 -ldb 1024 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1280 -n 1280  -lda 1280 -ldb 1280 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 2048  -lda 2048 -ldb 2048 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2560 -n 2560  -lda 2560 -ldb 2560 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 4096 -n 4096  -lda 4096 -ldb 4096 -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100

echo "--------------test transposed_pad-------------------"
#transposed_pad  test float time
../../build/clblast_client_xomatcopy -m 128 -n 64   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 129 -n 65   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 256 -n 128   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 257 -n 129   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 256   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 513 -n 257   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 512   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1025 -n 513   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 1024   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2049 -n 1025   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 4096 -n 2048   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 4097 -n 2049   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 64 -n 128   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 128 -n 256   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 256 -n 512   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 1024   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 2048   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 4096   -layout 101 -transA 112 -warm_up true -precision 3232 -runs 100

echo "--------------test copy_fast-------------------"
#copyfast  test float time
../../build/clblast_client_xomatcopy -m 128 -n 128  -lda 128 -ldb 128 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 256 -n 256  -lda 256 -ldb 256 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 512  -lda 512 -ldb 512 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 768  -lda 768 -ldb 768 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 1024  -lda 1024 -ldb 1024 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 1664  -lda 1664 -ldb 1664 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 3328 -lda 3328 -ldb 3328 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100

echo "--------------test copy_pad-------------------"
#copy_pad  test float time
../../build/clblast_client_xomatcopy -m 128 -n 129  -lda 129 -ldb 129 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 256 -n 257  -lda 257 -ldb 257 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 512 -n 513  -lda 513 -ldb 513 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 513 -n 768  -lda 768 -ldb 768 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1024 -n 1025  -lda 1025 -ldb 1025 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 1025 -n 1664  -lda 1664 -ldb 1664 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2048 -n 2049 -lda 2049 -ldb 2049 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 2049 -n 3328 -lda 3328 -ldb 3328 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
../../build/clblast_client_xomatcopy -m 4096 -n 4097 -lda 4097 -ldb 4097 -layout 101 -transA 111 -warm_up true -precision 3232 -runs 100
