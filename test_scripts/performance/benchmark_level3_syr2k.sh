#!/bin/sh

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH


echo "Benchmarking syr2k"

echo "--------------test syr2k cfloat-------------------"
#syrk NT
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 256 -k 256 -lda 256 -ldc 256 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 512 -k 512 -lda 512 -ldc 512 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 512 -lda 512 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1024 -lda 1024 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1025 -lda 1025 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 1024 -lda 1024 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2048 -lda 2048 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2049 -lda 2049 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 2048 -lda 2048 -ldc 4096 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 4096 -lda 4096 -ldc 4096 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10


#syrk TN
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 256 -k 256 -lda 256  -ldb 256 -ldc 256 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 512 -k 512 -lda 512 -ldb 512 -ldc 512 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 512 -lda 1024 -ldb 1024 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1024 -lda 1024 -ldb 1024 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1025 -lda 1024 -ldb 1024 -ldc 1024 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 1024 -lda 2048 -ldb 2048 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2048 -lda 2048 -ldb 2048 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2049 -lda 2048 -ldb 2048 -ldc 2048 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 2048 -lda 4096 -ldb 4096 -ldc 4096 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 4096 -lda 4096 -ldb 4096 -ldc 4096 -precision 3232 -clblas 0 -cblas 0 -warm_up true -runs 10


echo "--------------test syr2k float-------------------"
#syrk NT
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 256 -k 256 -lda 256 -ldc 256 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 512 -k 512 -lda 512 -ldc 512 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 512 -lda 512 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1024 -lda 1024 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1025 -lda 1025 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 1024 -lda 1024 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2048 -lda 2048 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 100
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2049 -lda 2049 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 2048 -lda 2048 -ldc 4096 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 4096 -lda 4096 -ldc 4096 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10

 
#syrk TN
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 256 -k 256 -lda 256  -ldb 256 -ldc 256 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 512 -k 512 -lda 512 -ldb 512 -ldc 512 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 512 -lda 1024 -ldb 1024 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1024 -lda 1024 -ldb 1024 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1025 -lda 1024 -ldb 1024 -ldc 1024 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 1024 -lda 2048 -ldb 2048 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2048 -lda 2048 -ldb 2048 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2049 -lda 2048 -ldb 2048 -ldc 2048 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 2048 -lda 4096 -ldb 4096 -ldc 4096 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 4096 -lda 4096 -ldb 4096 -ldc 4096 -precision 32 -clblas 0 -cblas 0 -warm_up true -runs 10


echo "--------------test syr2k half-------------------"

#syrk NT
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 256 -k 256 -lda 256 -ldc 256 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 512 -k 512 -lda 512 -ldc 512 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 512 -lda 512 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1024 -lda 1024 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 1024 -k 1025 -lda 1025 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 1024 -lda 1024 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2048 -lda 2048 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 2048 -k 2049 -lda 2049 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 2048 -lda 2048 -ldc 4096 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 111 -n 4096 -k 4096 -lda 4096 -ldc 4096 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10

#syrk TN
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 256 -k 256 -lda 256  -ldb 256 -ldc 256 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 512 -k 512 -lda 512 -ldb 512 -ldc 512 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 512 -lda 1024 -ldb 1024 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1024 -lda 1024 -ldb 1024 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 1024 -k 1025 -lda 1024 -ldb 1024 -ldc 1024 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 1024 -lda 2048 -ldb 2048 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2048 -lda 2048 -ldb 2048 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 2048 -k 2049 -lda 2048 -ldb 2048 -ldc 2048 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 2048 -lda 4096 -ldb 4096 -ldc 4096 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10
../../build/clblast_client_xsyr2k  -layout 101 -triangle 121 -transA 112 -n 4096 -k 4096 -lda 4096 -ldb 4096 -ldc 4096 -precision 16 -clblas 0 -cblas 0 -warm_up true -runs 10