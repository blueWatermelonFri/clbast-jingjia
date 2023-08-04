#!/bin/sh
#!/bin/sh 
# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

echo "Benchmarking symm left_lower_NN precision 32"
#left_lower_NN
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0  -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 122 -precision 32 -clblas 0 -cblas 0

echo "Benchmarking symm left_upper_NN"
#left_upper_NN
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 121 -precision 32 -clblas 0 -cblas 0

echo "Benchmarking symm right_upper_NN"
#right_upper_NN
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 121 -precision 32 -clblas 0 -cblas 0


echo "Benchmarking symm right_lower_NN"
#right_lower_NN
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 122 -precision 32 -clblas 0 -cblas 0

echo "Benchmarking symm left_lower_NN precision 16"
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 122 -precision 16 -cblas 0


./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 121 -precision 16 -cblas 0



./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 121 -precision 16 -cblas 0




./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 122 -precision 16 -cblas 0

echo "Benchmarking symm left_lower_NN precision 3232"
./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 122 -precision 3232 -cblas 0


./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 141 -triangle 121 -precision 3232 -cblas 0



./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 121 -precision 3232 -cblas 0




./../../build/clblast_client_xsymm -m 64 -n 64 -lda 64 -ldb 64 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 640 -n 640 -lda 640 -ldb 640 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 63 -n 63 -lda 63 -ldb 63 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 127 -n 127 -lda 127 -ldb 127 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 255 -n 255 -lda 255 -ldb 255 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 511 -n 511 -lda 511 -ldb 511 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 639 -n 639 -lda 639 -ldb 639 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 767 -n 767 -lda 767 -ldb 767 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 1023 -n 1023 -lda 1023 -ldb 1023 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 2047 -n 2047 -lda 2047 -ldb 2047 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 4095 -n 4095 -lda 4095 -ldb 4095 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
./../../build/clblast_client_xsymm -m 5119 -n 5119 -lda 5119 -ldb 5119 -layout 102 -side 142 -triangle 122 -precision 3232 -cblas 0
