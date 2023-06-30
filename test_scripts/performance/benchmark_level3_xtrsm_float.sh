#!/bin/sh
#!/bin/sh 
# Environment float在新驱动(1.4.2-0kylin1)测试，旧驱动(1.2.1-0kylin1)存在编译器的随机bug
export LD_LIBRARY_PATH=/home/niukeke/work/doc/mws1225-ocl-so/mws1225-ocl-so/:$LD_LIBRARY_PATH

#left_lower_NN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -precision 32


#left_lower_TN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32

#left_upper_NN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32


#left_upper_TN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32


#right_lower_NN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32


#right_lower_TN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32

#right_upper_NN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32


#right_upper_TN_float
./../../build/clblast_client_xtrsm -m 128 -n 128 -lda 128 -ldb 128 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 256 -n 256 -lda 256 -ldb 256 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 512 -n 512 -lda 512 -ldb 512 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 768 -n 768 -lda 768 -ldb 768 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 1024 -n 1024 -lda 1024 -ldb 1024 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 2048 -n 2048 -lda 2048 -ldb 2048 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 4096 -n 4096 -lda 4096 -ldb 4096 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
./../../build/clblast_client_xtrsm -m 5120 -n 5120 -lda 5120 -ldb 5120 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -alpha 2.00 -cblas 0 -precision 32
