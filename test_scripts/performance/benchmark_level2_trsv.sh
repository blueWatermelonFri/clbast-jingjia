#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

echo "Benchmarking XTRMV"
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_even_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_even_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_even_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_even_backward_subgemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_odd_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_odd_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_odd_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float_odd_backward_subgemv_col.txt

"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_even_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_even_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_even_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_even_backward_subgemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_odd_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_odd_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_odd_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_float2_odd_backward_subgemv_col.txt"

"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_even_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_even_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_even_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 256 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_even_backward_subgemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 111 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_odd_forward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 112 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_odd_forward_sub_gemv_col.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 121 -transA 111 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_odd_backward_sub_gemv_row.txt
"$BUILD/$EXE"_xtrsv -n 257 -layout 101 -triangle 122 -transA 112 -diagonal 132 -precision 16 -step 256 -num_steps 20 -warm_up true -cblas 0 # xtrsv_half_odd_backward_subgemv_col.txt"

echo "--------------------------------------------------------------------------------------------------------------------------"





