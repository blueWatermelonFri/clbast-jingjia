#!/usr/bin/env bash

# Environment
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

# File Locations
SCRIPT_DIR=$(dirname "$0")
BUILD="$SCRIPT_DIR/../../build/"
EXE="clblast_client"

echo "Benchmarking XTRMM"
# strmm_right_nn_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nn_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nn_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nn_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nt_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nt_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nt_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_right_nt_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nn_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nn_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nn_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nn_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nt_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nt_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nt_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
# strmm_left_nt_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -precision 32 -step 256 -num_steps 20 -warm_up true -cblas 0
  
# ctrmm_right_nn_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nn_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nn_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nn_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nt_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nt_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nt_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_right_nt_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 142 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nn_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nn_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 121 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nn_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nn_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 122 -transA 111 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nt_upper_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nt_upper_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 121 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nt_lower_256
"$BUILD/$EXE"_xtrmm -m 256 -n 256 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0
# ctrmm_left_nt_lower_257
"$BUILD/$EXE"_xtrmm -m 257 -n 257 -layout 102 -side 141 -triangle 122 -transA 112 -diagonal 132 -precision 3232 -step 256 -num_steps 20 -warm_up true -cblas 0

echo "--------------------------------------------------------------------------------------------------------------------------"





