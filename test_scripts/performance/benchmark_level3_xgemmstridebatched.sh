#!/bin/bash

layout=102

#NN  NT TN  TT
StransA=(111 111 112 112 111 113 112 113 113 111 111 112 112 111 111 112 112)
StransB=(111 112 111 112 113 111 113 112 113 111 112 111 112 111 112 111 112)
Sprecision=(3232 3232 3232 3232 3232 3232 3232 3232 3232 32 32 32 32 16 16 16 16)
output=_gemmstridebatched_output_`date +%Y_%m_%d_%H_%M_%S`.txt
echo "${output}"
#16
for k in 1 5 10; do
    outputname=${k}${output}
    echo $outputname
    for i in {0..16}; do
        echo "transA: ${StransA[i]} transB: ${StransB[i]} precision: ${Sprecision[i]}"
        for n in 256 512 768 1024 1280 1536 1792 2048; do
            echo "Runing m: $n,  n: $n,  k: $n"
            ../../build/clblast_client_xgemmstridedbatched -clblas 0 -cblas 0 -warm_up -layout $layout -transA ${StransA[i]} -transB ${StransB[i]} -m $n -n $n -k $n -batch_num 1 -warm_up true -runs 10 -precision ${Sprecision[i]} >> $outputname
        done
    done
done