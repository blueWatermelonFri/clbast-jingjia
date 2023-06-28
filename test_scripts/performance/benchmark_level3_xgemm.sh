layout=102
transA=(111 111 111 111 111 111 111 112 112 112 113 112 112 112 113 112 113)
transB=(111 111 111 112 112 112 113 111 111 111 111 112 112 112 112 113 113)
precision=(32 16 3232 32 16 3232 3232 32 16 3232 3232 32 16 3232 3232 3232 3232)
output=output_`date +%Y_%m_%d_%H_%M_%S`.txt

echo "${output}"
for i in {0..16}; do
echo "transA: ${transA[i]} transB: ${transB[i]} precision: ${precision[i]}"
for n in 256 512 768 1024 1280 1536 1792 2048; do
    echo "Runing m: $n,  n: $n,  k: $n"
    ../../build/clblast_client_xgemm -clblas 0 -cblas 0 -warm_up -layout $layout -transA ${transA[i]} -transB ${transB[i]} -m $n -n $n -k $n -precision ${precision[i]} >> $output
done
done
