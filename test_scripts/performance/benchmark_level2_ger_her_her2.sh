#!/bin/bash

ProjectPath=$( cd  $( cd "$( dirname "$0" )" >/dev/null 2>&1 && pwd )/../../  && pwd )
RawPath=$( pwd )
kernel_name=ger
# build_path=$build_path
build_path=build
arg_n=256
arg_step=256
arg_num_steps=20

for op_name in ger gerc geru her hpr syr spr her2 hpr2 syr2 spr2
do
    cd $ProjectPath

    echo "=> Benchmarking x$op_name:"
    for precision in 16 32 3232
    do
        if [[ $precision -eq 16 ]]; then
            case $op_name in
                her)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                *)
                    echo "Start test Presision=Half"
                    ;;
            esac
        elif [[ $precision -eq 32 ]]; then
            case $op_name in
                her)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                *)
                    echo "Start test Presision=Float"
                    ;;
            esac
        elif [[ $precision -eq 3232 ]]; then
            case $op_name in
                syr)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                spr)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                syr2)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                spr2)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                ger)
                    echo "$op_name-Complex is unsupported"
                    continue
                    ;;
                *)
                    echo "Start test Presision=Complex"
                    ;;
            esac
        fi

        $ProjectPath/$build_path/clblast_client_x$op_name -n $arg_n -cblas 0 -clblas 0 -precision $precision -warm_up true -step $arg_step -num_steps $arg_num_steps -runs 10
        
    done
    echo "----------------------------------------------------------END x$op_name----------------------------------------------------------------"
done

# test spr/spr2 in large-scale
arg_n=1024
arg_step=1024
arg_num_steps=10
for op_name in spr spr2
do
    cd $ProjectPath

    echo "=> Benchmarking x$op_name in large-scale:"
    for precision in 16 32 3232
    do
        if [[ $precision -eq 16 ]]; then
            case $op_name in
                her)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-Half is unsupported."
                    continue
                    ;;
                *)
                    echo "Start test Presision=Half"
                    ;;
            esac
        elif [[ $precision -eq 32 ]]; then
            case $op_name in
                her)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-Float is unsupported."
                    continue
                    ;;
                *)
                    echo "Start test Presision=Float"
                    ;;
            esac
        elif [[ $precision -eq 3232 ]]; then
            case $op_name in
                syr)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                spr)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                syr2)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                spr2)
                    echo "$op_name-Complex is unsupported."
                    continue
                    ;;
                ger)
                    echo "$op_name-Complex is unsupported"
                    continue
                    ;;
                *)
                    echo "Start test Presision=Complex"
                    ;;
            esac
        fi

        $ProjectPath/$build_path/clblast_client_x$op_name -n $arg_n -cblas 0 -clblas 0 -precision $precision -warm_up true -step $arg_step -num_steps $arg_num_steps -runs 10
        
    done
    echo "----------------------------------------------------------END x$op_name----------------------------------------------------------------"
done