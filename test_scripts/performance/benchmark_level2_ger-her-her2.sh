#!/bin/bash

ProjectPath=$( cd  $( cd "$( dirname "$0" )" >/dev/null 2>&1 && pwd )/../../  && pwd )
RawPath=$( pwd )
kernel_name=ger
arg_n1=256
arg_n2=257
arg_step=256
arg_num_steps=20

# test raw-perfomance
for op_name in her hpr syr spr her2 hpr2 spr2 syr2 ger gerc geru
do
    cd $ProjectPath

    # set path to project path
    DataPath=$ProjectPath/test_scripts/performance/data/$op_name
    mkdir -p $DataPath

    for precision in 16 32 3232
    do
        if [[ $precision -eq 16 ]]; then
            case $op_name in
                her)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                *)
                    ;;
            esac
        elif [[ $precision -eq 32 ]]; then
            case $op_name in
                her)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                hpr)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                her2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                hpr2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                gerc)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                geru)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                *)
                    ;;
            esac
        elif [[ $precision -eq 3232 ]]; then
            case $op_name in
                syr)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                spr)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                syr2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                spr2)
                    echo "$op_name-$precision is unsupported."
                    continue
                    ;;
                ger)
                    echo "$op_name-$precision is unsupported"
                    continue
                    ;;
                *)
                    ;;
            esac
        fi

        RawCSVFileName=raw_$precision.csv

        PerformanceExec=$ProjectPath/build/build/clblast_client_x$op_name
        rm -rf $DataPath/$RawCSVFileName
        case $op_name in
            her)
                echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            hpr)
                echo "        n;   layout; triangle;     incx;    offap;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            syr)
                echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            spr)
                echo "        n;   layout; triangle;     incx;    offap;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            her2)
                echo "        n;   layout; triangle;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            hpr2)
                echo "        n;   layout; triangle;     incx;     incy;    offap;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            spr2)
                echo "        n;   layout; triangle;     incx;     incy;    offap;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            syr2)
                echo "        n;   layout; triangle;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            ger)
                echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1; " > $DataPath/$RawCSVFileName
                ;;
            gerc)
                echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            geru)
                echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$RawCSVFileName
                ;;
            *)
                echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1" > $DataPath/$RawCSVFileName
                ;;
        esac
        $PerformanceExec -n $arg_n1 -cblas 0 -clblas 0 -precision $precision -warm_up true -step $arg_step -num_steps $arg_num_steps | tail -n $arg_num_steps  >> $DataPath/$RawCSVFileName
        $PerformanceExec -n $arg_n2 -cblas 0 -clblas 0 -precision $precision -warm_up true -step $arg_step -num_steps $arg_num_steps | tail -n $arg_num_steps  >> $DataPath/$RawCSVFileName
        chmod 0666 $DataPath/$RawCSVFileName
        sed -i 's/;/,/g' $DataPath/$RawCSVFileName
    done
done

# test tuner-perfomance
TunerExec=$ProjectPath/build/build/clblast_tuner_x$kernel_name
for precision in 16 32 3232
do
    i=0
    while [ $i -lt $arg_num_steps ]
    do
        n=$(($arg_n1 + $(($arg_step * $i))))
        i=$(($i + 1))

        echo "run n=$n, precision=$precision:"

        TunerCSVFileName=tuner_$precision.csv
        $TunerExec -m $n -n $n -precision $precision
        for op_name in her hpr syr spr her2 hpr2 spr2 syr2 ger gerc geru
        do
            if [[ $precision -eq 16 ]]; then
                case $op_name in
                    her)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    her2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    gerc)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    geru)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    *)
                        ;;
                esac
            elif [[ $precision -eq 32 ]]; then
                case $op_name in
                    her)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    her2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    gerc)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    geru)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    *)
                        ;;
                esac
            elif [[ $precision -eq 3232 ]]; then
                case $op_name in
                    syr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    spr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    syr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    spr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    ger)
                        echo "$op_name-$precision is unsupported"
                        continue
                        ;;
                    *)
                        ;;
                esac
            fi

            DataPath=$ProjectPath/test_scripts/performance/data/$op_name
            mkdir -p $DataPath

            PerformanceExec=$ProjectPath/build/build/clblast_client_x$op_name
            if [[ $i -eq 1 ]]; then
                case $op_name in
                    her)
                        echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    hpr)
                        echo "        n;   layout; triangle;     incx;    offap;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    syr)
                        echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    spr)
                        echo "        n;   layout; triangle;     incx;    offap;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    her2)
                        echo "        n;   layout; triangle;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    hpr2)
                        echo "        n;   layout; triangle;     incx;     incy;    offap;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    spr2)
                        echo "        n;   layout; triangle;     incx;     incy;    offap;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    syr2)
                        echo "        n;   layout; triangle;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    ger)
                        echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1; " > $DataPath/$TunerCSVFileName
                        ;;
                    gerc)
                        echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    geru)
                        echo "        m;        n;   layout;      lda;     incx;     incy;     offa;     offx;     offy;    alpha;     ms_1; GFLOPS_1;    GBs_1;" > $DataPath/$TunerCSVFileName
                        ;;
                    *)
                        echo "        n;   layout; triangle;      lda;     incx;     offa;     offx;    alpha;     ms_1; GFLOPS_1;    GBs_1" > $DataPath/$TunerCSVFileName
                        ;;
                esac
                
            fi

            $PerformanceExec -n $n -cblas 0 -clblas 0 -precision $precision -warm_up true -tuner_files clblast_x${kernel_name}_$precision.json | tail -n 1 >> $DataPath/$TunerCSVFileName
        done

        rm clblast_x${kernel_name}_$precision.json
    done
done

for precision in 16 32 3232
do
    i=0
    while [ $i -lt $arg_num_steps ]
    do
        n=$(($arg_n2 + $(($arg_step * $i))))
        i=$(($i + 1))

        echo "run n=$n, precision=$precision:"

        TunerCSVFileName=tuner_$precision.csv
        $TunerExec -m $n -n $n -precision $precision
        for op_name in her hpr syr spr her2 hpr2 spr2 syr2 ger gerc geru
        do
            if [[ $precision -eq 16 ]]; then
                case $op_name in
                    her)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    her2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    gerc)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    geru)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    *)
                        ;;
                esac
            elif [[ $precision -eq 32 ]]; then
                case $op_name in
                    her)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    her2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    hpr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    gerc)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    geru)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    *)
                        ;;
                esac
            elif [[ $precision -eq 3232 ]]; then
                case $op_name in
                    syr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    spr)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    syr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    spr2)
                        echo "$op_name-$precision is unsupported."
                        continue
                        ;;
                    ger)
                        echo "$op_name-$precision is unsupported"
                        continue
                        ;;
                    *)
                        ;;
                esac
            fi

            DataPath=$ProjectPath/test_scripts/performance/data/$op_name
            mkdir -p $DataPath

            PerformanceExec=$ProjectPath/build/build/clblast_client_x$op_name
            $PerformanceExec -n $n -cblas 0 -clblas 0 -precision $precision -warm_up true -tuner_files clblast_x${kernel_name}_$precision.json | tail -n 1 >> $DataPath/$TunerCSVFileName
        done
        rm clblast_x${kernel_name}_$precision.json
        chmod 0666 $DataPath/$TunerCSVFileName
        sed -i 's/;/,/g' $DataPath/$TunerCSVFileName
    done
done

echo "script run success. you can view data in $ProjectPath/test_scripts/performance/data/*/*.csv."