export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

ORI_EXE="/home/youcheng/LCLBlast/build/clblast_client_xtrmv"
OPT_EXE="/home/youcheng/CLBlast-jingjia/build/clblast_client_xtrmv"

STEP=4
BEGIN=64
END=16384

# 101 (row-major) 102 (col-major)
FLAGS="-layout 102 -q -runs 10 -warm_up -cl_event_timer -precision 16"

echo "$FLAGS"
if [ -z "$1" ]; then
    echo "jingjia"
else
    echo "origin"
fi

for((j=$BEGIN;j<=$END;j*=$STEP));
do 
if [ -z "$1" ]; then
	$OPT_EXE -n $j $FLAGS;
else
    	$ORI_EXE -n $j $FLAGS;
fi
    echo "--------------------------------------------------------------------------------------------------------------------------"
done
