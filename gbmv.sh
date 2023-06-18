export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mwv207-fixed:$LD_LIBRARY_PATH

ORI_EXE="/home/youcheng/LCLBlast/build/clblast_client_xgbmv"
OPT_EXE="/home/youcheng/CLBlast-jingjia/build/clblast_client_xgbmv"

STEP=4
BEGIN=64
END=16384

# 101 (row-major) 102 (col-major)
FLAGS="-layout 102 -q -runs 10 -warm_up -cl_event_timer -precision 3232"

echo "$FLAGS"
if [ -z "$1" ]; then
    echo "jingjia"
else
    echo "origin"
fi

for((i=$BEGIN;i<=$END;i*=$STEP));
do 
for((j=$BEGIN;j<=$END;j*=$STEP));
do 
	((k=(i < j ? i : j)/3))
if [ -z "$1" ]; then
	$OPT_EXE -m $i -n $j -lda $i -ku $k -kl $k $FLAGS;
else
    	$ORI_EXE -m $i -n $j -lda $i -ku $k -kl $k $FLAGS;
fi
    echo "--------------------------------------------------------------------------------------------------------------------------"
done
done
